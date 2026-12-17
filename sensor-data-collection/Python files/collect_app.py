#!/usr/bin/env python3
"""Browser front end for a collection campaign: plan, record, upload the force export, align, trim.

    python collect_app.py --root C:/tactile_data/press_20261214      then open http://127.0.0.1:8765

It only drives the command-line tools next to it and reads what they write:
    capture_d405s_tactile.py   one session per click (stopped through --stop-file)
    align_force_d405.py        run on the Mark-10 export uploaded for a session, one at a time
    trim_session.py            report first, delete only after a second click

<root>/plan.json is the list of conditions (sponge, indenter, position). A session belongs
to a plan row when the condition in its session.json equals the row's. Sessions marked as
discarded get a discarded.txt and are ignored; nothing is deleted by that.

Run it with the capture environment (.venv here). It listens on 127.0.0.1 only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
SESSION_NAME = re.compile(r"^capture_[A-Za-z0-9_\-]+$")
CAMERA_LOSS_PCT = 5.0                         # a camera is flagged only above this share of lost frames
SINK_RESIDUAL_MM = 1.0                       # flag the depth check only above this; soft sponges rebound slowly (0.5-0.9 mm)
PITCH = 21.5                                 # pad pitch of the 4x4 film, mm (pads 8x8 mm)
INDENTERS = {                                 # contact faces, mm; `printed` False = not made yet
    # A = flat faces of 350 mm2, B = flat circles from small to large, C = hemisphere, D = twin circles
    "A1": {"label": "Rectangle 35 x 10", "shape": "rect", "w": 35.0, "h": 10.0, "area": 350, "printed": True},
    "A2": {"label": "Square 18.7", "shape": "rect", "w": 18.7, "h": 18.7, "area": 350, "printed": True},
    "A3": {"label": "Triangle 28.4", "shape": "triangle", "side": 28.4, "area": 350, "printed": True},
    "B1": {"label": "Circle D15", "shape": "circle", "d": 15.0, "area": 177, "printed": True},
    "B2": {"label": "Circle D21.1", "shape": "circle", "d": 21.1, "area": 350, "printed": True},
    "B3": {"label": "Circle D30", "shape": "circle", "d": 30.0, "area": 707, "printed": True},
    "B4": {"label": "Circle D45", "shape": "circle", "d": 45.0, "area": 1590, "printed": True},
    "C1": {"label": "Hemisphere D21.1", "shape": "sphere", "d": 21.1, "area": None, "printed": True},
    "D1": {"label": "Twin circles, 21.5 apart", "shape": "pair", "d": 15.0, "gap": 21.5, "area": 353, "printed": True},
    "D2": {"label": "Twin circles, 43 apart", "shape": "pair", "d": 15.0, "gap": 43.0, "area": 353, "printed": True},
    "D3": {"label": "Twin circles, 64.5 apart", "shape": "pair", "d": 15.0, "gap": 64.5, "area": 353, "printed": True}}


def pad(index: int) -> float:
    """Centre of row or column 1..4, mm from the film centre (row 1 at the top, column 1 on the left)."""
    return (index - 2.5) * PITCH


def target(indenter: str, position: str) -> tuple[float, float, str]:
    """Where the indenter centre goes for a position name: x, y in mm and a sentence."""
    match = re.fullmatch(r"r([1-4])_(left|right)(_repeat)?", position)
    if match:
        row, side = int(match.group(1)), match.group(2)
        text = f"Row {row}, on the two {side} pads (C1+C2)" if side == "left" else f"Row {row}, on the two right pads (C3+C4)"
        if match.group(3):
            text += ". Repeat of an earlier condition, to see sensor drift"
        return (-PITCH if side == "left" else PITCH), pad(row), text
    if position == "pilot":
        return -PITCH, pad(2), "Trial press to set the travel levels for this sponge. Not part of the dataset"
    if position == "center":
        return 0.0, 0.0, "Centre of the film, between the pads"
    match = re.fullmatch(r"r([1-4])_on_pads", position)
    if match:
        row = int(match.group(1))
        gap = INDENTERS.get(indenter, {}).get("gap")
        if gap is None:
            return pad(2), pad(row), f"Row {row}, centred on pad C2"
        x = pad(2) if round(gap / PITCH) == 2 else 0.0
        columns = {1: "C2 and C3", 2: "C1 and C3", 3: "C1 and C4"}[round(gap / PITCH)]
        return x, pad(row), f"Row {row}, one circle on each of pads {columns}"
    match = re.fullmatch(r"r([1-4])c([1-4])", position)
    if match:
        return pad(int(match.group(2))), pad(int(match.group(1))), f"Centred on pad R{match.group(1)} C{match.group(2)}"
    return 0.0, 0.0, ""


def plan_row(row_id: int, sponge: str, indenter: str, position: str) -> dict:
    x, y, text = target(indenter, position)
    return {"id": row_id, "sponge": sponge, "indenter": indenter, "position": position, "desc": text,
            "x": x, "y": y, "rot": 0}


def default_plan() -> list[dict]:
    rows = []
    for sponge in "ABC":
        rows.append((sponge, "A1", "pilot"))
        rows += [(sponge, "A1", f"r{r}_{s}") for r, s in ((1, "left"), (1, "right"), (2, "right"), (2, "left"),
                                                          (3, "right"), (3, "left"), (4, "right"), (4, "left"))]
        for indenter in ("B1", "B2", "B3", "B4", "A2", "A3", "C1", "D1", "D2", "D3"):
            rows += [(sponge, indenter, "center"), (sponge, indenter, "r2_on_pads")]
        rows.append((sponge, "A1", "r2_left_repeat"))
    return [plan_row(i + 1, *row) for i, row in enumerate(rows)]


class SensorCheck:
    """Reads the tactile board for the page's sensor check.

    The signal handling is the one of test/tactile_demo.py: 8-bit-equivalent counts, a rest level from the
    first 1.5 s, a per-pad touch bar (higher for a noisy pad), hysteresis, and a rest level that follows drift.
    """

    THRESHOLD = 8.0              # a pad counts as touched above this change, in 8-bit-equivalent counts
    BASELINE_S = 1.5             # seconds of hands-off readings used as zero

    def __init__(self, simulate: bool = False):
        self.simulate = simulate
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_event = threading.Event()
        self.reset()

    def reset(self) -> None:
        self.status, self.error, self.port = "off", None, None
        self.raw = self.delta = self.on = self.active = self.ever = self.peak = None
        self.frames, self.times, self.zero_request = 0, deque(maxlen=30), False
        self.base, self.samples, self.t_base, self.recent = None, [], None, deque(maxlen=3)

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self) -> None:
        with self.lock:
            if self.running():
                return
            self.reset()
            self.status = "connecting"
            self.stop_event = threading.Event()
            self.thread = threading.Thread(target=self.run, args=(self.stop_event,), daemon=True)
            self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5.0)
        self.status = "off"

    def rezero(self) -> None:
        self.zero_request = True

    def feed(self, grid, scale: float = 4095.0 / 255.0) -> None:
        """One tactile frame (ADC counts, R1C1 first) through the demo's signal handling."""
        import numpy as np
        now = time.perf_counter()
        self.frames += 1
        self.times.append(now)
        self.raw = np.asarray(grid).astype(int)
        g = np.asarray(grid, float) / scale               # 8-bit-equivalent counts, like the demo
        if self.zero_request or self.base is None and self.t_base is None:
            self.zero_request, self.base, self.samples, self.t_base = False, None, [], now
            self.recent = deque(maxlen=3)
            self.delta = self.active = self.ever = self.peak = None
        if self.base is None:                             # hands off: these readings are the zero
            self.status = "zeroing"
            self.samples.append(g)
            if now - self.t_base >= self.BASELINE_S and len(self.samples) >= 8:
                stack = np.stack(self.samples)
                self.base = np.median(stack, axis=0)
                sigma = 1.4826 * np.median(np.abs(stack - self.base), axis=0)
                self.on = np.maximum(self.THRESHOLD, 6.0 * sigma)   # a noisy pad gets a higher bar
                self.active = np.zeros(g.shape, bool)
                self.ever = np.zeros(g.shape, bool)
                self.peak = np.zeros(g.shape)
            return
        self.recent.append(g)
        g = np.median(np.stack(self.recent), axis=0)      # drops single-frame glitches
        delta = self.base - g                             # pressure lowers the reading
        on, off = self.on, 0.6 * self.on
        active = (delta > on) | (self.active & (delta > off))
        idle = ~active                                    # untouched pads follow slow drift
        rate = np.where(delta < -on, 0.25, 0.02)
        self.base[idle] += (rate * (g - self.base))[idle]
        self.delta, self.active, self.ever = delta, active, self.ever | active
        self.peak = np.maximum(self.peak, delta)          # strongest change per pad since the last zero
        self.status = "live"

    def follow(self, port: str) -> None:
        """A recording owns the board: its frames arrive through feed()."""
        self.stop()
        self.reset()
        self.status, self.port = "connecting", port

    def release(self) -> None:
        if not self.running():
            self.reset()

    def run(self, stop_event: threading.Event) -> None:
        import numpy as np
        source = None
        try:
            sys.path.insert(0, str(HERE.parent / "test"))
            if self.simulate:                             # no board: a press that walks over the pads
                from tactile_demo import SimSource
                source = SimSource((4, 4))
            else:
                from live_sensor_2d import Esp32Source
                source = Esp32Source()
            source.start()
            self.port = "simulated" if self.simulate else getattr(source, "port_name", None)
            scale = float(getattr(source, "adc_max", 4095.0)) / 255.0
            started = time.perf_counter()
            while not stop_event.is_set():
                if source.error:
                    raise RuntimeError(str(source.error))
                if self.simulate:
                    step = int((time.perf_counter() - started) / 0.8) - 4      # hands off first, then pad by pad
                    source.target = np.zeros((4, 4))
                    if 0 <= step < 16:
                        source.target.flat[step] = 0.25 + 0.75 * (step % 4) / 3
                newest = source.read_latest()
                if newest is None:
                    time.sleep(0.005)
                    continue
                self.feed(newest[2], scale)
        except Exception as problem:                      # the port is busy, the board is unplugged, ...
            self.error, self.status = str(problem).splitlines()[0] if str(problem) else repr(problem), "error"
        finally:
            if source is not None:
                source.close()
            if self.status != "error":
                self.status = "off"

    def state(self) -> dict:
        numbers = lambda a, digits=1: None if a is None else [[round(float(v), digits) for v in row] for row in a]
        flags = lambda a: None if a is None else [[bool(v) for v in row] for row in a]
        times = list(self.times)
        fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) >= 2 and times[-1] > times[0] else None
        return {"status": self.status, "error": self.error, "port": self.port, "frames": self.frames,
                "fps": None if fps is None else round(fps, 1),
                "age": round(time.perf_counter() - times[-1], 2) if times else None,
                "raw": None if self.raw is None else [[int(v) for v in row] for row in self.raw], "delta": numbers(self.delta), "on": numbers(self.on), "peak": numbers(self.peak),
                "active": flags(self.active), "responded": flags(self.ever)}


class Job:
    """A child process whose output is kept for the page."""

    def __init__(self):
        self.lines: deque[str] = deque(maxlen=400)
        self.process: subprocess.Popen | None = None
        self.info: dict = {}

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, command: list[str], info: dict, on_line=None, on_exit=None) -> None:
        self.lines.clear()
        self.info = dict(info, started=time.time(), returncode=None)
        self.process = subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace")

        def pump(process=self.process):
            for line in process.stdout:
                line = line.rstrip()
                if on_line and on_line(line):              # the caller took the line: keep it out of the log
                    continue
                self.lines.append(line)
            process.wait()
            self.info["returncode"] = process.returncode
            self.info["finished"] = time.time()
            if on_exit:
                on_exit(process.returncode)

        threading.Thread(target=pump, daemon=True).start()


class App:
    def __init__(self, root: Path, simulate_sensor: bool = False):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.plan_file = root / "plan.json"
        if not self.plan_file.is_file():
            self.save_plan(default_plan())
        self.lock = threading.Lock()
        self.capture = Job()
        self.stop_file = root / ".stop_capture"
        self.align = Job()
        self.align_queue: list[str] = []
        self.cache: dict[str, tuple] = {}
        self.sensor = SensorCheck(simulate_sensor)
        threading.Thread(target=self.align_worker, daemon=True).start()

    # ---- plan -------------------------------------------------------------------------------
    def plan(self) -> list[dict]:
        rows = json.loads(self.plan_file.read_text(encoding="utf-8"))
        for row in rows:                                   # plans written before the diagrams existed
            if "x" not in row:
                row["x"], row["y"], text = target(row["indenter"], row["position"])
                row["rot"], row["desc"] = 0, text or row.get("desc", "")
        return rows

    def save_plan(self, rows: list[dict]) -> None:
        self.plan_file.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- sessions ---------------------------------------------------------------------------
    def session_dir(self, name: str) -> Path:
        if not SESSION_NAME.match(name or ""):
            raise ValueError("bad session name")
        path = self.root / name
        if not path.is_dir():
            raise ValueError(f"no session {name}")
        return path

    def session_info(self, path: Path) -> dict:
        meta, aligned, trim = path / "session.json", path / "force_alignment" / "alignment.json", path / "trim.json"
        log, discarded = path / "force_alignment" / "align_log.txt", path / "discarded.txt"
        uploads = sorted((path / "mark10_export").glob("*.csv")) if (path / "mark10_export").is_dir() else []
        stamp = tuple(p.stat().st_mtime if p.exists() else 0 for p in (meta, aligned, trim, log, discarded)) \
            + (len(uploads),)
        cached = self.cache.get(path.name)
        if cached and cached[0] == stamp:
            return cached[1]
        info = {"name": path.name, "state": "recording", "discarded": discarded.exists(), "problems": [],
                "export": uploads[-1].name if uploads else None, "aligned": None, "trimmed": None,
                "sponge": None, "indenter": None, "position": None}
        if meta.is_file():
            data = json.loads(meta.read_text(encoding="utf-8"))
            condition = data.get("condition") or {}
            stats = data.get("sensor_stats") or {}
            frames = stats.get("frames") or 0
            info.update(state="recorded", frames=frames, sponge=condition.get("sponge"),
                        indenter=condition.get("indenter"), position=condition.get("position"),
                        duration_s=round(frames / float(data.get("trigger_hz") or 6.0), 1), cameras={})
            for serial, summary in (data.get("d405") or {}).items():
                saved = summary.get("matched_frame_sets")
                info["cameras"][serial] = {"saved": saved, "restarts": summary.get("restarts", 0),
                                           "dt_ms": summary.get("dt_ms_median")}
                lost = 100.0 * (frames - (saved or 0)) / frames if frames else 0.0
                info["cameras"][serial]["lost_pct"] = round(lost, 1)
                if lost > CAMERA_LOSS_PCT:        # the two hub cameras restart often; small gaps are expected
                    restarts = f", restarted {summary['restarts']}x" if summary.get("restarts") else ""
                    info["problems"].append(f"Camera {serial[-4:]} lost {lost:.1f}% of the frames "
                                            f"(saved {saved} of {frames}{restarts})")
            if stats.get("bad_frames"):
                info["problems"].append(f"{stats['bad_frames']} bad tactile frames")
            for line in data.get("suspected_dead_lines") or []:
                info["problems"].append(f"Possible broken wire: {line}")
        if aligned.is_file() and (not log.is_file() or aligned.stat().st_mtime >= log.stat().st_mtime - 5):
            data = json.loads(aligned.read_text(encoding="utf-8"))
            checks = data.get("checks") or {}
            holds = checks.get("holds") or []
            lost = checks.get("holds_with_lost_tactile_signal") or []
            summary = {"export": data.get("export"), "anchors": len(data.get("anchors") or []),
                       "anchors_rejected": data.get("anchors_rejected"),
                       "sink_rms_mm": checks.get("sink_residual_rms_mm"),
                       "tactile_load_r": checks.get("tactile_load_correlation"),
                       "lost_holds": len(lost), "frames_labelled": data.get("frames_labelled"),
                       "max_load_N": max((h.get("load_N") or 0 for h in holds), default=None),
                       "max_sink_mm": max((data.get("static_curve") or {}).get("sink_mm") or [0]),
                       "holds": [{k: h.get(k) for k in ("travel_mm", "load_N", "tactile_sum")} for h in holds],
                       "flags": []}
            if lost:
                summary["flags"].append(f"Tactile signal lost in {len(lost)} hold(s): check the wires")
            if (summary["sink_rms_mm"] or 0) > SINK_RESIDUAL_MM:
                summary["flags"].append(f"Sink residual {summary['sink_rms_mm']:.2f} mm is high")
            if summary["tactile_load_r"] is not None and summary["tactile_load_r"] < 0.6:
                summary["flags"].append(f"Tactile signal follows the load weakly (r = {summary['tactile_load_r']:.2f})")
            if summary["anchors"] < 6:
                summary["flags"].append(f"Only {summary['anchors']} alignment anchors found")
            info.update(state="aligned", aligned=summary)
        elif log.is_file() and "[exit " in log.read_text(encoding="utf-8", errors="replace")[-40:]:
            info["state"] = "align_failed"
            info["align_error"] = log.read_text(encoding="utf-8", errors="replace")[-600:]
        if trim.is_file():
            data = json.loads(trim.read_text(encoding="utf-8"))
            info["trimmed"] = {"frames_with_images": data.get("frames_with_images"), "frames": data.get("frames"),
                               "gb_deleted": round((data.get("bytes_deleted") or 0) / 1e9, 2)}
        info["thumbs"] = sorted(p.name[5:] for p in path.glob("d405_*") if p.is_dir())
        self.cache[path.name] = (stamp, info)
        return info

    def state(self) -> dict:
        sessions = []
        for path in sorted(self.root.glob("capture_*")):
            if path.is_dir():
                try:
                    sessions.append(dict(self.session_info(path)))
                except (OSError, ValueError, json.JSONDecodeError) as problem:
                    sessions.append({"name": path.name, "state": "unreadable", "problems": [str(problem)],
                                     "discarded": False})
        for session in sessions:
            if session["name"] in self.align_queue:
                session["state"] = "align_queued"
            if self.align.running() and self.align.info.get("session") == session["name"]:
                session["state"] = "aligning"
        return {"root": str(self.root), "plan": self.plan(), "sessions": sessions, "indenters": INDENTERS, "pitch": PITCH, "sensor": self.sensor.status,
                "capture": {"running": self.capture.running(), "info": self.capture.info,
                            "log": list(self.capture.lines)[-14:]},
                "align": {"running": self.align.running(), "info": self.align.info, "queue": list(self.align_queue),
                          "log": list(self.align.lines)[-8:]}}

    # ---- actions ----------------------------------------------------------------------------
    def start_capture(self, row_id: int) -> None:
        with self.lock:
            if self.capture.running():
                raise ValueError("A recording is already running")
            row = next((r for r in self.plan() if r["id"] == row_id), None)
            if row is None:
                raise ValueError("That condition is not in the plan")
            self.stop_file.unlink(missing_ok=True)
            if self.sensor.running():                      # the board has one serial port
                self.sensor.stop()
            command = [sys.executable, "-u", str(HERE / "capture_d405s_tactile.py"), "--output", str(self.root),
                       "--sponge", row["sponge"], "--indenter", row["indenter"], "--position", row["position"],
                       "--stop-file", str(self.stop_file), "--print-pads"]
            info = {"row": row_id, "session": None, "streaming": False}

            def on_line(line: str) -> bool | None:
                if line.startswith("PADS "):               # one tactile frame: to the live view, not the log
                    try:
                        values = [int(v) for v in line.split()[2:]]
                        if len(values) == 16:
                            self.sensor.feed([values[i:i + 4] for i in range(0, 16, 4)])
                    except ValueError:
                        pass
                    return True
                if line.startswith("Session directory:"):
                    self.capture.info["session"] = Path(line.split(":", 1)[1].strip()).name
                if line.startswith("ESP32 board on"):
                    self.sensor.follow(line.split()[3].rstrip(":"))
                if line.startswith("Capture running"):
                    self.capture.info["streaming"] = True
                    self.capture.info["recording_since"] = time.time()

            def on_exit(_code: int) -> None:
                self.stop_file.unlink(missing_ok=True)
                self.sensor.release()

            self.capture.start(command, info, on_line, on_exit)

    def stop_capture(self) -> None:
        if self.capture.running():
            self.stop_file.write_text("stop", encoding="utf-8")
            self.capture.info.setdefault("stopping_since", time.time())

    def upload(self, name: str, filename: str, body: bytes) -> None:
        session = self.session_dir(name)
        if not (session / "session.json").is_file():
            raise ValueError("This recording has not finished yet")
        head = body[:4000].decode("utf-8", errors="replace")
        if not all(word in head for word in ("Load", "Time")):
            raise ValueError("This does not look like an IntelliMESUR export (no Load / Time columns)")
        safe = re.sub(r"[^A-Za-z0-9_.()\- ]", "_", Path(filename).name) or "export.csv"
        folder = session / "mark10_export"
        folder.mkdir(exist_ok=True)
        for old in folder.glob("*.csv"):
            old.unlink()
        (folder / safe).write_bytes(body)
        self.queue_align(name)

    def queue_align(self, name: str) -> None:
        session = self.session_dir(name)
        if not any((session / "mark10_export").glob("*.csv")):
            raise ValueError("Upload the Mark-10 CSV first")
        if (session / "trim.json").is_file() and not (session / "force_alignment" / "depth_signal.npz").is_file():
            raise ValueError("This session was trimmed and cannot be aligned again")
        with self.lock:
            busy_with_it = self.align.running() and self.align.info.get("session") == name
            if name not in self.align_queue and not busy_with_it:
                self.align_queue.append(name)

    def align_worker(self) -> None:
        while True:
            time.sleep(0.5)
            if self.align.running() or not self.align_queue:
                continue
            with self.lock:
                name = self.align_queue.pop(0)
            session = self.root / name
            export = sorted((session / "mark10_export").glob("*.csv"))[-1]
            (session / "force_alignment").mkdir(exist_ok=True)
            log = session / "force_alignment" / "align_log.txt"
            log.write_text("", encoding="utf-8")

            def on_exit(code, log=log, name=name):
                log.write_text("\n".join(self.align.lines) + f"\n[exit {code}]\n", encoding="utf-8")
                if code == 0:                           # alignment.json is newer than the log from here on
                    (self.root / name / "force_alignment" / "alignment.json").touch()
                self.cache.pop(name, None)

            self.align.start([sys.executable, "-u", str(HERE / "align_force_d405.py"), str(session), str(export)],
                             {"session": name}, None, on_exit)
            while self.align.running() or self.align.info.get("returncode") is None:
                time.sleep(0.5)

    def trim(self, name: str, apply: bool, hold_every: float) -> str:
        session = self.session_dir(name)
        if not (session / "force_alignment" / "alignment.json").is_file():
            raise ValueError("Align the session before trimming it")
        command = [sys.executable, str(HERE / "trim_session.py"), str(session), "--hold-every", str(hold_every)]
        result = subprocess.run(command + (["--apply"] if apply else []), cwd=HERE, capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=900)
        self.cache.pop(name, None)
        return (result.stdout + result.stderr).strip()

    def discard(self, name: str, discarded: bool) -> None:
        marker = self.session_dir(name) / "discarded.txt"
        if discarded:
            marker.write_text(f"marked as discarded {datetime.now().isoformat(timespec='seconds')}\n", encoding="utf-8")
        else:
            marker.unlink(missing_ok=True)
        self.cache.pop(name, None)

    def thumbnail(self, name: str, serial: str) -> Path | None:
        if not re.fullmatch(r"\d+", serial):
            return None
        files = sorted((self.session_dir(name) / f"d405_{serial}" / "color").glob("*.jpg"))
        return files[len(files) // 2] if files else None


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code: int, body: bytes, kind: str = "application/json; charset=utf-8") -> None:
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def reply(self, payload, code: int = 200) -> None:
            self.send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path == "/":
                    self.send(200, (HERE / "collect_app.html").read_bytes(), "text/html; charset=utf-8")
                elif url.path == "/api/state":
                    self.reply(app.state())
                elif url.path == "/api/sensor":
                    self.reply(app.sensor.state())
                elif url.path == "/plot":
                    path = app.session_dir(query.get("session", "")) / "force_alignment" / "alignment.png"
                    self.send(200, path.read_bytes(), "image/png") if path.is_file() else self.send(404, b"")
                elif url.path == "/thumb":
                    path = app.thumbnail(query.get("session", ""), query.get("serial", ""))
                    self.send(200, path.read_bytes(), "image/jpeg") if path else self.send(404, b"")
                else:
                    self.send(404, b"")
            except ValueError as problem:
                self.reply({"error": str(problem)}, 400)

        def do_POST(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                if url.path == "/api/upload":
                    if len(body) > 50_000_000:
                        raise ValueError("The file is too large")
                    app.upload(query.get("session", ""), query.get("filename", "export.csv"), body)
                    return self.reply({"ok": True})
                data = json.loads(body or b"{}")
                if url.path == "/api/capture/start":
                    app.start_capture(int(data["row"]))
                elif url.path == "/api/capture/stop":
                    app.stop_capture()
                elif url.path == "/api/align":
                    app.queue_align(data["session"])
                elif url.path == "/api/trim":
                    return self.reply({"report": app.trim(data["session"], bool(data.get("apply")),
                                                          float(data.get("hold_every") or 0))})
                elif url.path == "/api/discard":
                    app.discard(data["session"], bool(data.get("discarded", True)))
                elif url.path == "/api/sensor/start":
                    if app.capture.running():
                        raise ValueError("Stop the recording first: it is using the tactile board")
                    app.sensor.start()
                elif url.path == "/api/sensor/stop":
                    app.sensor.stop()
                elif url.path == "/api/sensor/rezero":
                    app.sensor.rezero()
                elif url.path == "/api/plan/update":
                    rows = app.plan()
                    row = next(r for r in rows if r["id"] == int(data["row"]))
                    row.update(x=float(data["x"]), y=float(data["y"]), rot=float(data.get("rot") or 0),
                               desc=str(data.get("desc", row.get("desc", ""))).strip())
                    app.save_plan(rows)
                elif url.path == "/api/plan/add":
                    rows = app.plan()
                    row = {k: str(data.get(k, "")).strip() for k in ("sponge", "indenter", "position", "desc")}
                    auto = target(row["indenter"], row["position"])
                    row.update(x=float(data["x"]) if data.get("x") not in (None, "") else auto[0],
                               y=float(data["y"]) if data.get("y") not in (None, "") else auto[1],
                               rot=float(data.get("rot") or 0), desc=row["desc"] or auto[2])
                    if not all(re.fullmatch(r"[A-Za-z0-9_\-]+", row[k]) for k in ("sponge", "indenter", "position")):
                        raise ValueError("Sponge, indenter and position may only contain letters, digits, _ and -")
                    if any(all(r[k] == row[k] for k in ("sponge", "indenter", "position")) for r in rows):
                        raise ValueError("The plan already has this condition")
                    row["id"] = max((r["id"] for r in rows), default=0) + 1
                    app.save_plan(rows + [row])
                elif url.path == "/api/plan/remove":
                    app.save_plan([r for r in app.plan() if r["id"] != int(data["row"])])
                else:
                    return self.send(404, b"")
                self.reply({"ok": True})
            except (ValueError, KeyError, StopIteration, json.JSONDecodeError, subprocess.TimeoutExpired) as problem:
                self.reply({"error": str(problem)}, 400)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="campaign folder; sessions and plan.json live here")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--simulate-sensor", action="store_true",
                        help="sensor check without the board: a press walks over the pads (for trying the page)")
    args = parser.parse_args()
    app = App(args.root.expanduser().resolve(), args.simulate_sensor)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    print(f"collection page: http://127.0.0.1:{args.port}   (campaign folder {app.root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    if app.capture.running():
        app.stop_capture()
        app.capture.process.wait(timeout=30)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
