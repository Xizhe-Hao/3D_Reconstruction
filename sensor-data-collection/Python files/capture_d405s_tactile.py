#!/usr/bin/env python3
"""Tactile (ESP32 board) + RealSense D405 capture, without the Blackfly cameras.

    python capture_d405s_tactile.py --output C:\\tactile_data\\run01

Start it, wait for "Capture running", run the press on the test frame, then
press Ctrl+C ONCE. Leave the indenter off the sample for ~5 s at the start and
at the end: those frames are the unpressed reference for the deformation and
the tactile baseline.

How it works: every connected D405 (or --serials) streams at --fps into a
short buffer in memory. The ESP32 board is asked for one tactile frame every
1/--trigger-hz seconds, exactly as capture_3blackfly_sensor_force.py --board
esp32 does, and for each tactile frame the D405 frame nearest in time is
written out:

    <session>/sensor_raw.csv                      the pads, same format as a Blackfly capture
    <session>/sensor_timing.csv                   request and arrival time of every tactile frame
    <session>/d405_<serial>/depth/<index>.png     uint16 depth, raw units (x depth_scale_m = metres)
    <session>/d405_<serial>/color/<index>.jpg
    <session>/d405_<serial>/frames.csv, d455.json the layout align_d455.py writes

Nothing else is stored: the cameras run at 15 fps but only ~6 frames a second
per camera reach the disk (about 15 MB/s in all). Recording everything took
217 MB/s, which the laptop's SSD cannot sustain past ~25 GB -- the whole
capture then stalled for seconds at a time (2026-12-06).

The session folder works with reconstruction/scripts/fuse_d405s.py --session
and align_force_d405.py.

Time base: both clocks are host arrival times. A tactile frame arrives about
0.1 s after its scan began and a D405 frame a few tens of ms after its
exposure, so the two are matched to within roughly 50 ms -- 0.1 mm of travel
at 2 mm/s. Press slowly.
"""

from __future__ import annotations

import argparse
import csv
import json
import queue
import shutil
import signal
import struct
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import serial

from capture_3blackfly_sensor_force import (DEFAULT_ESP32_TRIGGER_HZ, ESP32_BAUD, ESP32_DEFAULT_ROI,
                                            ESP32_FRAME_PIXELS, ESP32_REPLY_TIMEOUT_S,
                                            detect_esp32_pixel_bytes, esp32_roi_indices,
                                            find_esp32_port, read_serial_exact)

try:
    import pyrealsense2 as rs
except ImportError as exc:
    sys.exit(f"{exc}; run with the capture environment (.venv)")


class Camera:
    """One D405: a thread that keeps the newest frames, a thread that saves the chosen ones."""

    def __init__(self, serial_number: str, folder: Path, width: int, height: int, fps: int):
        self.serial, self.folder, self.size, self.fps = serial_number, folder, (width, height), fps
        (folder / "depth").mkdir(parents=True)
        (folder / "color").mkdir()
        self.buffer = deque(maxlen=max(8, fps))          # (arrival ns, frame number, depth, colour)
        self.lock = threading.Lock()
        self.jobs: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.pipeline = None
        self.meta: dict = {}
        self.rows: list[dict] = []
        self.frames_seen = self.restarts = self.gaps = self.missing = 0
        self.problem = ""
        self.threads = [threading.Thread(target=self._grab, daemon=True),
                        threading.Thread(target=self._save, daemon=True)]

    def start(self) -> bool:
        """False if the camera gives no frames after several starts (it sometimes needs two)."""
        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.depth, *self.size, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, *self.size, rs.format.bgr8, self.fps)
        for _ in range(5):
            pipeline = rs.pipeline()
            try:
                profile = pipeline.start(config)
                pipeline.wait_for_frames(4000)
            except RuntimeError as exc:
                self.problem = str(exc).splitlines()[0][:70]
                print(f"[{self.serial}] no frames after start ({self.problem}); retrying", flush=True)
                try:
                    pipeline.stop()
                except RuntimeError:
                    pass
                time.sleep(1.5)
                continue
            self.pipeline = pipeline
            if not self.meta:
                device = profile.get_device()
                depth_profile, colour_profile = profile.get_stream(rs.stream.depth), profile.get_stream(rs.stream.color)

                def intrinsics(p):
                    i = p.as_video_stream_profile().get_intrinsics()
                    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx,
                            "ppy": i.ppy, "model": str(i.model), "coeffs": list(i.coeffs)}

                extrinsics = depth_profile.get_extrinsics_to(colour_profile)
                self.meta = {
                    "device": device.get_info(rs.camera_info.name), "serial": self.serial,
                    "firmware": device.get_info(rs.camera_info.firmware_version),
                    "usb": device.get_info(rs.camera_info.usb_type_descriptor),
                    "fps": self.fps, "sync": "timestamp", "depth_size": f"{self.size[0]}x{self.size[1]}",
                    "depth_scale_m": device.first_depth_sensor().get_depth_scale(),
                    "depth_intrinsics": intrinsics(depth_profile), "color_intrinsics": intrinsics(colour_profile),
                    "depth_to_color": {"rotation_col_major": list(extrinsics.rotation),
                                       "translation_m": list(extrinsics.translation)},
                    "started_host_ns": time.time_ns(), "recording": "frames saved directly (no .db3)"}
            return True
        return False

    def run(self) -> None:
        for thread in self.threads:
            thread.start()

    def _grab(self) -> None:
        last = time.perf_counter()
        while not self.stop.is_set():
            try:
                ok, frames = self.pipeline.try_wait_for_frames(500)
            except RuntimeError:
                ok, frames = False, None
            now = time.perf_counter()
            if not ok:
                if now - last > 3.0:                       # unplugged or stalled: start it again
                    self.gaps += 1
                    print(f"[{self.serial}] WARNING: no frames for 3 s; restarting the camera", flush=True)
                    try:
                        self.pipeline.stop()
                    except RuntimeError:
                        pass
                    self.restarts += 1
                    if not self.start():
                        time.sleep(1.0)
                    last = time.perf_counter()
                continue
            arrived = time.time_ns()
            depth, colour = frames.get_depth_frame(), frames.get_color_frame()
            if not depth or not colour:
                continue
            last = now
            self.frames_seen += 1
            item = (arrived, int(depth.get_frame_number()), np.asanyarray(depth.get_data()).copy(),
                    np.asanyarray(colour.get_data()).copy())
            with self.lock:
                self.buffer.append(item)

    def _save(self) -> None:
        period_ns = int(1e9 / self.fps)
        while True:
            job = self.jobs.get()
            if job is None:
                return
            index, target_ns = job
            deadline = time.perf_counter() + 2.5 / self.fps + 0.05
            while time.perf_counter() < deadline:          # wait for the first frame after the target
                with self.lock:
                    newest = self.buffer[-1][0] if self.buffer else 0
                if newest >= target_ns:
                    break
                time.sleep(0.004)
            with self.lock:
                candidates = list(self.buffer)
            if not candidates:
                self.missing += 1
                continue
            arrived, number, depth, colour = min(candidates, key=lambda c: abs(c[0] - target_ns))
            if abs(arrived - target_ns) > 20 * period_ns:   # the camera is down: nothing meaningful to save
                self.missing += 1
                continue
            cv2.imwrite(str(self.folder / "depth" / f"{index:09d}.png"), depth)
            cv2.imwrite(str(self.folder / "color" / f"{index:09d}.jpg"), colour, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.rows.append({"capture_sequence_index": index, "blackfly_host_ns": target_ns,
                              "d455_frame_number": number, "d455_timestamp_ns": arrived,
                              "dt_ms": round((arrived - target_ns) / 1e6, 3)})

    def finish(self) -> dict:
        self.jobs.put(None)
        self.threads[1].join(timeout=60)
        self.stop.set()
        self.threads[0].join(timeout=5)
        try:
            self.pipeline.stop()
        except (RuntimeError, AttributeError):
            pass
        dts = np.abs([row["dt_ms"] for row in self.rows]) if self.rows else np.zeros(1)
        limit = 600.0 / self.fps
        if self.rows:
            with (self.folder / "frames.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
        summary = {"matched_frame_sets": len(self.rows), "dt_ms_median": float(np.median(dts)),
                   "dt_ms_max": float(dts.max()), "matches_over_limit": int((dts > limit).sum()),
                   "limit_ms": limit, "frame_sets": self.frames_seen, "restarts": self.restarts,
                   "tactile_frames_without_depth": self.missing, "stopped_host_ns": time.time_ns()}
        (self.folder / "d455.json").write_text(json.dumps({**self.meta, **summary}, indent=2), encoding="utf-8")
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="capture root; a capture_<time> "
                        "session folder is created in it")
    parser.add_argument("--port", default=None, help="ESP32 serial port; default: found by its USB id")
    parser.add_argument("--serials", nargs="+", default=None, metavar="SERIAL",
                        help="D405s to record; default: every RealSense connected")
    parser.add_argument("--trigger-hz", type=float, default=DEFAULT_ESP32_TRIGGER_HZ,
                        help="tactile frames per second (the board needs ~120 ms per frame)")
    parser.add_argument("--roi", type=int, nargs=4, default=list(ESP32_DEFAULT_ROI),
                        metavar=("ROW0", "COL0", "ROWS", "COLS"), help="wired pads inside the 32x32 frame")
    parser.add_argument("--size", default="1280x720",
                        help="D405 colour and depth size; must be the size the cameras were calibrated at")
    parser.add_argument("--fps", type=int, default=15, choices=(5, 15, 30),
                        help="D405 stream rate (the rates it has at 1280x720). Only the frame nearest "
                             "each tactile frame is saved, so this sets the timing error (half a "
                             "period at most), not the amount of data")
    parser.add_argument("--frames", type=int, default=0, help="stop after this many tactile frames; 0 = Ctrl+C")
    parser.add_argument("--sponge", default=None, help="sample name, e.g. A; written to session.json")
    parser.add_argument("--indenter", default=None, help="indenter name, e.g. flat6; written to session.json")
    parser.add_argument("--position", default=None, help="where it presses, e.g. r2_left; written to session.json")
    parser.add_argument("--note", default=None, help="free text for session.json")
    parser.add_argument("--print-pads", action="store_true",
                        help="print every tactile frame as a PADS line (collect_app.py draws them live)")
    parser.add_argument("--stop-file", type=Path, default=None,
                        help="stop as soon as this file exists (the same as Ctrl+C)")
    args = parser.parse_args()

    serials = args.serials or sorted(d.get_info(rs.camera_info.serial_number)
                                     for d in rs.context().query_devices())
    if not serials:
        sys.exit("no RealSense camera connected")
    width, height = (int(v) for v in args.size.lower().split("x"))
    output = args.output.expanduser().resolve()
    condition = {"sponge": args.sponge, "indenter": args.indenter, "position": args.position, "note": args.note}
    tag = "".join("_" + "".join(c if c.isalnum() or c == "-" else "-" for c in str(v))
                  for v in (args.sponge, args.indenter, args.position) if v)
    session = output / (datetime.now().strftime("capture_%Y%m%d_%H%M%S") + tag)
    session.mkdir(parents=True)
    # The calibration in force goes with the session: the world frame changes at every re-calibration.
    calibration_dir = Path(__file__).resolve().parents[2] / "calibration"
    for number in serials:
        world_file = calibration_dir / f"d405_world_{number}.json"
        if world_file.is_file():
            (session / "calibration").mkdir(exist_ok=True)
            shutil.copy2(world_file, session / "calibration" / world_file.name)
        else:
            print(f"WARNING: D405 {number} has no calibration/{world_file.name}; it is recorded but cannot be fused.")
    print(f"Session directory: {session}")

    cameras = [Camera(s, session / f"d405_{s}", width, height, args.fps) for s in serials]
    for camera in cameras:
        if not camera.start():
            print(f"D405 {camera.serial} delivers no frames ({camera.problem}); check its USB cable and port.")
            for other in cameras:
                if other.pipeline is not None:
                    other.pipeline.stop()
            return 1
        print(f"[{camera.serial}] streaming {args.size} @ {args.fps} fps, USB {camera.meta['usb']}", flush=True)
    for camera in cameras:
        camera.run()
    time.sleep(1.0)                                         # fill the buffers

    port_name = args.port or find_esp32_port()
    port = serial.Serial(port_name, ESP32_BAUD, timeout=0.2, write_timeout=1.0)
    try:
        port.set_buffer_size(rx_size=262_144, tx_size=4096)
    except (AttributeError, OSError, serial.SerialException):
        pass
    time.sleep(0.2)
    port.reset_input_buffer()
    stopping = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    if args.stop_file:                               # collect_app.py stops a capture by creating this file

        def watch_stop_file():
            while not stopping.is_set():
                if args.stop_file.exists():
                    stopping.set()
                time.sleep(0.05)

        threading.Thread(target=watch_stop_file, daemon=True).start()
    frames = bad = backlog_peak = 0
    closed: dict[str, dict] = {}
    pads: list[list[int]] = []
    request_index = -1
    intervals = []
    started_utc = datetime.now(timezone.utc).isoformat()
    try:
        pixel_bytes = detect_esp32_pixel_bytes(port)
        bits = 8 if pixel_bytes == 1 else 12
        frame_bytes = ESP32_FRAME_PIXELS * pixel_bytes
        unpack = struct.Struct(f"<{ESP32_FRAME_PIXELS}H").unpack if pixel_bytes == 2 else None
        indices = esp32_roi_indices(args.roi)
        names = [f"r{r + 1}c{c + 1}_adc{bits}" for r in range(args.roi[2]) for c in range(args.roi[3])]
        print(f"ESP32 board on {port_name}: {bits}-bit pixels, {len(names)} pads, {args.trigger_hz:g} Hz")
        period = 1.0 / args.trigger_hz
        with (session / "sensor_raw.csv").open("w", newline="", encoding="utf-8") as handle, \
                (session / "sensor_timing.csv").open("w", newline="", encoding="utf-8") as timing:
            writer, timing_writer = csv.writer(handle), csv.writer(timing)
            writer.writerow(["host_received_ns", "frame_index", "device_millis", *names])
            timing_writer.writerow(["frame_index", "host_request_ns", "host_received_ns"])
            port.reset_input_buffer()
            start = next_send = last_report = time.perf_counter()
            last_received = None
            print("Capture running. Press Ctrl+C to stop.", flush=True)
            while not stopping.is_set() and not (args.frames and frames >= args.frames):
                now = time.perf_counter()
                if now < next_send:
                    if next_send - now > 0.02:      # Windows sleeps in ~16 ms steps: spin the rest
                        time.sleep(next_send - now - 0.02)
                    continue
                next_send = max(next_send + period, now)
                request_index += 1
                request_ns = time.time_ns()
                port.write(b"w")
                reply = read_serial_exact(port, frame_bytes + 1, ESP32_REPLY_TIMEOUT_S)
                if len(reply) != frame_bytes + 1 or reply[-1] != 0x0A:
                    bad += 1
                    if len(reply) == frame_bytes + 1:
                        time.sleep(0.2)
                    port.reset_input_buffer()
                    continue
                received_ns = time.time_ns()
                for camera in cameras:
                    camera.jobs.put((request_index, received_ns))
                values = unpack(reply[:frame_bytes]) if unpack else reply
                pads.append([values[i] for i in indices])
                writer.writerow([received_ns, request_index, int((time.perf_counter() - start) * 1000.0),
                                 *pads[-1]])
                timing_writer.writerow([request_index, request_ns, received_ns])
                if args.print_pads:                 # collect_app.py shows these live while recording
                    print("PADS", request_index, *pads[-1], flush=True)
                if last_received is not None:
                    intervals.append((received_ns - last_received) / 1e6)
                last_received = received_ns
                frames += 1
                if time.perf_counter() - last_report >= 5.0:
                    last_report = time.perf_counter()
                    backlog = max(camera.jobs.qsize() for camera in cameras)
                    backlog_peak = max(backlog_peak, backlog)
                    rates = "  ".join(f"{c.serial[-4:]}: {c.frames_seen / (time.perf_counter() - start + 1.0):.1f} fps"
                                      for c in cameras)
                    print(f"  {frames} tactile frames, {bad} bad replies | D405 {rates}"
                          + (f" | {backlog} frames waiting to be saved" if backlog > 6 else ""), flush=True)
    finally:
        port.close()
        print("Stopping: saving the last frames...", flush=True)
        time.sleep(0.3)                                     # let the frame after the last tactile one arrive
        closers = [threading.Thread(target=lambda c=camera: closed.__setitem__(c.serial, c.finish()))
                   for camera in cameras]                   # all cameras at once: each takes a second or two
        for closer in closers:
            closer.start()
        for closer in closers:
            closer.join()
        summaries = {camera.serial: closed[camera.serial] for camera in cameras}

    suspects = dead_lines(np.asarray(pads, float), args.roi[2], args.roi[3]) if len(pads) > 60 else []
    ordered = sorted(intervals)
    stats = {"frames": frames, "bad_frames": bad, "dropped_frames": request_index + 1 - frames,
             "last_frame_index": request_index,
             "interval_ms_median": ordered[len(ordered) // 2] if ordered else None,
             "interval_ms_max": ordered[-1] if ordered else None}
    (session / "session.json").write_text(json.dumps({
        "saved_utc": datetime.now(timezone.utc).isoformat(), "started_utc": started_utc,
        "capture_script": Path(__file__).name, "board_option": "esp32", "arduino_port": port_name,
        "baud": ESP32_BAUD, "trigger_hz": args.trigger_hz, "roi": args.roi,
        "camera_count": 0, "camera_serials": [], "images_enabled": False,
        "sensor_protocol": "ESP32 AD7466 raw 32x32, 'w' per frame",
        "sensor_correction": {"enabled": False, "raw_file": "sensor_raw.csv"},
        "time_base": "tactile host_received_ns (no Blackfly); sensor_timing.csv has the request times",
        "condition": condition, "sensor_stats": stats, "d405_serials": serials, "d405_size": args.size, "d405_fps": args.fps,
        "d405": summaries, "save_backlog_peak": backlog_peak,
        "suspected_dead_lines": suspects}, indent=2), encoding="utf-8")

    print(f"\n{frames} tactile frames ({bad} bad replies) in {session}")
    if ordered:
        print(f"tactile period: median {stats['interval_ms_median']:.1f} ms, longest {stats['interval_ms_max']:.0f} ms")
    for serial_number, summary in summaries.items():
        print(f"D405 {serial_number}: {summary['matched_frame_sets']}/{frames} frames saved, |dt| median "
              f"{summary['dt_ms_median']:.1f} ms, max {summary['dt_ms_max']:.1f} ms"
              + (f", {summary['matches_over_limit']} over {summary['limit_ms']:.0f} ms" if summary["matches_over_limit"] else "")
              + (f", RESTARTED {summary['restarts']}x" if summary["restarts"] else "")
              + (f", {summary['tactile_frames_without_depth']} tactile frames WITHOUT a depth frame"
                 if summary["tactile_frames_without_depth"] else ""))
    for line in suspects:
        print(f"WARNING: {line} looks DISCONNECTED: its pads all sit at the same level and none responded, "
              "while other pads did. Check its wire with test/live_sensor_2d.py before the next capture.")
    return 0 if frames else 1


def dead_lines(pads: np.ndarray, rows: int, cols: int) -> list[str]:
    """Rows/columns whose pads read one common floating level and never respond.

    On 2026-12-07 the wire of column 2 came off when the sample was moved and three
    captures were recorded without it: its four pads then had identical medians (to
    1 count) and none dropped more than 20 counts, while the pads right next to them
    dropped 380-510.

    A healthy line that simply was not pressed looks the same from its own readings
    (column 1 on 2026-12-07, capture 191651: medians equal to 1 count, drops 14-24 --
    a false alarm of the first version of this test). So a line is only reported when
    a pad directly beside one of its pads responded strongly: an indenter that loads a
    pad that hard also loads its neighbour.
    """
    grid = pads.reshape(len(pads), rows, cols)
    median = np.median(grid, axis=0)
    drop = np.median(grid[:24], axis=0) - grid.min(axis=0)     # pressure lowers the reading
    strong = drop > 250

    def beside(line: np.ndarray, axis: int, index: int) -> bool:
        """Does a strongly pressed pad sit in the line next to this one, at the same position?"""
        hits = False
        for other in (index - 1, index + 1):
            if 0 <= other < strong.shape[1 - axis]:
                hits |= bool((strong[:, other] if axis == 0 else strong[other]).any())
        return hits

    out = []
    for c in range(cols):
        if np.ptp(median[:, c]) <= 1.5 and drop[:, c].max() < 30 and beside(drop[:, c], 0, c):
            out.append(f"column {c + 1}")
    for r in range(rows):
        if np.ptp(median[r]) <= 1.5 and drop[r].max() < 30 and beside(drop[r], 1, r):
            out.append(f"row {r + 1}")
    return out


if __name__ == "__main__":
    raise SystemExit(main())
