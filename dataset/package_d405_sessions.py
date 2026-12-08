#!/usr/bin/env python3
"""Collect aligned D405 + tactile sessions into one folder to hand to someone else.

    python package_d405_sessions.py C:\\tactile_data\\press_20261206 --out C:\\tactile_data\\share_d405_4x4
    python package_d405_sessions.py ... --zip          also write <out>.zip (stored, not compressed)

A session is taken when align_force_d405.py has labelled it and found no hold
with a lost tactile signal; the others are listed with the reason. Run it
again after recording more: sessions already copied are skipped.

What goes into <out>:
    README.md               what everything is (written for the person receiving it)
    sessions.csv            one row per session: position, frames, load range, checks
    calibration/            d405_world_<serial>.json of the three cameras
    code/                   fuse_d405s.py, align_force_d405.py, capture_d405s_tactile.py
    sessions/<capture>/     sensor_raw.csv, sensor_timing.csv, session.json,
                            d405_<serial>/depth|color|frames.csv|d455.json,
                            force_alignment/ (labels, checks, picture, the Mark-10 export)
Left out: d405_fused/ test outputs and the cached depth signal.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE = [REPO_ROOT / "reconstruction" / "scripts" / "fuse_d405s.py",
        REPO_ROOT / "sensor-data-collection" / "Python files" / "align_force_d405.py",
        REPO_ROOT / "sensor-data-collection" / "Python files" / "capture_d405s_tactile.py"]


def describe(session: Path) -> dict:
    """Facts about one session for sessions.csv, or the reason it is not packaged."""
    row = {"session": session.name, "included": "no", "reason": ""}
    alignment = session / "force_alignment" / "alignment.json"
    if not (session / "sensor_raw.csv").exists():
        return {**row, "reason": "no sensor_raw.csv"}
    if not alignment.exists():
        return {**row, "reason": "not aligned yet (run align_force_d405.py)"}
    a = json.loads(alignment.read_text(encoding="utf-8"))
    checks = a["checks"]
    data = np.array([[float(v) for v in r] for r in
                     list(csv.reader((session / "sensor_raw.csv").open(encoding="utf-8")))[1:]])
    adc = data[:, 3:]
    drop = np.median(adc[:24], 0) - adc.min(0)                      # pressure lowers the reading
    side = int(round(np.sqrt(adc.shape[1])))
    order = np.argsort(drop)[::-1]
    pads = [f"r{i // side + 1}c{i % side + 1}" for i in order[:2]]
    holds = checks.get("holds", [])
    lost = checks.get("holds_with_lost_tactile_signal", [])
    row.update({
        "pressed_pads": "+".join(sorted(pads)), "pads_over_100_counts": int((drop > 100).sum()),
        "tactile_frames": len(adc), "frames_with_force_label": a["frames_labelled"],
        "duration_s": round((data[-1, 0] - data[0, 0]) / 1e9, 1),
        "hold_load_min_N": round(min(h["load_N"] for h in holds), 1) if holds else "",
        "hold_load_max_N": round(max(h["load_N"] for h in holds), 1) if holds else "",
        "sink_max_mm": round(max(a["static_curve"]["sink_mm"]), 2),
        "anchors": len(a["anchors"]), "anchors_rejected": a["anchors_rejected"],
        "sink_residual_rms_mm": round(checks["sink_residual_rms_mm"], 2),
        "unload_minus_load_s": round(float(np.mean(checks["unload_minus_load_s"])), 2),
        "tactile_load_correlation": round(checks["tactile_load_correlation"], 3),
        "tactile_gaps": len(checks["tactile_gaps_s"]), "export": a["export"]})
    if "holds" not in checks:
        return {**row, "reason": "aligned with an old align_force_d405.py (no hold check); re-run it"}
    if lost:
        return {**row, "reason": f"tactile signal lost in {len(lost)} hold(s)"}
    return {**row, "included": "yes"}


def copy_session(source: Path, target: Path) -> int:
    skip = shutil.ignore_patterns("d405_fused", "depth_signal.npz")
    copied = 0
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(source)
        if any(part == "d405_fused" for part in relative.parts) or item.name == "depth_signal.npz":
            continue
        destination = target / relative
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif not destination.exists() or destination.stat().st_size != item.stat().st_size:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
            copied += 1
    del skip
    return copied


def readme(rows: list[dict], worlds: dict) -> str:
    included = [r for r in rows if r["included"] == "yes"]
    table = "\n".join(
        f"| `{r['session']}` | {r['pressed_pads']} | {r['tactile_frames']} | {r['frames_with_force_label']} | "
        f"{r['hold_load_min_N']}-{r['hold_load_max_N']} | {r['sink_max_mm']} | {r['sink_residual_rms_mm']} | "
        f"{r['tactile_load_correlation']} |" for r in included)
    cameras = "\n".join(
        f"| {s} | ({w['color_position_world'][0]:.0f}, {w['color_position_world'][1]:.0f}, "
        f"{w['color_position_world'][2]:.0f}) | {w['pnp']['rms_px']:.2f} px | "
        f"{w['depth_check'].get('median_mm', float('nan')):+.2f} mm |" for s, w in sorted(worlds.items()))
    created = sorted(w["created_utc"][:10] for w in worlds.values())[0] if worlds else "?"
    return f"""# D405 + 4x4 tactile press dataset

Presses of a rectangular indenter on a 4x4 Velostat tactile film taped on a sponge, recorded with
three RealSense D405 depth cameras, the tactile board and a Mark-10 test frame (load and crosshead
travel). Goal of the project: predict force and the deformation of the soft sample from the tactile
frame alone; the cameras and the test frame only provide the training labels.

{len(included)} sessions are in this package. Each session is one position of the indenter on the film
(the sponge was moved between sessions). `sessions.csv` has one row per session.

| session | pads under the indenter | tactile frames | frames with a force label | load at the holds (N) | largest sink (mm) | sink residual (mm) | tactile-load corr. |
|---|---|---|---|---|---|---|---|
{table}

"Pads under the indenter" are the two pads that responded most. "Sink" is explained below.

## What one session contains

```
sessions/capture_YYYYMMDD_HHMMSS/
  sensor_raw.csv            one row per tactile frame (6 fps)
  sensor_timing.csv         when each frame was requested and when it arrived
  session.json              capture settings and statistics
  d405_<serial>/depth/NNNNNNNNN.png   uint16 depth of that tactile frame, 1280x720
  d405_<serial>/color/NNNNNNNNN.jpg   colour image of the same D405 frame
  d405_<serial>/frames.csv            which D405 frame was matched and how far in time
  d405_<serial>/d455.json             intrinsics, depth scale, depth->colour extrinsics
  force_alignment/force_labels.csv    load, travel and sink per tactile frame
  force_alignment/alignment.json      clock anchors and the checks
  force_alignment/alignment.png       load, sink and tactile on one time axis -- look at this first
  force_alignment/<Mark-10 export>.csv  the raw export (its own clock, 100 Hz)
```

`NNNNNNNNN` is the tactile `frame_index`, zero-padded: every tactile frame has exactly one depth
and one colour image per camera, the D405 frame nearest in time (cameras ran at 15 fps; `dt_ms`
in `frames.csv`, median about 17 ms, at most about 50 ms).

### sensor_raw.csv

`host_received_ns, frame_index, device_millis, r1c1_adc12 ... r4c4_adc12`. 12-bit ADC counts of the
16 pads, row-major. **Pressure lowers the reading**; unloaded pads sit near 2300. The response of a
pad is `baseline - value`, with the baseline taken from the first seconds (nothing touches the
sample then). Pad noise is about 10 counts. Pads are 8 x 8 mm.

### force_alignment/force_labels.csv

| column | meaning |
|---|---|
| `frame_index`, `host_received_ns`, `time_s` | the tactile frame; `time_s` counts from the first frame |
| `load_N` | Mark-10 load averaged over 0.33 s around the frame -- use this as the force label |
| `load_instant_N` | load at that instant (the load ripples at about 9 Hz) |
| `travel_mm` | crosshead travel from its start position; the indenter touches the sample after roughly 7.5 mm |
| `export_time_s` | where this frame falls on the Mark-10 export's own clock |
| `sink_mm` | how far the sample surface next to the indenter has sunk, from the D405s (see below) |
| `clock` | `anchored` (between two clock anchors), `extrapolated`, or `outside` (the export does not cover this frame; label columns empty) |

The test frame does not stream to the capture PC and its export clock runs about 7 % slow, unevenly.
The two were tied together through the motion both see: crosshead travel in the export, sink of the
sample in the depth images, with an anchor on every loading and unloading ramp (about 42 per
session). Timing uncertainty of the force labels is about 0.1 s: anchors on unloading ramps sit
0.2-0.25 s after those on loading ramps, and the clock runs between them.

### The press program (the same in every session)

One quick press to 25 mm travel; ten holds of about 10 s at 10, 12, ... 28 mm travel (about 2.5 N
to 22 N) with the crosshead fully retracted in between; a slow ramp (about 0.8 mm/s) to 20 mm, a
hold, and a slow ramp back; one more quick press. The fast ramps move at 8-19 mm/s, so there are
only a few frames on each of them -- the holds and the slow ramp are the reliable parts.

## Cameras and coordinates

Three D405s look down at the sample from different sides. `calibration/d405_world_<serial>.json`
gives each camera's pose in one common world frame (calibrated {created} with a ChArUco board,
factory intrinsics kept):

| camera | position in the world (mm) | re-projection RMS | depth offset on the board |
|---|---|---|---|
{cameras}

- World frame: origin on the platform at one corner of where the calibration board lay, X and Y in
  the plane of the platform, **Z up**, millimetres. The unpressed top of the sponge is at Z of about 44 mm.
- `X_cam = R_world_to_depth @ X_world + t_world_to_depth` for the depth frame (and the same with
  `..._to_color` for the colour camera).
- Depth in mm = PNG value x `depth_scale_m` x 1000 (the scale is 0.0001 m, i.e. 0.1 mm units).
- Each camera has a small systematic depth error; correct it with `depth_correction`:
  `true_mm = (measured_mm - offset_mm) / (1 + scale_error)`. Without it the cameras disagree by
  about 1 mm on a flat surface, with it by 0.1-0.4 mm.
- Depth and colour of a D405 come from the same imager; the depth image uses `depth_intrinsics`
  (no distortion), the colour image `color_intrinsics` with its distortion coefficients (use them
  as ordinary OpenCV coefficients).

`code/fuse_d405s.py` does all of this and is the reference implementation:

```
python code/fuse_d405s.py --session sessions/<capture> --frame 900 --calibration calibration --out somewhere
```

It writes a fused point cloud (`fused.ply`, and `fused_by_camera.ply` with one colour per camera), a
1 mm height map of the world XY rectangle `--roi` (`heightmap.npy`, Z in mm, NaN where no camera
sees) and a picture. It needs only numpy and OpenCV. The deformation of a frame is its height map
minus the height map of an unpressed frame of the same session (the first seconds of every session
are unpressed).

`sink_mm` in the labels is the simplest such number: the median height change of the sample cells
that go lowest in that session (a ring next to the indenter). It follows the crosshead travel to
0.2-0.3 mm rms ("sink residual" above) and returns to about 0.3 mm between presses, because the
sponge recovers slowly.

## What to keep in mind

- **The contact area itself is hidden.** The indenter covers the pads it presses; the cameras see the
  surface around it. The depth under the indenter is the crosshead travel minus the travel at contact.
- **The sponge was moved between sessions**, the cameras and the world frame were not. The film
  therefore sits at a different world position in each session; nothing in this package locates the
  pads in the world yet (they are visible in the colour images as black squares).
- **The force depends on history, the shape does not.** At the same travel the load is much lower on
  unloading than on loading (slow ramp, 16 mm travel: about 12 N against 4 N) and it relaxes 10-15 %
  during a hold, while the sink is the same within 0.1 mm.
- **A single pad saturates** at roughly 400-450 counts (about 9 N on it); beyond that the response
  grows by spreading to neighbouring pads.
- The film is taped on, wrinkles at deep presses and its lead wires show as thin outliers in the
  height maps.
- Sessions in which a tactile line lost contact were left out of the package (see `sessions.csv`).
- Camera calibration was done once ({created}) and not re-checked afterwards.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder holding the capture_* sessions")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=REPO_ROOT / "calibration")
    parser.add_argument("--exclude", nargs="*", default=[], metavar="CAPTURE", help="session names to leave out")
    parser.add_argument("--zip", action="store_true", help="also write <out>.zip (no compression)")
    parser.add_argument("--dry-run", action="store_true", help="only list what would be packaged")
    args = parser.parse_args()

    sessions = sorted(p for p in args.root.glob("capture_*") if p.is_dir())
    rows = []
    for session in sessions:
        row = describe(session)
        if session.name in args.exclude and row["included"] == "yes":
            row.update(included="no", reason="excluded on the command line")
        rows.append(row)
        print(f"{row['session']}: " + (f"{row.get('pressed_pads', '?')}, {row.get('tactile_frames', '?')} frames"
                                       if row["included"] == "yes" else f"LEFT OUT -- {row['reason']}"))
    if not any(r["included"] == "yes" for r in rows):
        sys.exit("no session is ready to package")
    if args.dry_run:
        return 0

    out = args.out.expanduser().resolve()
    (out / "sessions").mkdir(parents=True, exist_ok=True)
    worlds = {}
    (out / "calibration").mkdir(exist_ok=True)
    for path in sorted(args.calibration.glob("d405_world_*.json")):
        shutil.copy2(path, out / "calibration" / path.name)
        world = json.loads(path.read_text(encoding="utf-8"))
        worlds[str(world["serial"])] = world
    (out / "code").mkdir(exist_ok=True)
    for path in CODE:
        shutil.copy2(path, out / "code" / path.name)
    for row in rows:
        if row["included"] == "yes":
            copied = copy_session(args.root / row["session"], out / "sessions" / row["session"])
            print(f"  {row['session']}: {copied} files copied")
    for stale in sorted(p for p in (out / "sessions").iterdir() if p.is_dir()):
        if stale.name not in {r["session"] for r in rows if r["included"] == "yes"}:
            print(f"  NOTE: {stale.name} is in the package but no longer qualifies; remove it by hand if unwanted")
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("session", "included", "reason"), k))
    with (out / "sessions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / "README.md").write_text(readme(rows, worlds), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"package: {out}  ({size / 1024 ** 3:.1f} GB, {sum(r['included'] == 'yes' for r in rows)} sessions)")
    if args.zip:
        archive = out.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED, allowZip64=True) as handle:
            for item in sorted(out.rglob("*")):
                if item.is_file():
                    handle.write(item, Path(out.name) / item.relative_to(out))
        print(f"archive: {archive}  ({archive.stat().st_size / 1024 ** 3:.1f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
