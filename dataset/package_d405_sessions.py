#!/usr/bin/env python3
"""Collect aligned D405 + tactile sessions into one folder to hand to someone else.

    python package_d405_sessions.py C:\\tactile_data\\press_20261206 --out C:\\tactile_data\\share_d405_4x4
    python package_d405_sessions.py ... --zip          also write <out>.zip (stored, not compressed)

A session is taken when align_force_d405.py has labelled it and found no hold
with a lost tactile signal; the others are only listed on the console, with the
reason. Run it again after recording more: files already copied are skipped.

The dataset plan is eight indenter positions on the 4x4 film, two pads each:
rows 1-4, left (columns 1+2) or right (columns 3+4). The position is read from
the two pads that responded most, and the sessions are numbered in the order
they were planned (GROUPS below). A session at any other position, or a second
one at a position already taken, goes in as "optional".

<root>/package_notes.json, if present, maps a capture name to a remark for the
README, e.g. {"capture_20261207_203442": "pads r4c1/r4c2 saturate early"}.

What goes into <out>:
    README.md               what everything is (written for the person receiving it)
    sessions.csv            one row per packaged session
    calibration/            d405_world_<serial>.json of the cameras
    code/                   fuse_d405s.py, align_force_d405.py, capture_d405s_tactile.py
    sessions/<name>/        sensor_raw.csv, sensor_timing.csv, session.json,
                            d405_<serial>/depth|color|frames.csv|d455.json,
                            force_alignment/ (labels, checks, picture, the Mark-10 export)
Left out: d405_fused/ test outputs and the cached depth signal.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE = [REPO_ROOT / "reconstruction" / "scripts" / "fuse_d405s.py",
        REPO_ROOT / "sensor-data-collection" / "Python files" / "align_force_d405.py",
        REPO_ROOT / "sensor-data-collection" / "Python files" / "capture_d405s_tactile.py"]
# (row, side) -> group number, in the order the positions were recorded.
GROUPS = {(1, "left"): 1, (1, "right"): 2, (2, "right"): 3, (2, "left"): 4,
          (3, "right"): 5, (3, "left"): 6, (4, "right"): 7, (4, "left"): 8}


def describe(session: Path) -> dict:
    """Facts about one session for sessions.csv, or the reason it is not packaged."""
    row = {"capture": session.name, "included": "no", "reason": ""}
    alignment = session / "force_alignment" / "alignment.json"
    if (session / "discarded.txt").exists():
        return {**row, "reason": "marked as discarded on the collection page"}
    if not (session / "sensor_raw.csv").exists():
        return {**row, "reason": "no sensor_raw.csv"}
    if not alignment.exists():
        return {**row, "reason": "not aligned (run align_force_d405.py)"}
    a = json.loads(alignment.read_text(encoding="utf-8"))
    checks = a["checks"]
    data = np.array([[float(v) for v in r] for r in
                     list(csv.reader((session / "sensor_raw.csv").open(encoding="utf-8")))[1:]])
    adc = data[:, 3:]
    drop = np.median(adc[:24], 0) - adc.min(0)                      # pressure lowers the reading
    side_count = int(round(np.sqrt(adc.shape[1])))
    top = sorted((int(i) // side_count + 1, int(i) % side_count + 1) for i in np.argsort(drop)[::-1][:2])
    rows_hit, cols_hit = {r for r, _ in top}, {c for _, c in top}
    side = "left" if cols_hit == {1, 2} else "right" if cols_hit == {3, 4} else "middle"
    pad_row = top[0][0] if len(rows_hit) == 1 else 0
    holds = checks.get("holds", [])
    info = json.loads((session / "session.json").read_text(encoding="utf-8")) if (session / "session.json").exists() else {}
    condition = info.get("condition") or {}             # sponge / indenter / position, from collect_app.py
    short = [f"{serial[-4:]}: {c['tactile_frames_without_depth']}" for serial, c in sorted((info.get("d405") or {}).items())
             if c.get("tactile_frames_without_depth")]
    row.update({
        "sponge": condition.get("sponge") or "", "indenter": condition.get("indenter") or "",
        "position": condition.get("position") or "", "holds": len(holds),
        "frames_without_image": "; ".join(short),
        "pad_row": pad_row, "side": side, "pressed_pads": "+".join(f"r{r}c{c}" for r, c in top),
        "strongest_pad_counts": int(drop.max()), "pads_over_100_counts": int((drop > 100).sum()),
        "tactile_frames": len(adc), "frames_with_force_label": a["frames_labelled"],
        "duration_s": round((data[-1, 0] - data[0, 0]) / 1e9, 1),
        "hold_load_min_N": round(min(h["load_N"] for h in holds), 1) if holds else "",
        "hold_load_max_N": round(max(h["load_N"] for h in holds), 1) if holds else "",
        "tactile_sum_min_counts": round(min(h["tactile_sum"] for h in holds)) if holds else "",
        "tactile_sum_max_counts": round(max(h["tactile_sum"] for h in holds)) if holds else "",
        "sink_max_mm": round(max(a["static_curve"]["sink_mm"]), 2),
        "anchors": len(a["anchors"]), "anchors_rejected": a["anchors_rejected"],
        "sink_residual_rms_mm": round(checks["sink_residual_rms_mm"], 2),
        "unload_minus_load_s": round(float(np.mean(checks["unload_minus_load_s"])), 2),
        "tactile_load_correlation": round(checks["tactile_load_correlation"], 3),
        "tactile_gaps": "; ".join(f"{d:.1f} s at {t:.0f} s" for t, d in checks["tactile_gaps_s"]),
        "mark10_export": a["export"]})
    if "holds" not in checks:
        return {**row, "reason": "aligned with an old align_force_d405.py (no hold check); re-run it"}
    lost = len(checks.get("holds_with_lost_tactile_signal") or [])
    row["holds_with_lower_tactile_signal"] = lost
    if lost and not row["position"]:                    # on-pad presses of the first data set: a lost wire
        return {**row, "reason": f"tactile signal lost in {lost} hold(s)"}
    return {**row, "included": "yes"}


def name_sessions(rows: list[dict]) -> None:
    """Give every packaged session its group number (or 'optional') and folder name."""
    taken = set()
    for row in sorted((r for r in rows if r["included"] == "yes"), key=lambda r: r["capture"], reverse=True):
        if row["sponge"] and row["indenter"] and row["position"]:   # a planned condition: named after it
            key = (row["sponge"], row["indenter"], row["position"])
            label = f"{row['sponge']}_{row['indenter']}_{row['position'].replace('_', '-')}"
            row["group"] = label if key not in taken else "optional"
            row["folder"] = label if key not in taken else f"optional_{label}_{row['capture'].split('_')[2]}"
            taken.add(key)
            continue
        key = (row["pad_row"], row["side"])                         # the newest capture of a position wins
        if key in GROUPS and key not in taken:
            taken.add(key)
            row["group"] = GROUPS[key]
            row["folder"] = f"group{GROUPS[key]}_row{row['pad_row']}_{row['side']}"
        else:
            row["group"] = "optional"
            place = f"row{row['pad_row']}_{row['side']}" if row["pad_row"] else "mixed_rows"
            row["folder"] = f"optional_{place}_{row['capture'].split('_')[1]}"


def copy_session(source: Path, target: Path, link: bool = False) -> int:
    copied = 0
    for item in sorted(source.rglob("*")):
        relative = item.relative_to(source)
        if "d405_fused" in relative.parts or item.name == "depth_signal.npz":
            continue
        destination = target / relative
        if item.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif not destination.exists() or destination.stat().st_size != item.stat().st_size:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if link:                                  # a second name for the same file: no extra disk space
                destination.unlink(missing_ok=True)
                os.link(item, destination)
            else:
                shutil.copy2(item, destination)
            copied += 1
    return copied


def session_table(rows: list[dict]) -> str:
    head = ("| folder | pads under the indenter | tactile frames | with a force label | load at the holds (N) | "
            "tactile sum at the holds (counts) | largest sink (mm) | sink residual (mm) | tactile-load corr. |\n"
            "|---|---|---|---|---|---|---|---|---|\n")
    return head + "\n".join(
        f"| `{r['folder']}` | {r['pressed_pads']} | {r['tactile_frames']} | {r['frames_with_force_label']} | "
        f"{r['hold_load_min_N']:.1f}-{r['hold_load_max_N']:.1f} | {r['tactile_sum_min_counts']}-{r['tactile_sum_max_counts']} | "
        f"{r['sink_max_mm']:.1f} | {r['sink_residual_rms_mm']:.2f} | {r['tactile_load_correlation']:.2f} |" for r in rows)


def condition_table(rows: list[dict], plan: dict) -> str:
    head = ("| folder | sponge | indenter | position | indenter centre x, y (mm) | pads that responded most | tactile frames | "
            "with a force label | holds | load at the holds (N) | largest sink (mm) | sink residual (mm) | tactile-load corr. |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for r in rows:
        spot = plan.get((r["sponge"], r["indenter"], r["position"]), {})
        centre = f"{spot['x']:g}, {spot['y']:g}" if "x" in spot else ""
        lines.append(f"| `{r['folder']}` | {r['sponge']} | {r['indenter']} | {r['position']} | {centre} | {r['pressed_pads']} | "
                     f"{r['tactile_frames']} | {r['frames_with_force_label']} | {r['holds']} | "
                     f"{r['hold_load_min_N']:.1f}-{r['hold_load_max_N']:.1f} | {r['sink_max_mm']:.1f} | "
                     f"{r['sink_residual_rms_mm']:.2f} | {r['tactile_load_correlation']:.2f} |")
    return head + "\n".join(lines)


def campaign_sessions_text(rows: list[dict], plan: dict, indenters: dict) -> str:
    """The 'sessions' section for a campaign recorded with collect_app.py (sponge x indenter x position)."""
    used = sorted({r["indenter"] for r in rows})
    faces = "\n".join(f"- `{k}`: {indenters[k]['label']} (mm)" + (f", contact area {indenters[k]['area']} mm2" if indenters[k].get("area") else "")
                      for k in used if k in indenters)
    spots = "\n".join(f"- `{r['position']}` ({r['indenter']}): {plan[(r['sponge'], r['indenter'], r['position'])].get('desc', '')}"
                      for r in rows if (r["sponge"], r["indenter"], r["position"]) in plan)
    return f"""Each session is one condition: a sponge (`A`, `B`, `C`: three different sponges, one tactile film moved from
sponge to sponge), an indenter shape and a position on the film. The sample was moved under the indenter
between sessions; the press program is the same in all of them. The folder name is
`<sponge>_<indenter>_<position>`. This package holds {len(rows)} condition(s); the campaign is still being recorded.

{condition_table(rows, plan)}

Indenters in this package:

{faces or "- see sessions.csv"}

Positions (planned, set by hand, so good to a few mm): x to the right and y downwards from the film centre in a
top view with pad R1C1 at the top left; the pads are 8 x 8 mm on a 21.5 mm pitch, so the pad centres are at
-32.25, -10.75, 10.75 and 32.25 mm. Not every position is on the pads: some cover a pad partly, some none.

{spots or "- see sessions.csv"}
"""


def readme(rows: list[dict], worlds: dict, plan: dict | None = None, indenters: dict | None = None) -> str:
    campaign = all(r["sponge"] and r["indenter"] and r["position"] for r in rows)
    groups = sorted((r for r in rows if r["group"] != "optional"), key=lambda r: str(r["group"]))
    optional = [r for r in rows if r["group"] == "optional"]
    missing = [] if campaign else sorted(set(GROUPS.values()) - {r["group"] for r in groups})
    anchors = f"{min(r['anchors'] for r in rows)}-{max(r['anchors'] for r in rows)}"
    frames = int(np.median([r["tactile_frames"] for r in rows]))
    labelled = int(np.median([r["frames_with_force_label"] for r in rows]))
    loads = f"{min(r['hold_load_min_N'] for r in rows):.1f} N to {max(r['hold_load_max_N'] for r in rows):.1f} N"
    per_session = f"{sum(r['bytes'] for r in rows) / len(rows) / 1e9:.1f}"
    sessions_text = campaign_sessions_text(groups, plan or {}, indenters or {}) if campaign else f"""The indenter covers two neighbouring pads. The 16 pads were covered in eight positions -- rows 1 to 4,
left half (columns 1+2) or right half (columns 3+4) -- one session per position. The sponge was
moved under the indenter between sessions; the press program is the same in all of them.

{session_table(groups)}
"""
    remarks = "\n".join(f"- `{r['folder']}`: {r['note']}" for r in groups + optional if r.get("note"))
    cameras = "\n".join(
        f"| {s} | ({w['color_position_world'][0]:.0f}, {w['color_position_world'][1]:.0f}, "
        f"{w['color_position_world'][2]:.0f}) | {w['pnp']['rms_px']:.2f} px | "
        f"{w['depth_check'].get('median_mm', float('nan')):+.2f} mm |" for s, w in sorted(worlds.items()))
    created = sorted(w["created_utc"][:10] for w in worlds.values())[0] if worlds else "?"
    example = groups[0]["folder"] if groups else rows[0]["folder"]
    optional_text = ("\n### Optional sessions\n\nExtra recordings: an earlier take of a condition, or not one of the planned positions. "
                     "Same layout and labels; use them or not.\n\n" + session_table(optional) + "\n") if optional else ""
    missing_text = (f"\nNot in this package yet: group(s) {', '.join(map(str, missing))}.\n" if missing else "")
    return f"""# D405 + 4x4 tactile press dataset

Presses of an indenter on a 4x4 Velostat tactile film taped on a sponge, recorded with
several RealSense D405 depth cameras (one d405_<serial> folder each), the tactile board and a Mark-10 test frame (load and crosshead
travel). Goal of the project: predict force and the deformation of the soft sample from the tactile
frame alone; the cameras and the test frame only provide the training labels.

## The sessions

{sessions_text}{missing_text}{optional_text}
Columns: "pads under the indenter" / "pads that responded most" are the two pads with the largest drop. "Tactile sum" is the summed
drop of all pads, lightest to heaviest hold. "Sink" and its residual are explained below.
`sessions.csv` has the same rows with more columns, including the original capture name.

Remarks on single sessions:

{remarks or "- none"}

In every session here the force alignment found its anchors ({anchors} per session). A second check looks
for holds whose summed tactile signal is less than half that of a lighter hold of the same session
(what a tactile wire losing contact looks like); sessions where it fires are named in the remarks above.

## What one session contains

```
sessions/{example}/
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

`NNNNNNNNN` is the tactile `frame_index`, zero-padded: a tactile frame has one depth and one colour
image per camera, the D405 frame nearest in time (the cameras ran at 15 fps; `dt_ms` in `frames.csv`,
median about 17 ms). A camera that dropped out for a moment leaves frames without an image: they are
listed in the remarks above and as `frames_without_image` in `sessions.csv`; `frames.csv` of that camera
has the frames that do exist. A session is typically {frames} frames and about {per_session} GB.

### sensor_raw.csv

`host_received_ns, frame_index, device_millis, r1c1_adc12 ... r4c4_adc12`. 12-bit ADC counts of the
16 pads, row-major (`r2c3` = row 2, column 3). **Pressure lowers the reading**; unloaded pads sit
near 2300. The response of a pad is `baseline - value`, with the baseline taken from the first
seconds of the session (nothing touches the sample then). Pad noise is about 10 counts. Pads are
8 x 8 mm.

### force_alignment/force_labels.csv

| column | meaning |
|---|---|
| `frame_index`, `host_received_ns`, `time_s` | the tactile frame; `time_s` counts from the first frame |
| `load_N` | Mark-10 load averaged over 0.33 s around the frame -- use this as the force label |
| `load_instant_N` | load at that instant (the load ripples at about 9 Hz) |
| `travel_mm` | crosshead travel from its start position; the indenter touches the sample after roughly 7 mm |
| `export_time_s` | where this frame falls on the Mark-10 export's own clock |
| `sink_mm` | how far the sample surface next to the indenter has sunk, from the D405s (see below) |
| `clock` | `anchored` (between two clock anchors), `extrapolated`, or `outside` (the export does not cover this frame; the label columns are empty) |

About {labelled} frames per session carry labels; the rest are before the press program started or after
it ended.

The test frame does not stream to the capture PC and its export clock runs about 7 % slow, unevenly.
The two recordings were tied together through the motion both see: crosshead travel in the export,
sink of the sample in the depth images, with an anchor on every loading and unloading ramp. Timing
uncertainty of the force labels is about 0.1 s: anchors on unloading ramps sit 0.2-0.3 s after those
on loading ramps, and the clock runs between them.

### The press program (the same in every session)

One quick press to 25 mm travel; ten holds of about 10 s at 10, 12, ... 28 mm travel (about
{loads} here) with the crosshead fully retracted in between; a slow ramp (about 0.8 mm/s) to 20 mm, a
hold, and a slow ramp back; one more quick press. The fast ramps move at 8-19 mm/s, so there are
only a few frames on each of them -- the holds and the slow ramp are the reliable parts.

## Cameras and coordinates

The D405s look down at the sample from different sides. `calibration/d405_world_<serial>.json`
gives each camera's pose in one common world frame (calibrated {created} with a ChArUco board,
factory intrinsics kept):

| camera | position in the world (mm) | re-projection RMS | depth offset on the board |
|---|---|---|---|
{cameras}

- World frame: origin on the platform at one corner of where the calibration board lay, X and Y in
  the plane of the platform, **Z up**, millimetres.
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
python code/fuse_d405s.py --session sessions/{example} --frame 900 --calibration calibration --out somewhere
```

It writes a fused point cloud (`fused.ply`, and `fused_by_camera.ply` with one colour per camera), a
1 mm height map of the world XY rectangle `--roi` (`heightmap.npy`, Z in mm, NaN where no camera
sees) and a picture. It needs only numpy and OpenCV. The deformation of a frame is its height map
minus the height map of an unpressed frame of the same session (the first seconds of every session
are unpressed). `code/align_force_d405.py` is how the force labels were made; it is included for
reference and is not needed to use the data.

`sink_mm` in the labels is the simplest such deformation number: the median height change of the
sample cells that go lowest in that session (a ring next to the indenter). It follows the crosshead
travel to 0.2-0.4 mm rms ("sink residual" above) and stays at about 0.3 mm between presses, because
the sponge recovers slowly.

## What to keep in mind

- **The contact area itself is hidden.** The indenter covers the pads it presses; the cameras see the
  surface around it. The depth under the indenter is the crosshead travel minus the travel at contact.
- **The sponge was moved between sessions**, the cameras and the world frame were not. The film
  therefore sits at a different world position in each session; nothing in this package locates the
  pads in the world (they are visible in the colour images as black squares).
- **The force depends on history, the shape does not.** At the same travel the load is much lower on
  unloading than on loading (slow ramp, 16 mm travel: about 10-12 N against 4 N) and it relaxes
  10-15 % during a hold, while the sink is the same within 0.1 mm.
- **Pads differ a lot in sensitivity.** The strongest pad of a session reaches anything from about
  {min(r['strongest_pad_counts'] for r in rows)} to {max(r['strongest_pad_counts'] for r in rows)} counts at the heaviest hold, and a single pad flattens out well before the load does; at
  higher loads the response grows mostly by spreading to neighbouring pads. Use the whole 4x4 frame.
- The film is taped on, wrinkles at deep presses, and its lead wires show as thin outliers in the
  height maps.
- Camera calibration was done once ({created}) and was not re-checked afterwards.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="folder holding the capture_* sessions")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=REPO_ROOT / "calibration")
    parser.add_argument("--exclude", nargs="*", default=[], metavar="CAPTURE", help="capture names to leave out")
    parser.add_argument("--zip", action="store_true", help="also write <out>.zip (no compression)")
    parser.add_argument("--link", action="store_true",
                        help="hard-link the session files instead of copying them (same disk only; uses no extra space)")
    parser.add_argument("--dry-run", action="store_true", help="only list what would be packaged")
    args = parser.parse_args()

    notes_file = args.root / "package_notes.json"
    notes = json.loads(notes_file.read_text(encoding="utf-8")) if notes_file.exists() else {}
    rows = []
    for session in sorted(p for p in args.root.glob("capture_*") if p.is_dir()):
        row = describe(session)
        if session.name in args.exclude and row["included"] == "yes":
            row.update(included="no", reason="excluded on the command line")
        rows.append(row)
    name_sessions(rows)
    for row in rows:
        if row["included"] == "yes":
            remark = [notes[row["capture"]]] if row["capture"] in notes else []
            if row["tactile_gaps"] and not remark:           # a hand-written note already covers its gaps
                remark.append(f"tactile frames missing for {row['tactile_gaps']} into the session "
                              "(a lost reply of the tactile board).")
            if row.get("holds_with_lower_tactile_signal"):
                remark.append(f"in {row['holds_with_lower_tactile_signal']} hold(s) the summed tactile signal is less than half that of a "
                              "lighter hold. With the indenter only partly on the pads this can be the film shifting; "
                              "it can also be a wire losing contact. Look at alignment.png before using the tactile data.")
            if row["frames_without_image"]:
                remark.append(f"tactile frames without a depth image (camera: count): {row['frames_without_image']} "
                              "-- that camera restarted during the recording.")
            row["note"] = " ".join(remark)
            print(f"{row['capture']} -> {row['folder']}  ({row['pressed_pads']}, {row['tactile_frames']} frames)")
        else:
            print(f"{row['capture']}: LEFT OUT -- {row['reason']}")
    packaged = [r for r in rows if r["included"] == "yes"]
    if not packaged:
        sys.exit("no session is ready to package")
    campaign = all(r["sponge"] and r["indenter"] and r["position"] for r in packaged)
    missing = [] if campaign else sorted(set(GROUPS.values()) - {r["group"] for r in packaged})
    if missing:
        print(f"groups still missing: {missing}")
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
    for row in packaged:
        copied = copy_session(args.root / row["capture"], out / "sessions" / row["folder"], args.link)
        row["bytes"] = sum(f.stat().st_size for f in (out / "sessions" / row["folder"]).rglob("*") if f.is_file())
        print(f"  {row['folder']}: {copied} files copied")
    for stale in sorted(p for p in (out / "sessions").iterdir() if p.is_dir()):
        if stale.name not in {r["folder"] for r in packaged}:
            print(f"  NOTE: sessions/{stale.name} is in the package folder but not part of this build; remove it by hand")
    fields = ["group", "folder", "capture", "pressed_pads"] + sorted(
        k for k in packaged[0] if k not in ("group", "folder", "capture", "pressed_pads", "included", "reason", "bytes"))
    with (out / "sessions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(packaged, key=lambda r: (r["group"] == "optional", str(r["group"]))))
    plan, indenters = {}, {}
    if (args.root / "plan.json").exists():                         # the campaign plan of collect_app.py
        plan = {(r["sponge"], r["indenter"], r["position"]): r
                for r in json.loads((args.root / "plan.json").read_text(encoding="utf-8"))}
        sys.path.insert(0, str(CODE[1].parent))
        from collect_app import INDENTERS as indenters
    (out / "README.md").write_text(readme(packaged, worlds, plan, indenters), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"package: {out}  ({size / 1024 ** 3:.1f} GB, {len(packaged)} sessions)")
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
