#!/usr/bin/env python3
"""Delete the camera frames of an aligned session that show nothing: no contact, or a hold repeated.

    python trim_session.py <session>            report what would go (nothing is deleted)
    python trim_session.py <session> --apply    delete

Run it AFTER align_force_d405.py and after looking at its alignment.png: the alignment
needs every frame, and the deleted images cannot be brought back.

Only images are deleted (d405_<serial>/depth/*.png, color/*.jpg). sensor_raw.csv,
sensor_timing.csv, frames.csv and force_alignment/force_labels.csv keep every row, so
the tactile signal and the force stay complete at 6 Hz; force_alignment/kept_frames.csv
says which frames still have images, and why.

A frame keeps its images when one of these holds:
  rest     it is in the first --rest-s seconds (the unpressed reference of the deformation)
  contact  the load is above --load-n or the surface sits lower than --sink-mm, or it is
           within --before-s before / --after-s after such a frame (approach and recovery)
With --hold-every S, frames inside a hold (crosshead still, in contact) are thinned to one
every S seconds: the surface does not move there, only force and tactile signal relax, and
those stay complete in the CSV files.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


def column(rows, key):
    return np.array([float(r[key]) if r[key] not in ("", "nan", "None") else np.nan for r in rows])


def spread(mask: np.ndarray, before: int, after: int) -> np.ndarray:
    """True wherever a True of `mask` lies up to `after` frames earlier or `before` frames later."""
    out = mask.copy()
    for shift in range(1, before + 1):
        out[:-shift] |= mask[shift:]
    for shift in range(1, after + 1):
        out[shift:] |= mask[:-shift]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--apply", action="store_true", help="delete; without it only the report is printed")
    parser.add_argument("--rest-s", type=float, default=5.0)
    parser.add_argument("--load-n", type=float, default=0.15)
    parser.add_argument("--sink-mm", type=float, default=0.4)
    parser.add_argument("--before-s", type=float, default=1.0)
    parser.add_argument("--after-s", type=float, default=2.0)
    parser.add_argument("--hold-every", type=float, default=0.0, metavar="S",
                        help="keep one frame every S seconds inside a hold; 0 = keep them all")
    parser.add_argument("--hold-mm", type=float, default=0.05,
                        help="the crosshead counts as still when it moves less than this in a second")
    args = parser.parse_args()

    session = args.session.expanduser().resolve()
    labels = session / "force_alignment" / "force_labels.csv"
    if not labels.is_file():
        sys.exit(f"{labels} is missing: align the session first (align_force_d405.py)")
    with labels.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    index = np.array([int(r["frame_index"]) for r in rows])
    time_s, load, sink, travel = (column(rows, k) for k in ("time_s", "load_N", "sink_mm", "travel_mm"))
    per_s = max(1, int(round(1.0 / float(np.median(np.diff(time_s))))))

    rest = time_s < time_s[0] + args.rest_s
    touching = (np.nan_to_num(load) > args.load_n) | (np.nan_to_num(sink) > args.sink_mm)
    contact = spread(touching, int(round(args.before_s * per_s)), int(round(args.after_s * per_s)))
    keep = rest | contact
    reason = np.where(rest, "rest", np.where(touching, "contact", np.where(contact, "margin", "")))

    thinned = 0
    if args.hold_every > 0:
        moved = np.full(len(rows), np.inf)
        half = max(1, per_s // 2)
        for i in range(len(rows)):
            window = travel[max(0, i - half):i + half + 1]
            if np.isfinite(window).all():
                moved[i] = window.max() - window.min()
        hold = touching & (moved < args.hold_mm) & ~rest
        last = -np.inf
        for i in np.flatnonzero(hold):
            if i > 0 and not hold[i - 1]:
                last = -np.inf                      # the first frame of every hold stays
            if time_s[i] - last >= args.hold_every - 1e-6:
                last = time_s[i]
            else:
                keep[i], reason[i] = False, "hold, thinned"
                thinned += 1

    doomed, size = [], 0
    cameras = sorted(p for p in session.glob("d405_*") if p.is_dir())
    for camera in cameras:
        for i in index[~keep]:
            for path in (camera / "depth" / f"{i:09d}.png", camera / "color" / f"{i:09d}.jpg"):
                if path.is_file():
                    doomed.append(path)
                    size += path.stat().st_size
    total = sum(p.stat().st_size for c in cameras for p in c.rglob("*") if p.is_file())

    print(f"{session.name}: {len(rows)} frames, {len(cameras)} cameras")
    print(f"  keep {int(keep.sum())} ({100 * keep.mean():.0f} %): rest {int(rest.sum())}, "
          f"contact {int((touching & keep & ~rest).sum())}, approach/recovery {int((contact & ~touching & ~rest).sum())}")
    print(f"  drop {int((~keep).sum())}: no contact {int((~keep).sum()) - thinned}, repeated hold frames {thinned}")
    print(f"  images: {len(doomed)} files, {size / 1e9:.2f} GB of {total / 1e9:.2f} GB")
    if not args.apply:
        print("nothing deleted; add --apply to delete")
        return 0
    if not (session / "force_alignment" / "alignment.json").is_file():
        sys.exit("force_alignment/alignment.json is missing; not deleting")
    with (session / "force_alignment" / "kept_frames.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "has_images", "reason"])
        writer.writerows(zip(index.tolist(), keep.astype(int).tolist(), reason.tolist()))
    for path in doomed:
        path.unlink()
    (session / "trim.json").write_text(json.dumps({
        "tool": Path(__file__).name, "frames": len(rows), "frames_with_images": int(keep.sum()),
        "files_deleted": len(doomed), "bytes_deleted": size,
        "rule": {k: getattr(args, k) for k in ("rest_s", "load_n", "sink_mm", "before_s", "after_s",
                                               "hold_every", "hold_mm")},
        "note": "Images only. Every CSV keeps all frames; force_alignment/kept_frames.csv lists the frames "
                "that still have images. Re-running align_force_d405.py needs force_alignment/depth_signal.npz."},
        indent=2), encoding="utf-8")
    print(f"deleted {len(doomed)} files, {size / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
