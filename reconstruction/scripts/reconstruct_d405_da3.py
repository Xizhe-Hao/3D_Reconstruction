#!/usr/bin/env python3
"""Height maps of a four-D405 press session: the measured depth, and optionally DA3 next to it.

    python scripts/reconstruct_d405_da3.py --session data/press_20261214/A_A1_gap-center \
        --calibration data/press_20261214/calibration --output outputs/press_20261214/A_A1_gap-center \
        --frames auto

The measured, depth-corrected D405 depth of every tactile frame is fused on a world XY grid exactly
as fuse_d405s.py does; this is the surface the deformation labels come from. With --da3 the four
colour images also go through DA3 with the calibrated poses and intrinsics (so its depth comes out
metric, in the same world frame) and its surface is put on the same grid, to compare the two.
Without --da3 nothing here needs a GPU or torch.

    <output>/frames/NNNNNNNNN.npz    measured_mm (and da3_mm): Z (mm) per cell, NaN where nothing is seen
                                     (float16; same grid as fuse_d405s.py: row = Y, column = X);
                                     cameras: how many cameras see each cell
    <output>/frames/NNNNNNNNN.json   coverage, cameras used, timing, and how far DA3 is from the measured
    <output>/grid.json               the grid definition

--frames auto takes the frames worth reconstructing from force_alignment/force_labels.csv: every
frame in contact (load above --contact-n, padded by two frames), the first unpressed frames of the
session (the reference a deformation is measured from) and a few frames of every gap between
presses (zero-force examples; the sponge is still recovering there). --chunk I/N takes the I-th of
N parts of the selection, for array jobs.

A frame whose .json already exists with the same settings is skipped, so a job can be resubmitted.
--save-clouds also writes da3.ply and measured.ply per frame (large; for looking at single frames).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from fuse_d405s import camera_points, cell_heights, load_worlds, write_ply

ROOT = Path(__file__).resolve().parents[1]


def parse_frames(text: str) -> list[int]:
    if ":" in text:
        parts = [int(p) for p in text.split(":")]
        return list(range(parts[0], parts[1], parts[2] if len(parts) > 2 else 1))
    return [int(p) for p in text.split(",") if p]


def select_frames(session: Path, contact_n: float, reference: int, per_gap: int, pad: int = 2) -> dict:
    """Frames worth reconstructing: in contact, the unpressed start, and a few of every gap between presses."""
    import csv
    with (session / "force_alignment" / "force_labels.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    index = np.array([int(r["frame_index"]) for r in rows])
    load = np.array([float(r["load_N"]) if r["load_N"] else np.nan for r in rows])
    touching = np.nan_to_num(load) > contact_n
    contact = np.convolve(touching, np.ones(2 * pad + 1), "same") > 0
    first = int(np.argmax(contact)) if contact.any() else len(rows)
    chosen = {"contact": index[contact].tolist(), "reference": index[:min(reference, max(first - pad, 0))].tolist(),
              "gap": []}
    edges = np.flatnonzero(np.diff(contact.astype(int)))          # last index before every change
    for end_of_press, start_of_next in zip(edges[1::2], edges[2::2]):
        gap = np.arange(end_of_press + 1, start_of_next + 1)
        gap = gap[np.isfinite(load[gap])]
        if len(gap) >= 2 * per_gap:                 # evenly spread, not touching either press
            chosen["gap"] += index[gap[np.linspace(0, len(gap) - 1, per_gap + 2).round().astype(int)[1:-1]]].tolist()
    chosen["frames"] = sorted(set(chosen["contact"] + chosen["reference"] + chosen["gap"]))
    return chosen


def colour_camera(world: dict):
    """Undistortion maps, intrinsics and world-to-camera pose (metres) of one D405 colour camera."""
    ci = world["color_intrinsics"]
    K = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1.0]])
    maps = cv2.initUndistortRectifyMap(K, np.asarray(ci["coeffs"], float), None, K,
                                       (ci["width"], ci["height"]), cv2.CV_32FC1)
    E = np.eye(4, dtype=np.float32)
    E[:3, :3] = np.asarray(world["R_world_to_color"], float)
    E[:3, 3] = np.asarray(world["t_world_to_color"], float) / 1000.0
    return maps, K.astype(np.float32), E


def backproject_mm(depth_m: np.ndarray, K: np.ndarray, E: np.ndarray) -> np.ndarray:
    """World points (mm) of the valid pixels of a depth map (metres) of a camera X_cam = R X_world + t."""
    v, u = np.nonzero(depth_m > 0)
    z = depth_m[v, u].astype(np.float64)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
    return (cam - E[:3, 3].astype(np.float64)) @ E[:3, :3].astype(np.float64) * 1000.0


def in_box(points: np.ndarray, roi, z_range) -> np.ndarray:
    return ((points[:, 0] >= roi[0]) & (points[:, 0] < roi[1]) & (points[:, 1] >= roi[2])
            & (points[:, 1] < roi[3]) & (points[:, 2] >= z_range[0]) & (points[:, 2] < z_range[1]))


def fuse(per_camera: list[np.ndarray]) -> np.ndarray:
    stack = np.stack(per_camera)
    seen = np.isfinite(stack).sum(axis=0)
    with np.errstate(invalid="ignore"):
        return np.where(seen > 0, np.nansum(stack, axis=0) / np.maximum(seen, 1), np.nan)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True, help="folder of d405_world_<serial>.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", default="0",
                        help="comma list, start:stop[:step] of tactile frame_index, or auto (see above)")
    parser.add_argument("--chunk", metavar="I/N", help="the I-th of N parts of the frames (1-based)")
    parser.add_argument("--contact-n", type=float, default=0.2, help="auto: load above this is contact, N")
    parser.add_argument("--reference-frames", type=int, default=30, help="auto: unpressed frames kept at the start")
    parser.add_argument("--gap-frames", type=int, default=5, help="auto: frames kept of every gap between presses")
    parser.add_argument("--list-frames", action="store_true", help="print the selection and exit")
    parser.add_argument("--da3", action="store_true", help="also reconstruct with DA3 (needs a GPU)")
    parser.add_argument("--resolution", type=int, default=1008, help="DA3 processing size (long side)")
    parser.add_argument("--model", type=Path, default=ROOT / "outputs/models/DA3-GIANT")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--roi", type=float, nargs=4, default=[-100.0, 300.0, -235.0, 100.0],
                        metavar=("X0", "X1", "Y0", "Y1"), help="world rectangle of the height maps, mm")
    parser.add_argument("--z-range", type=float, nargs=2, default=[-30.0, 150.0], metavar=("Z0", "Z1"))
    parser.add_argument("--cell", type=float, default=1.0, help="height map cell, mm")
    parser.add_argument("--min-points", type=int, default=3, help="points a camera needs in a cell")
    parser.add_argument("--edge-mm", type=float, default=2.0, help="depth-edge threshold of the measured depth")
    parser.add_argument("--confidence-percentile", type=float, default=20.0,
                        help="DA3 pixels below this percentile of a view's confidence are dropped")
    parser.add_argument("--save-clouds", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.frames == "auto":
        chosen = select_frames(args.session, args.contact_n, args.reference_frames, args.gap_frames)
        frame_list = chosen["frames"]
        (args.output / "selected_frames.json").write_text(json.dumps(
            {"contact_n": args.contact_n, **chosen}), encoding="utf-8")
        print(f"auto: {len(frame_list)} frames ({len(chosen['contact'])} in contact, "
              f"{len(chosen['reference'])} reference, {len(chosen['gap'])} in gaps)")
    else:
        frame_list = parse_frames(args.frames)
    if args.chunk:
        i, n = map(int, args.chunk.split("/"))
        frame_list = frame_list[(i - 1) * len(frame_list) // n:i * len(frame_list) // n]
    if args.list_frames:
        print(",".join(map(str, frame_list)))
        return 0

    worlds = load_worlds(args.calibration)
    serials = sorted(worlds)
    cameras = [colour_camera(worlds[s]) for s in serials]
    K = np.stack([c[1] for c in cameras])
    E = np.stack([c[2] for c in cameras])

    out = args.output / "frames"
    out.mkdir(parents=True, exist_ok=True)
    settings = {"pipeline": "d405-heights/1", "da3": args.da3, "resolution": args.resolution if args.da3 else None,
                "roi_mm": args.roi,
                "z_range_mm": args.z_range, "cell_mm": args.cell, "min_points": args.min_points,
                "edge_mm": args.edge_mm, "confidence_percentile": args.confidence_percentile,
                "cameras": serials,
                "calibration_sha256": hashlib.sha256(b"".join(
                    (args.calibration / f"d405_world_{s}.json").read_bytes() for s in serials)).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    (args.output / "grid.json").write_text(json.dumps({
        **settings, "fingerprint": fingerprint,
        "heightmap": "array[row, col] = Z mm at x = X0 + (col + 0.5) * cell, y = Y0 + (row + 0.5) * cell"},
        indent=2), encoding="utf-8")

    if args.da3:
        import torch
        from depth_anything_3.api import DepthAnything3
        torch.set_num_threads(6)
        cv2.setNumThreads(4)
        model = DepthAnything3.from_pretrained(str(args.model)).to(args.device).eval()

    done = skipped = 0
    for frame in frame_list:
        record = out / f"{frame:09d}.json"
        if record.exists() and json.loads(record.read_text()).get("fingerprint") == fingerprint:
            continue
        start = time.perf_counter()
        images, depths = {}, {}
        for serial, (maps, _, _) in zip(serials, cameras):
            folder = args.session / f"d405_{serial}"
            depth = cv2.imread(str(folder / "depth" / f"{frame:09d}.png"), cv2.IMREAD_UNCHANGED)
            if depth is None:                   # that camera dropped out for this frame
                continue
            depths[serial] = depth
            if args.da3:
                bgr = cv2.imread(str(folder / "color" / f"{frame:09d}.jpg"))
                if bgr is not None:
                    images[serial] = cv2.cvtColor(cv2.remap(bgr, *maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        if not depths:
            record.write_text(json.dumps({"frame": frame, "fingerprint": fingerprint, "skipped": "no depth image"}))
            skipped += 1
            continue

        measured_heights, measured_clouds = [], []
        for serial, depth in depths.items():
            points, _ = camera_points(depth, None, worlds[serial], True, args.edge_mm)
            points = points[in_box(points, args.roi, args.z_range)]
            measured_clouds.append(points)
            measured_heights.append(cell_heights(points, args.roi, args.cell, args.min_points))
        measured = fuse(measured_heights)
        arrays = {"measured_mm": measured.astype(np.float16),
                  "cameras": np.isfinite(np.stack(measured_heights)).sum(axis=0).astype(np.uint8)}
        stats = {"frame": frame, "fingerprint": fingerprint, "cameras": list(depths),
                 "measured_cells": int(np.isfinite(measured).sum())}

        da3_clouds = []
        if args.da3 and len(images) < len(serials):
            stats["da3_skipped"] = "a camera has no colour image"
        elif args.da3:
            started = time.perf_counter()
            views = [images[s] for s in serials]
            prediction = model.inference(views, extrinsics=E.copy(), intrinsics=K.copy(),
                                         align_to_input_ext_scale=True, process_res=args.resolution,
                                         process_res_method="upper_bound_resize")
            raw = np.asarray(prediction.depth, np.float32)
            conf = np.asarray(prediction.conf, np.float32)
            k_out, e_out = np.asarray(prediction.intrinsics), np.asarray(prediction.extrinsics)
            expected = K.copy()
            expected[:, 0] *= raw.shape[2] / views[0].shape[1]
            expected[:, 1] *= raw.shape[1] / views[0].shape[0]
            if (not np.allclose(k_out, expected, rtol=1e-4, atol=1e-3)
                    or not np.allclose(e_out[:, :3], E[:, :3], atol=1e-5)):
                sys.exit("DA3 changed the calibrated field of view or poses")
            da3_heights = []
            for view in range(len(serials)):
                valid = np.isfinite(raw[view]) & (raw[view] > 0) & np.isfinite(conf[view])
                threshold = np.percentile(conf[view][valid], args.confidence_percentile) if valid.any() else 0
                points = backproject_mm(np.where(valid & (conf[view] >= threshold), raw[view], 0),
                                        k_out[view], E[view])
                points = points[in_box(points, args.roi, args.z_range)]
                da3_clouds.append(points)
                da3_heights.append(cell_heights(points, args.roi, args.cell, args.min_points))
            da3 = fuse(da3_heights)
            arrays["da3_mm"] = da3.astype(np.float16)
            diff = (da3 - measured)[np.isfinite(da3) & np.isfinite(measured)]
            stats.update(depth_shape=list(raw.shape), da3_cells=int(np.isfinite(da3).sum()),
                         da3_only_cells=int((np.isfinite(da3) & ~np.isfinite(measured)).sum()),
                         shared_cells=int(len(diff)), da3_s=time.perf_counter() - started,
                         peak_allocated_gib=torch.cuda.max_memory_allocated(args.device) / 1024 ** 3
                         if args.device.startswith("cuda") else None)
            if len(diff):
                stats.update(da3_minus_measured_median_mm=float(np.median(diff)),
                             da3_minus_measured_abs_median_mm=float(np.median(np.abs(diff))),
                             da3_minus_measured_abs_p90_mm=float(np.percentile(np.abs(diff), 90)))
            del prediction
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()
        np.savez_compressed(out / f"{frame:09d}.npz", **arrays)
        if args.save_clouds:
            dest = args.output / "clouds" / f"{frame:09d}"
            dest.mkdir(parents=True, exist_ok=True)
            for name, clouds, tint in (("da3", da3_clouds, (235, 140, 40)), ("measured", measured_clouds, (65, 195, 215))):
                if not clouds:
                    continue
                points = np.concatenate(clouds)
                write_ply(dest / f"{name}.ply", points, np.tile(np.array(tint, np.uint8), (len(points), 1)))
        stats["total_s"] = time.perf_counter() - start
        record.write_text(json.dumps(stats, indent=2))
        print(json.dumps(stats), flush=True)
        done += 1
    print(f"{done} frames reconstructed, {skipped} without any depth image, in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
