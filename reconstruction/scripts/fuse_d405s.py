#!/usr/bin/env python3
"""Fuse the depth maps of the calibrated D405s into one point cloud and height map.

    python fuse_d405s.py --live                 snapshot from the cameras now, then fuse
    python fuse_d405s.py --pose <folder>        a folder of <serial>_color.png / <serial>_depth.png
                                                (a --live snapshot, or a pose_NNN of calibrate_d405s.py)
    python fuse_d405s.py --session <dir> --frame N
                                                frame N of a capture: d405_<serial>/depth/NNNNNNNNN.png

Needs only numpy and OpenCV; --live also needs pyrealsense2 (the capture
environment, "sensor-data-collection/Python files/.venv").

Each camera's depth is corrected with the depth_correction of its
calibration/d405_world_<serial>.json, lifted to 3D with the factory depth
intrinsics and moved into the world frame of calibrate_d405s.py (origin at
the calibration board's first corner, Z up, mm). Pixels on depth edges are
dropped: they are averages of foreground and background that lie on neither.

Written next to the input (or to --out):
    fused.ply             all cameras, real colours
    fused_by_camera.ply   the same points, one colour per camera
    heightmap.npy         Z (mm) on a --cell mm grid over --roi, NaN where no camera sees
    heightmap.png         height, how many cameras see each cell, and each camera's
                          height minus the fused one
    fusion.json           grid definition and the agreement numbers below

"Agreement" is what tells you whether the fusion can be trusted: for every
pair of cameras, the difference of their heights over the cells both see
(median = a systematic offset between them, spread = noise). It is printed
with and without the depth correction.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TINTS = [(235, 60, 60), (60, 200, 60), (40, 140, 235), (235, 200, 40)]      # RGB, one per camera


# ------------------------------------------------------------------ geometry
def load_worlds(folder: Path) -> dict:
    worlds = {}
    for path in sorted(folder.glob("d405_world_*.json")):
        world = json.loads(path.read_text(encoding="utf-8"))
        worlds[str(world["serial"])] = world
    if not worlds:
        sys.exit(f"no d405_world_<serial>.json in {folder}; run calibration/calibrate_d405s.py --install")
    return worlds


def camera_points(depth_raw: np.ndarray, colour: np.ndarray | None, world: dict, corrected: bool,
                  edge_mm: float, stride: int = 1):
    """World points (mm) and their RGB colours from one camera's depth map.

    stride > 1 keeps every stride-th pixel in both directions (after the edge
    test, which needs the neighbours): for per-frame work on long recordings.
    """
    intr = world["depth_intrinsics"]
    if depth_raw.shape != (intr["height"], intr["width"]):
        sys.exit(f"D405 {world['serial']}: depth is {depth_raw.shape[1]}x{depth_raw.shape[0]} but it was "
                 f"calibrated at {intr['width']}x{intr['height']}; record at the calibrated size")
    z = depth_raw.astype(np.float64) * float(world["depth_scale_m"]) * 1000.0
    ok = z > 0
    # Depth edges: a pixel whose neighbours are much nearer or farther (or missing).
    grown = np.where(ok, z, np.nan)
    steps = [np.abs(grown - np.roll(grown, shift, axis)) for axis in (0, 1) for shift in (1, -1)]
    with np.errstate(invalid="ignore"):
        ok &= np.nan_to_num(np.max(steps, axis=0), nan=np.inf) < edge_mm * np.maximum(z, 1.0) / 200.0
    if stride > 1:
        kept = np.zeros_like(ok)
        kept[::stride, ::stride] = True
        ok &= kept
    correction = world.get("depth_correction") if corrected else None
    if correction:                                  # measured = (1 + scale_error) * true + offset
        z = (z - correction["offset_mm"]) / (1.0 + correction["scale_error"])
    v, u = np.nonzero(ok)
    z = z[ok]
    points = np.stack([(u - intr["ppx"]) / intr["fx"] * z, (v - intr["ppy"]) / intr["fy"] * z, z], 1)
    R, t = np.asarray(world["R_world_to_depth"], float), np.asarray(world["t_world_to_depth"], float)
    in_world = (points - t) @ R

    colours = np.full((len(points), 3), 128, np.uint8)
    if colour is not None:
        extrinsics = world["depth_to_color"]
        R_dc = np.asarray(extrinsics["rotation_col_major"], float).reshape(3, 3).T
        t_dc = np.asarray(extrinsics["translation_m"], float) * 1000.0
        ci = world["color_intrinsics"]
        K = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1.0]])
        pixels, _ = cv2.projectPoints((points @ R_dc.T + t_dc).reshape(-1, 1, 3), np.zeros(3),
                                      np.zeros(3), K, np.asarray(ci["coeffs"], float))
        pixels = np.rint(pixels.reshape(-1, 2)).astype(int)
        inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < colour.shape[1])
                  & (pixels[:, 1] >= 0) & (pixels[:, 1] < colour.shape[0]))
        colours[inside] = colour[pixels[inside, 1], pixels[inside, 0], ::-1]
    return in_world, colours


def cell_heights(points: np.ndarray, roi, cell: float, min_points: int) -> np.ndarray:
    """Median Z of the points in every grid cell; NaN where there are fewer than min_points."""
    x0, x1, y0, y1 = roi
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    ix = np.floor((points[:, 0] - x0) / cell).astype(int)
    iy = np.floor((points[:, 1] - y0) / cell).astype(int)
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat, z = iy[inside] * nx + ix[inside], points[inside, 2]
    heights = np.full(nx * ny, np.nan)
    if len(flat):
        order = np.lexsort((z, flat))
        ids, starts, counts = np.unique(flat[order], return_index=True, return_counts=True)
        enough = counts >= min_points
        heights[ids[enough]] = z[order][starts[enough] + counts[enough] // 2]
    return heights.reshape(ny, nx)


def agreement(heights: dict) -> dict:
    out = {}
    serials = sorted(heights)
    for i, a in enumerate(serials):
        for b in serials[i + 1:]:
            diff = heights[a] - heights[b]
            diff = diff[np.isfinite(diff)]
            if len(diff) < 50:
                out[f"{a}-{b}"] = {"cells": int(len(diff))}
                continue
            median = float(np.median(diff))
            out[f"{a}-{b}"] = {"cells": int(len(diff)), "median_mm": median,
                               "spread_mm": float(1.4826 * np.median(np.abs(diff - median))),
                               "p90_abs_mm": float(np.percentile(np.abs(diff), 90))}
    return out


# ------------------------------------------------------------------ output
def write_ply(path: Path, points: np.ndarray, colours: np.ndarray) -> None:
    vertex = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                          ("r", "u1"), ("g", "u1"), ("b", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points.T.astype(np.float32)
    vertex["r"], vertex["g"], vertex["b"] = colours.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(vertex.tobytes())


def panel(values: np.ndarray, low: float, high: float, colormap: int, title: str, zoom: int):
    level = np.clip((values - low) / max(high - low, 1e-9), 0, 1)
    image = cv2.applyColorMap((np.nan_to_num(level) * 255).astype(np.uint8), colormap)
    image[~np.isfinite(values)] = 40
    image = cv2.resize(image[::-1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)  # Y up
    image = cv2.copyMakeBorder(image, 46, 0, 0, 6, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    cv2.putText(image, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, f"{low:+.1f} .. {high:+.1f}", (4, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (180, 180, 180), 1, cv2.LINE_AA)
    return image


def write_picture(path: Path, fused, seen, heights: dict, deviation_mm: float) -> None:
    finite = fused[np.isfinite(fused)]
    low, high = (np.percentile(finite, [1, 99]) if len(finite) else (0.0, 1.0))
    zoom = max(1, 420 // max(fused.shape))
    tiles = [panel(fused, low, high, cv2.COLORMAP_TURBO, "fused height (mm)", zoom),
             panel(np.where(seen > 0, seen.astype(float), np.nan), 0, len(heights),
                   cv2.COLORMAP_VIRIDIS, "cameras per cell", zoom)]
    for serial, h in heights.items():
        tiles.append(panel(h - fused, -deviation_mm, deviation_mm, cv2.COLORMAP_JET,
                           f"{serial[-4:]} minus fused (mm)", zoom))
    cv2.imwrite(str(path), np.hstack(tiles))


# ------------------------------------------------------------------ sources
def read_pose(folder: Path, serials) -> dict:
    frames = {}
    for serial in serials:
        depth = cv2.imread(str(folder / f"{serial}_depth.png"), cv2.IMREAD_UNCHANGED)
        if depth is not None:
            frames[serial] = (depth, cv2.imread(str(folder / f"{serial}_color.png")))
    return frames


def read_session(session: Path, frame: int, serials) -> dict:
    frames = {}
    for serial in serials:
        folder = session / f"d405_{serial}"
        depth = cv2.imread(str(folder / "depth" / f"{frame:09d}.png"), cv2.IMREAD_UNCHANGED)
        if depth is not None:
            frames[serial] = (depth, cv2.imread(str(folder / "color" / f"{frame:09d}.jpg")))
    return frames


def snapshot(folder: Path, worlds: dict, frames_to_average: int) -> None:
    """One still set from every calibrated camera: latest colour, median of the valid depths."""
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        sys.exit(f"{exc}; --live needs the capture environment (sensor-data-collection/Python files/.venv)")
    connected = {d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()}
    for serial in sorted(set(worlds) - connected):
        print(f"WARNING: calibrated camera {serial} is not connected")
    pipelines = {}
    for serial in sorted(set(worlds) & connected):
        intr = worlds[serial]["depth_intrinsics"]
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.depth, intr["width"], intr["height"], rs.format.z16, 15)
        config.enable_stream(rs.stream.color, intr["width"], intr["height"], rs.format.bgr8, 15)
        # A D405 sometimes delivers nothing after a start and works on the next one.
        for attempt in range(4):
            pipeline = rs.pipeline()
            try:
                pipeline.start(config)
                pipeline.wait_for_frames(4000)
                pipelines[serial] = pipeline
                break
            except RuntimeError as exc:
                print(f"{serial}: no frames after start ({str(exc).splitlines()[0][:60]}); retrying")
                try:
                    pipeline.stop()
                except RuntimeError:
                    pass
                time.sleep(1.5)
        else:
            print(f"WARNING: {serial} would not start; fusing without it")
    if not pipelines:
        sys.exit("none of the calibrated cameras is connected")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for serial, pipeline in pipelines.items():
            for _ in range(30):                     # let the auto exposure settle
                pipeline.wait_for_frames(5000)
        for serial, pipeline in pipelines.items():
            depths, colour = [], None
            for _ in range(frames_to_average):
                frames = pipeline.wait_for_frames(5000)
                depths.append(np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32))
                colour = np.asanyarray(frames.get_color_frame().get_data()).copy()
            stack = np.stack(depths)
            stack[stack == 0] = np.nan
            import warnings
            with warnings.catch_warnings():         # pixels with no depth at all stay 0
                warnings.simplefilter("ignore", RuntimeWarning)
                depth = np.nan_to_num(np.nanmedian(stack, axis=0)).round().astype(np.uint16)
            cv2.imwrite(str(folder / f"{serial}_depth.png"), depth)
            cv2.imwrite(str(folder / f"{serial}_color.png"), colour)
    finally:
        for pipeline in pipelines.values():
            pipeline.stop()
    print(f"snapshot of {len(pipelines)} cameras in {folder}")


# ------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--live", action="store_true")
    source.add_argument("--pose", type=Path)
    source.add_argument("--session", type=Path)
    parser.add_argument("--frame", type=int, default=0, help="capture_sequence_index, with --session")
    parser.add_argument("--calibration", type=Path, default=REPO_ROOT / "calibration",
                        help="folder holding d405_world_<serial>.json")
    parser.add_argument("--out", type=Path, default=None,
                        help="output folder; default: the pose folder, <session>/d405_fused/NNNNNNNNN, "
                             "or C:/tactile_calib/d405s_fuse_<time> with --live")
    parser.add_argument("--roi", type=float, nargs=4, default=[-100.0, 200.0, -235.0, 100.0],
                        metavar=("X0", "X1", "Y0", "Y1"), help="world rectangle of the height map, mm")
    parser.add_argument("--z-range", type=float, nargs=2, default=[-30.0, 150.0], metavar=("Z0", "Z1"),
                        help="keep points between these heights, mm")
    parser.add_argument("--cell", type=float, default=1.0, help="height map cell, mm")
    parser.add_argument("--min-points", type=int, default=3, help="points a camera needs in a cell")
    parser.add_argument("--edge-mm", type=float, default=2.0,
                        help="drop pixels whose depth jumps by more than this to a neighbour (at 200 mm range)")
    parser.add_argument("--average", type=int, default=10, help="depth frames per --live snapshot")
    parser.add_argument("--no-correction", action="store_true",
                        help="write the outputs without the depth correction")
    args = parser.parse_args()

    worlds = load_worlds(args.calibration)
    if args.live:
        folder = args.out or Path("C:/tactile_calib") / time.strftime("d405s_fuse_%Y%m%d_%H%M%S")
        snapshot(folder, worlds, args.average)
        frames, out = read_pose(folder, worlds), folder
    elif args.pose:
        frames, out = read_pose(args.pose, worlds), args.out or args.pose
    else:
        frames = read_session(args.session, args.frame, worlds)
        out = args.out or args.session / "d405_fused" / f"{args.frame:09d}"
    if len(frames) < 1:
        sys.exit("no depth image found for any calibrated camera")
    out.mkdir(parents=True, exist_ok=True)

    x0, x1, y0, y1 = args.roi
    results = {}
    for corrected in (False, True):
        clouds, heights = {}, {}
        for serial, (depth, colour) in frames.items():
            points, colours = camera_points(depth, colour, worlds[serial], corrected, args.edge_mm)
            keep = ((points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)
                    & (points[:, 2] >= args.z_range[0]) & (points[:, 2] < args.z_range[1]))
            clouds[serial] = (points[keep], colours[keep])
            heights[serial] = cell_heights(points[keep], args.roi, args.cell, args.min_points)
        results[corrected] = (clouds, heights, agreement(heights))

    for corrected, label in ((False, "raw depth"), (True, "with depth correction")):
        print(f"\ncamera-to-camera height difference, {label}:")
        for pair, a in results[corrected][2].items():
            if "median_mm" not in a:
                print(f"  {pair}: only {a['cells']} shared cells")
                continue
            print(f"  {pair}: median {a['median_mm']:+.2f} mm, spread {a['spread_mm']:.2f} mm, "
                  f"|diff| p90 {a['p90_abs_mm']:.2f} mm over {a['cells']} cells")

    clouds, heights, agree = results[not args.no_correction]
    stack = np.stack(list(heights.values()))
    seen = np.isfinite(stack).sum(axis=0)
    with np.errstate(invalid="ignore"):
        fused = np.where(seen > 0, np.nansum(stack, axis=0) / np.maximum(seen, 1), np.nan)
    points = np.concatenate([c[0] for c in clouds.values()])
    write_ply(out / "fused.ply", points, np.concatenate([c[1] for c in clouds.values()]))
    order = sorted(worlds)
    write_ply(out / "fused_by_camera.ply", points, np.concatenate(
        [np.tile(np.array(TINTS[order.index(s) % len(TINTS)], np.uint8), (len(c[0]), 1))
         for s, c in clouds.items()]))
    np.save(out / "heightmap.npy", fused.astype(np.float32))
    write_picture(out / "heightmap.png", fused, seen, heights, 1.5)
    (out / "fusion.json").write_text(json.dumps({
        "schema": "d405-fusion/1", "cameras": sorted(frames), "depth_correction": not args.no_correction,
        "roi_mm": args.roi, "cell_mm": args.cell, "z_range_mm": args.z_range,
        "heightmap": "heightmap.npy[row, col] = Z mm at x = X0 + (col + 0.5) * cell, "
                     "y = Y0 + (row + 0.5) * cell",
        "cells_seen_by": {str(n): int((seen == n).sum()) for n in range(1, len(frames) + 1)},
        "agreement_raw": results[False][2], "agreement_corrected": results[True][2]}, indent=2),
        encoding="utf-8")
    covered = int((seen > 0).sum())
    print(f"\n{len(points)} points from {len(frames)} cameras; height map {fused.shape[1]}x{fused.shape[0]} "
          f"cells, {covered} covered, {int((seen >= 2).sum())} by two or more cameras")
    print(f"wrote fused.ply, fused_by_camera.ply, heightmap.npy, heightmap.png, fusion.json in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
