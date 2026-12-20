"""Four calibrated D405s -> sensor-aligned observed drop. All lengths in mm."""

import argparse
import csv
import json
import warnings
from pathlib import Path

import cv2
import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def keyed(path, key):
    data = rows(path)
    index = {int(r[key]): r for r in data}
    if len(index) != len(data):
        raise ValueError(f"Duplicate frame in {path}")
    return index


def registration(anchors):
    """Least-squares rigid planar alignment from 3+ named pad centres in world XY."""
    sensor, world = [], []
    for name, pt in anchors.items():
        r, c = int(name[1]), int(name[3])
        if name != f"r{r}c{c}" or not (1 <= r <= 4 and 1 <= c <= 4):
            raise ValueError(name)
        sensor.append([(c - 2.5) * 21.5, (r - 2.5) * 21.5])
        world.append(pt)
    s, w = np.array(sensor), np.array(world)
    if len(s) < 3 or np.linalg.matrix_rank(s - s.mean(0)) < 2:
        raise ValueError("Need three non-collinear film anchors")
    u, _, v = np.linalg.svd((w - w.mean(0)).T @ (s - s.mean(0)))
    rot = u @ v  # allow mirrored world axes, sensor y increases down the rows
    offset = s.mean(0) - w.mean(0) @ rot
    residual = np.linalg.norm(w @ rot + offset - s, axis=1)
    if not np.isfinite(residual).all() or residual.max() > 3:
        raise ValueError(f"Check film registration, errors mm {residual}")
    return rot, offset, residual


def project(raw, camera, world, alignment, z_bounds, stride=1):
    k = camera["depth_intrinsics"]
    if raw is None or raw.dtype != np.uint16 or raw.shape != (k["height"], k["width"]):
        raise ValueError("Expected uint16 depth at recorded resolution")
    z = raw.astype("f") * (1000 * camera["depth_scale_m"])
    # Reject mixed foreground/background pixels at depth boundaries.
    kernel = np.ones((3, 3), np.uint8)
    valid = (z > 0) & ((cv2.dilate(z, kernel) - cv2.erode(z, kernel)) < 0.025 * z)
    v, u = np.nonzero(valid[::stride, ::stride])
    v, u = v * stride, u * stride
    corr = world["depth_correction"]
    d = (z[v, u] - corr["offset_mm"]) / (1 + corr["scale_error"])
    cam = np.column_stack(
        [(u - k["ppx"]) * d / k["fx"], (v - k["ppy"]) * d / k["fy"], d]
    )
    xyz = (cam - np.asarray(world["t_world_to_depth"]).reshape(3)) @ np.asarray(
        world["R_world_to_depth"]
    )
    rot, offset, _ = alignment
    xy = xyz[:, :2] @ rot + offset
    keep = (
        (np.abs(xy) < 45).all(1) & (xyz[:, 2] > z_bounds[0]) & (xyz[:, 2] < z_bounds[1])
    )
    col, row = ((xy[keep] + 45) / 2).astype(int).T
    cell = row * 45 + col
    h = xyz[keep, 2]
    out = np.full(45 * 45, np.nan, "f")
    if len(cell):
        order = np.lexsort((h, cell))
        ids, start, n = np.unique(cell[order], return_index=True, return_counts=True)
        ok = n >= 3
        out[ids[ok]] = h[order[(start + n // 2)[ok]]]
    return out


def median(a, axis=0):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        return np.nanmedian(a, axis=axis)


def fuse(drop):
    consensus = median(drop)
    ok = (np.abs(drop - consensus) <= 1.5) & (drop >= -2)
    count = ok.sum(0)
    valid = (count >= 2) | ((np.isfinite(drop).sum(0) == 1) & (count == 1))
    sources = np.sum(ok * np.array([1, 2, 4, 8])[:, None], axis=0).astype("u1")
    return np.where(valid, median(np.where(ok, drop, np.nan)), np.nan), np.where(
        valid, sources, 0
    )


def prepare(root, name, config, dest):
    session = root / "sessions" / name
    alignment = registration(config["pad_world_xy"])
    sensor = keyed(session / "sensor_raw.csv", "frame_index")
    force = keyed(session / "force_alignment/force_labels.csv", "frame_index")
    ids = sorted(sensor)
    t = np.array([int(sensor[i]["host_received_ns"]) for i in ids])
    t = (t - t[0]) / 1e9
    if np.any(np.diff(t) <= 0):
        raise ValueError("Non-monotone tactile timestamps")
    adc = np.array(
        [
            [
                float(sensor[i][f"r{r}c{c}_adc12"])
                for r in range(1, 5)
                for c in range(1, 5)
            ]
            for i in ids
        ],
        "f",
    )
    labels = np.array(
        [float(force.get(i, {}).get("load_N") or "nan") for i in ids], "f"
    )
    rest = t < config.get("rest_s", 3.0)
    if rest.sum() < 3 or np.any(labels[rest] > 1):
        raise ValueError("Invalid hands-off baseline")
    tactile = np.median(adc[rest], 0) - adc
    cameras = sorted(session.glob("d405_*"))
    if len(cameras) != 4:
        raise ValueError(f"{name}: expected four camera folders, found {len(cameras)}")
    views = np.full((4, len(ids), 2025), np.nan, "f")
    for j, folder in enumerate(cameras):
        serial = folder.name[5:]
        camera = json.loads((folder / "d455.json").read_text())
        world = json.loads(
            (root / "calibration" / f"d405_world_{serial}.json").read_text()
        )
        if any(str(a["serial"]) != serial for a in [camera, world]):
            raise ValueError(f"Serial mismatch {serial}")
        times = keyed(folder / "frames.csv", "capture_sequence_index")
        for n, i in enumerate(ids):
            if i not in times or not abs(float(times[i]["dt_ms"])) <= 40:
                continue
            path = folder / "depth" / f"{i:09d}.png"
            if path.exists():
                views[j, n] = project(
                    cv2.imread(str(path), -1),
                    camera,
                    world,
                    alignment,
                    config["z_bounds"],
                )
    ref = median(views[:, rest], 1)
    drop, source = map(
        np.stack, zip(*(fuse(ref - h) for h in views.transpose(1, 0, 2)))
    )
    if not np.isfinite(drop).any():
        raise ValueError("No reconstructed cells")
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest / f"{name}.npz",
        time=t,
        frame=ids,
        tactile=tactile,
        drop=drop,
        force=labels,
        xy=config["xy"],
        indenter=config["indenter"],
        sponge=config["sponge"],
        pilot=False,
        camera_ids=[c.name for c in cameras],
        source=source,
        rest_mm=ref,
        alignment_error=alignment[2],
    )
    print(
        name,
        "frames",
        len(t),
        "coverage",
        np.mean(source > 0),
        "anchor errors mm",
        alignment[2],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["root", "config", "dest"]:
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    for name, config in json.loads(args.config.read_text()).items():
        prepare(args.root, name, config, args.dest)
