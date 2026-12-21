"""Standalone paired reconstruction. Omit --tip for blind contact inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from body_fit import drive_field, grid, observe, simulate
from contact_field import complete, features, field
from motion import motion

from calibrate import branches
from localize import TOOLS
from paired import estimate


def reconstruct(delta, t, bb, material, tool=None, xy=None):
    delta = np.asarray(delta, dtype="f")
    t = np.asarray(t, float)
    bb = np.asarray(bb, float)
    if material not in ("A", "B") or (tool is not None and tool not in TOOLS):
        raise ValueError("Invalid material or tool")
    if xy is not None and (
        not tool or np.shape(xy) != (2,) or not np.isfinite(xy).all()
    ):
        raise ValueError("A supplied location requires a known tool and finite XY")
    if (
        t.ndim != 1
        or not len(t)
        or delta.shape != (len(t), 16)
        or not np.isfinite(delta).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("Need finite ADC deltas and increasing timestamps")
    if (
        bb.shape != (4,)
        or not np.isfinite(bb).all()
        or not (bb[0] < -49 and bb[1] > 49 and bb[2] < -49 and bb[3] > 49)
    ):
        raise ValueError("Invalid static bounds")
    x = np.arcsinh(delta[:, None] / 500)
    tm = motion(x, 6100)
    if xy is None:
        config = json.loads(Path("run/locator.json").read_text())["chosen"]
        p, location, idx = estimate(x, tm, material, bb, config, tool)
    else:
        geo, d = features(material + "_" + tool, xy, bb, "top")
        if not (d <= 0).any():
            raise ValueError("Contact misses the sensor")
        p = complete(tm @ field(geo, "top"), d, tm, material)
        location = np.tile(xy, (len(t), 1))
        idx = np.full(len(t), TOOLS.index(tool))
    mat = json.loads(Path("run/materials.json").read_text())[material][0]
    g = grid(bb, json.loads(Path("run/size.json").read_text())[material][2])
    u, r, j = simulate(*g, drive_field(*g[:2], p), mat["nu"], mat["skin"], steps=24)
    top, edge = observe(g, u)
    return {
        "xy": location,
        "tool": np.asarray(TOOLS)[idx],
        "patch": p,
        "mpm_top": top,
        "edge": edge,
        "displacement": u,
        "minJ": j,
        "reaction": (branches(r, t) @ mat["moduli"]).clip(0),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--material", required=True, choices=["A", "B"])
    parser.add_argument("--tip", choices=TOOLS)
    parser.add_argument("--xy", nargs=2, type=float)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.input) as src:
        result = reconstruct(
            src["delta"], src["t"], src["bb"], args.material, args.tip, args.xy
        )
    np.savez(args.output, **result)
