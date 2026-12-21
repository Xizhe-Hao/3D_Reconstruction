"""Continuous inference for one stationary contact site, with no camera/force targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from body_fit import drive_field, grid, observe, simulate
from contact_field import complete, features, field
from motion import motion

from calibrate import branches
from evaluate_body import predict


def reconstruct(delta, t, xy, bb, material, tip):
    delta = np.asarray(delta, dtype="f")
    t = np.asarray(t, dtype=float)
    if (
        delta.shape != (len(t), 16)
        or t.ndim != 1
        or not len(t)
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(delta).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError(
            "Need N × 16 ADC deltas and strictly increasing finite timestamps"
        )
    if material not in ("A", "B") or tip not in (
        "A1",
        "A2",
        "B1",
        "B2",
        "B3",
        "B4",
        "D1",
        "D2",
        "D3",
    ):
        raise ValueError("Expected a known material and flat contact")
    if (
        np.shape(bb) != (4,)
        or np.shape(xy) != (2,)
        or not np.isfinite(np.r_[bb, xy]).all()
        or not (bb[0] < -49 and bb[1] > 49 and bb[2] < -49 and bb[3] > 49)
    ):
        raise ValueError("Invalid static bounds")
    n = material + "_" + tip
    g, d = features(n, xy, bb, "top")
    if not (d <= 0).any():
        raise ValueError("Contact misses the sensor")
    mode = json.loads(Path("run/selected.json").read_text())["model"]
    mat = json.loads(Path("run/materials.json").read_text())[material][0]
    H = json.loads(Path("run/size.json").read_text())[material][2]
    axes = grid(np.asarray(bb), H)
    tm = motion(np.arcsinh(delta[:, None] / 500), 6100)
    p = complete(tm @ field(g, "top"), d, tm, material)
    u, r, j = simulate(
        *axes, drive_field(*axes[:2], p), mat["nu"], mat["skin"], steps=24
    )
    a, b = observe(axes, u)
    state = {"outer": a.reshape(len(t), -1).astype("f2"), "edge": b.astype("f2")}
    if mode == "previous":
        outer, edge = [
            tm @ field(features(n, xy, bb, k)[0], k) for k in ("outer", "edge")
        ]
    else:
        outer, edge = predict(n, {"tm": tm}, {"xy": xy, "bb": bb}, state, mode)
    return {
        "patch": p,
        "outer": outer,
        "edge": edge,
        "reaction": (branches(r, t) @ mat["moduli"]).clip(0),
        "displacement": u,
        "minJ": j,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--material", required=True)
    parser.add_argument("--tip", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.input) as src:
        result = reconstruct(
            src["delta"], src["t"], src["xy"], src["bb"], args.material, args.tip
        )
    np.savez(args.output, **result)
