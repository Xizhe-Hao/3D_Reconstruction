"""Compact per-session samples for the local viewer, not for Git."""

import json
import shutil
from pathlib import Path

import numpy as np
from body_fit import grid, observe

from contact_field import X, Y, geometry


def publish(n, part):
    src = np.load("run/" + n + ".pred.npz")
    o = np.load("obs/" + n + ".npz")
    depth = np.load("run/" + n + ".halo.npz")["y"]
    xy = o["xy"]
    d = geometry(n.split("_")[1], X - xy[0], Y - xy[1])[0]
    depth[:, d <= 0] = np.nan
    axes = grid(o["bb"], o["H"])
    fields = {
        "camera": depth,
        "visible": o["patch"],
        "edge": o["edge"],
        "outer": o["outer"],
    }
    for k in ["old", "blind", "long", "rig0", "rig0_ref", "long_ref"]:
        fields[k] = src[k]
        if k.endswith("_ref"):
            continue
        if k in ["old", "blind"]:
            u = src[k + "_mpm"]
            fields[k + "_outer"], fields[k + "_edge"] = observe(axes, u)
        else:
            u = src[k + "_mpm"]
            for suffix in ["_outer", "_edge"]:
                fields[k + suffix] = src[k + suffix]
        fields[k + "_mpm"] = u
    info = {}
    with open("site/" + n + ".i16", "wb") as f:
        for key, data in fields.items():
            assert len(data) == len(depth)
            info[key] = [f.tell() // 2, data[0].size]
            np.nan_to_num(np.rint(data * 100).clip(-32767, 32767), nan=-32768).astype(
                "<i2"
            ).tofile(f)
    return {
        "xy": xy.tolist(),
        "axes": [v.tolist() for v in axes],
        "H": float(o["H"]),
        "index": info,
        "part": part,
        "ids": o["ids"].tolist(),
        "force": o["force"].tolist(),
        "valid": src["valid_ref"].tolist(),
        "t": o["t"].tolist(),
        "pads": np.rint(np.sinh(o["x"][:, 0]) * 500).astype(int).tolist(),
    }


if __name__ == "__main__":
    info = {}
    for part in ["val", "test"]:
        report = json.loads(Path("run/" + part + ".json").read_text())
        shutil.copy("run/" + part + ".json", "site")
        for n in report["sessions"]:
            info[n] = publish(n, part)
    Path("site/index.json").write_text(json.dumps(info, allow_nan=False))
