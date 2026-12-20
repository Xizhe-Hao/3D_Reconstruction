"""Convert the existing pilot02 viewer into whole-press clips. No new-position labels."""

import json
from pathlib import Path

import numpy as np

from model import GRID


def pilot(root, dest):
    m = json.loads((root / "meta.json").read_text())
    f, p = m["frame"], m["punch"]
    shape = (m["n_frames"], m["ny"], m["nx"])
    h = np.fromfile(root / "heights.bin", "<i2").reshape(shape)
    s = np.fromfile(root / "source.bin", "u1").reshape(shape)
    rest = np.array(m["rest"], "f").reshape(shape[1:])
    centre = np.array([p["x0"] + p["x1"], p["y0"] + p["y1"]]) / 2
    # Only for the fixed-position control. No film registration in pilot02.
    col, row = (
        np.rint((GRID.numpy() + centre - [m["x0"], m["y0"]]) / m["cell_mm"])
        .astype(int)
        .T
    )
    assert (
        col.min() >= 0
        and row.min() >= 0
        and col.max() < m["nx"]
        and row.max() < m["ny"]
    )
    src = s[:, row, col]
    observed = np.isin(src, [1, 2, 3]) & (h[:, row, col] != m["nodata"])
    depth = rest[row, col] - h[:, row, col] * m["height_scale"]
    load = np.array(f["load"], "f")
    press = np.array(f["press"])
    dest.mkdir(exist_ok=True, parents=True)
    for k in range(1, 13):
        frames = np.flatnonzero(press == k)
        sl = slice(frames[0] - 6, frames[-1] + 7)
        np.savez_compressed(
            dest / f"press{k:02}.npz",
            tactile=np.array(m["tactile"], "f")[sl],
            drop=np.where(observed, depth, np.nan)[sl].astype("f"),
            punch=np.where(src[sl] == 4, depth[sl], np.nan).astype("f"),
            force=load[sl],
            time=np.array(f["t"])[sl],
            xy=np.array([0.0, 0.0]),
            indenter="pilot",
            sponge="pilot",
            pilot=True,
        )


if __name__ == "__main__":
    import sys

    pilot(*map(Path, sys.argv[1:]))
