"""Compare the visible exterior ring at peak load with the free top of the block."""

import json
import zipfile
from pathlib import Path

import numpy as np
from reconstruct import median
from scipy.interpolate import LinearNDInterpolator
from scipy.stats import binned_statistic_2d

from volume import MAP, ROOT, cloud, rest


def check(c, m):
    name = c["name"]
    i = int(np.argmax(c["force"]))
    k = c["ids"][i]
    path = next(
        f for p in ["depth", "sessions"] if (f := ROOT / p / (name + ".zip")).exists()
    )
    h, initial = rest(name)
    x, y, _z = [np.array(m[d]) for d in ["x", "y", "z"]]
    edges = np.arange(-122, 123, 4.0)

    def bins(cl):
        cl = cl[(cl[:, 2] < h + 5) & (cl[:, 2] > h - 30)]
        return binned_statistic_2d(
            *cl.T, statistic="median", bins=[edges, edges]
        ).statistic

    with zipfile.ZipFile(path) as arc, np.load(MAP / (name + ".npz")) as meta:
        delta = np.stack(
            [
                bins(r) - bins(cloud(name, s, arc, k))
                for r, s in zip(initial, meta["cameras"])
            ]
        )
    mid = median(delta)
    agree = (abs(delta - mid) < 1.5) & (delta >= -2)
    values = median(np.where(agree, delta, np.nan))
    X, Y = np.meshgrid(edges[:-1] + 2, edges[:-1] + 2, indexing="ij")
    keep = (
        (X > x[0] + 7)
        & (X < x[-1] - 7)
        & (Y > y[0] + 7)
        & (Y < y[-1] - 7)
        & (np.maximum(abs(X), abs(Y)) >= 48)
        & (agree.sum(0) >= 2)
    )
    res = {
        "frame": k,
        "count": int(keep.sum()),
        "flat": float(np.mean(abs(values[keep]))),
    }
    for typ in ["net", "phys"]:
        y0, x0 = np.meshgrid(y, x, indexing="ij")
        top = (
            np.fromfile(Path("site") / m[typ]["file"], dtype="<i2")
            .reshape(len(c["ids"]), -1, 3)[i, -x0.size :, :]
            .reshape(*x0.shape, 3)
            / 100
        )
        interp = LinearNDInterpolator(
            np.c_[(x0 + top[:, :, 0]).flatten(), (y0 + top[:, :, 1]).flatten()],
            -top[:, :, 2].flatten(),
        )
        pred = interp(X[keep], Y[keep])
        res[typ] = float(np.mean(abs(pred - values[keep])))
    return res


if __name__ == "__main__":
    root = Path("site")
    data = json.loads((root / "data.json").read_text())
    vol = json.loads((root / "volume.json").read_text())
    report = {c["name"]: check(c, vol[c["name"]]) for c in data["clips"]}
    print(report)
    Path("run/perimeter.json").write_text(json.dumps(report, allow_nan=False, indent=2))
