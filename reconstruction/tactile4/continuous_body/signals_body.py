"""Cache inference and static geometry. Only 16-channel ADC varies at inference."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from assess import infer, models
from body_fit import drive_field, grid
from campaign import signals
from contact_field import complete, features, field, meta, network
from motion import build, motion
from rebuild import ROOT


def size(n):
    with np.load("obs/" + n + ".npz") as o:
        a, b, c, d = o["bb"]
        return [float(b - a), float(d - c), float(o["H"])]


def dimensions():
    rows = meta()
    return {
        m: np.median(
            [size(n) for n, r in rows.items() if n[0] == m and r["part"] == "train"],
            axis=0,
        ).tolist()
        for m in "AB"
    }


def axes(n):
    bb = np.load("obs/" + n + ".npz")["bb"]
    h = json.loads(Path("run/size.json").read_text())[n[0]][2]
    return grid(bb, h)


def compute(n):
    torch.set_num_threads(1)
    path = Path("cache/" + n + ".npz")
    if path.exists():
        return n, "cached"
    with np.load("obs/" + n + ".npz") as o, np.load("learning/" + n + ".npz") as l:
        ids, t, *_ = signals(ROOT / "signals" / (n + ".zip"))
        ix = np.searchsorted(ids, l["ids"])
        assert np.array_equal(ids[ix], l["ids"])
        x = l["x"]
        tm = motion(x, 6100)
        g, d = features(n, o["xy"], o["bb"], "top")
        p = complete(tm @ field(g, "top"), d, tm, n[0])
        shared = infer(models("shared8"), x)[0]
        drive = drive_field(*axes(n)[:2], p)
        assert np.isfinite(drive).all()
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                ids=l["ids"],
                t=t[ix],
                tm=tm,
                p=p,
                baseline=shared.astype("f2"),
                drive=drive,
            )
        path.with_suffix(".part").replace(path)
    return n, round(float(np.max(p)), 2)


def counts():
    def count(m):
        return sum(p.numel() for p in m.parameters())

    n = "A_A1_gap-r3r4-left"
    o = np.load("obs/" + n + ".npz")
    sizes = {
        k: count(network(features(n, o["xy"], o["bb"], k)[0].shape[1]))
        for k in ["top", "outer", "edge"]
    }
    sizes.update(tcn=count(build()), shared=count(models("shared8")[0]))
    return sizes


if __name__ == "__main__":
    Path("cache").mkdir(exist_ok=True)
    Path("run/size.json").write_text(json.dumps(dimensions()))
    Path("run/counts.json").write_text(json.dumps(counts()))
    print(dimensions(), counts(), flush=True)
    with ProcessPoolExecutor(6) as pool:
        for row in pool.map(
            compute, [n for n, r in meta().items() if r["part"] != "excluded"]
        ):
            print(row, flush=True)
