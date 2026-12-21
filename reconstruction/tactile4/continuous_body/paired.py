"""Matched known, position-estimated and completely blind contact drives."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from body_fit import drive_field, observe, simulate
from contact_field import complete, features, field, meta

from calibrate import branches
from localize import TOOLS, locate
from signals_body import axes
from solve_body import parameters


def decode(material, bb, xy, tip, tm):
    # Reuse the field coefficients at repeated locations on a 1mm grid.
    keys, inv = np.unique(
        np.column_stack([np.rint(xy), tip]).astype(int), return_inverse=True, axis=0
    )
    p = np.empty((len(tm), 2025), "f")
    for i, (x, y, k) in enumerate(keys):
        m = inv.ravel() == i
        g, d = features(material + "_" + TOOLS[k], (x, y), bb, "top")
        t = tm[m]
        p[m] = complete(t @ field(g, "top"), d, t, material)
    return p


def estimate(x, tm, material, bb, config, tool=None):
    # In blind mode there is no session ID, target XY, target type, load or depth argument.
    xy, logits = locate(x, tm[:, 0], config["context"], config["step"])
    tip = logits.argmax(1) if tool is None else np.full(len(x), TOOLS.index(tool))
    return decode(material, bb, xy, tip, tm), xy, tip


def solve(arg):
    n, kind = arg
    torch.set_num_threads(1)
    path = Path(kind, n + ".npz")
    if path.exists():
        return n, "cached"
    start = time.time()
    grid = axes(n)
    mat = parameters(n, "fit")
    with (
        np.load("cache/" + n + ".npz") as c,
        np.load("learning/" + n + ".npz") as a,
        np.load("obs/" + n + ".npz") as o,
    ):
        tm = c["tm"]
        if kind == "known":
            p = c["p"]
            xy = np.tile(o["xy"], (len(p), 1))
            tip = np.full(len(p), TOOLS.index(n.split("_")[1]))
        else:
            config = json.loads(Path("run/locator.json").read_text())["chosen"]
            tool = n.split("_")[1] if kind == "posed" else None
            p, xy, tip = estimate(a["x"], tm, n[0], o["bb"], config, tool)
        d = drive_field(*grid[:2], p)
        u, r, j = simulate(*grid, d, mat["nu"], mat["skin"], steps=24)
        outer, edge = observe(grid, u)
        if kind == "known":
            with np.load("fit/" + n + ".npz") as old:
                np.testing.assert_allclose(r, old["raw"], atol=0.0001)
        force = (branches(r, c["t"]) @ mat["moduli"]).clip(0)
        data = {
            "p": p,
            "xy": xy,
            "tip": tip,
            "force": force,
            "ids": c["ids"],
            "outer": outer.reshape(len(d), -1).astype("f2"),
            "edge": edge.astype("f2"),
            "minJ": j,
            "disp": u.astype("f2"),
        }
        with path.with_suffix(".part").open("wb") as out:
            np.savez(out, **data)
        path.with_suffix(".part").replace(path)
    return n, kind, round(float(j), 3), round(time.time() - start, 1)


if __name__ == "__main__":
    kinds = sys.argv[1:]
    assert set(kinds) <= {"known", "blind", "posed"}
    names = [n for n, m in meta().items() if m["part"] != "excluded"]
    with ProcessPoolExecutor(int(os.getenv("SOLVERS", "16"))) as pool:
        jobs = {pool.submit(solve, (n, k)): (n, k) for n in names for k in kinds}
        bad = []
        for job in as_completed(jobs):
            if job.exception():
                print("ERROR", jobs[job], str(job.exception())[:350], flush=True)
                bad.append(job)
            else:
                print(time.ctime(), job.result(), flush=True)
        if bad:
            bad[0].result()
