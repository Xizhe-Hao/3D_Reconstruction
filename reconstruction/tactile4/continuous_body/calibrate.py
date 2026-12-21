"""Fit constrained effective materials against continuous outside heights, inward displacement and loads."""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from body_fit import observe, simulate
from scipy.optimize import nnls

from signals_body import axes, meta

TRIALS = [
    (nu, s) for nu in [-0.12, 0.0, 0.12, 0.24, 0.32] for s in [0.0, 10.0, 24.0, 45.0]
]


def branches(r, t):
    # Standard-linear-solid response to an elastic reaction trace, unit modulus.
    cols = [r]
    for tau in [0.6, 6.0]:
        h = np.empty_like(r)
        h[0] = r[0]
        for i, a in enumerate(np.exp(-np.diff(t) / tau), 1):
            h[i] = a * h[i - 1] + (r[i] - r[i - 1])
        cols.append(h)
    return np.column_stack(cols)


def mae(p, y):
    return float(np.nanmean(abs(p - y)))


def interpolate(v, u):
    lo = np.floor(u).astype(int).clip(0, len(v) - 2)
    frac = (u - lo).reshape((-1,) + (1,) * (v.ndim - 1))
    return v[lo] * (1 - frac) + v[lo + 1] * frac


def library(n):
    assert meta()[n]["part"] == "train"
    path = Path("calib/" + n + ".npz")
    if path.exists():
        return n, "cached"
    grid = axes(n)
    with np.load("cache/" + n + ".npz") as cache:
        drive = cache["drive"]
    amp = np.linalg.norm(drive, axis=(1, 2))
    u = (amp / amp.max()).clip(0, 1) * 8
    # Use the closest actually predicted field to each knot in drive norm.
    selected = np.argmin(abs(u[:, None] - np.arange(1, 9)), axis=0)
    basis = np.concatenate([np.zeros_like(drive[:1]), drive[selected]])
    out = {"u": u, "ix": selected}
    for i, (nu, s) in enumerate(TRIALS):
        try:
            disp, reaction, j = simulate(
                *grid, basis, nu, s, steps=74, independent=True
            )
        except ValueError:
            continue
        a, b = observe(grid, disp)
        out[f"a{i}"] = a.reshape(len(a), -1).astype("f")
        out[f"b{i}"] = b.astype("f")
        out[f"r{i}"] = reaction
        out[f"j{i}"] = j
    with path.with_suffix(".part").open("wb") as fp:
        np.savez(fp, **out)
    path.with_suffix(".part").replace(path)
    return n, (len(out) - 2) // 4


def score_one(n):
    assert meta()[n]["part"] == "train"
    with (
        np.load("learning/" + n + ".npz") as l,
        np.load("cache/" + n + ".npz") as c,
        np.load("dense/" + n + ".npz") as d,
        np.load("calib/" + n + ".npz") as sol,
    ):
        assert np.array_equal(d["ids"], l["ids"])
        f = l["load"]
        t = c["t"]
        a = d["outer"].astype("f")
        b = d["edge"].astype("f")
        use = f > 1
        u = sol["u"]
        res = {}
        valid = np.isfinite(a).any(0)
        a = a[:, valid]
        for i in range(len(TRIALS)):
            if f"r{i}" not in sol:
                continue
            pred = interpolate(sol[f"a{i}"][:, valid], u)
            wall = interpolate(sol[f"b{i}"], u)
            reaction = interpolate(sol[f"r{i}"], u)
            X = branches(reaction, t)
            res[i] = (
                mae(pred, a),
                mae(wall, b),
                mae(pred[use], a[use]),
                mae(wall[use], b[use]),
                X[use],
                f[use],
                float(sol[f"j{i}"]),
            )
    return res


def fit(rows):
    choices = []
    for i in sorted(set.intersection(*(set(r) for r in rows))):
        ns = [r[i] for r in rows]
        nu, skin = TRIALS[i]
        a, b, al, bl = np.mean([s[:4] for s in ns], axis=0)
        X = np.vstack([s[4] / np.sqrt(len(s[5])) for s in ns])
        y = np.concatenate([s[5] / np.sqrt(len(s[5])) for s in ns])
        coef = nnls(X, y)[0]
        f = float(np.mean([np.mean(abs((s[4] @ coef).clip(0) - s[5])) for s in ns]))
        choices.append(
            {
                "nu": nu,
                "skin": skin,
                "moduli": coef.tolist(),
                "E": float(coef[0]),
                "all_outer": a,
                "all_edge": b,
                "loaded_outer": al,
                "loaded_edge": bl,
                "force": f,
                "score": float(0.25 * (a + b) + 0.75 * (al + bl) + 0.12 * f),
                "minJ": min(s[-1] for s in ns),
            }
        )
    if not choices:
        raise RuntimeError("no common stable grid point")
    return sorted(choices, key=lambda q: q["score"])


if __name__ == "__main__":
    import sys

    train = [n for n, m in meta().items() if m["part"] == "train"]
    with ProcessPoolExecutor(int(os.getenv("CAL_WORKERS", "10"))) as pool:
        if "--library" in sys.argv:
            for job in as_completed(pool.submit(library, n) for n in train):
                print(job.result(), flush=True)
        else:
            rows = dict(zip(train, pool.map(score_one, train)))
            result = {
                m: fit([row for n, row in rows.items() if n[0] == m]) for m in "AB"
            }
            Path("run/materials.json").write_text(
                json.dumps(result, allow_nan=False, indent=2)
            )
            print([v[0] for v in result.values()])
