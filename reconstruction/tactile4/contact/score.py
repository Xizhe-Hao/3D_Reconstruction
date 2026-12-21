"""Score the unchanged visible mask, recovered rim, outer surface and signed silhouette."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from assess import infer, measures, models
from fit_material import drive_field, load_obs, observe, simulate

from contact_field import complete, field, meta, record
from motion import motion
from reference import adapt, prior
from tactile import tactile


def mean(a):
    return float(np.nanmean(a))


def err(a, b):
    return mean(abs(a - b))


def scores(p, y, load, d, ix, z):
    assert np.isfinite(p).all()
    r = measures(abs(p - y), y, load)
    active = load > 1
    r["near"] = err(p[active][:, d <= 12], y[active][:, d <= 12])
    for k, mask in [("rim", (d > 2) & (d <= 5)), ("lip", (d > 0) & (d <= 2))]:
        r[k] = err(p[ix][:, mask], z[:, mask])
        r[k + "_cov"] = mean(np.isfinite(z[:, mask]))
    return r


def avg(rows):
    return {
        k: float(np.mean([r[k] for r in rows]))
        for k in rows[0]
        if k not in ["n", "loaded_n"]
    }


def grouped(rows, info):
    xy = sorted({tuple(info[n]["xy"]) for n in rows})
    return {
        k: avg(
            [
                avg([s[k] for n, s in rows.items() if tuple(info[n]["xy"]) == q])
                for q in xy
            ]
        )
        for k in next(iter(rows.values()))
    }


def evaluate(n):
    torch.set_num_threads(1)
    o = load_obs(n)
    params = json.loads((Path(os.environ["REF"]) / "run/full_fit.json").read_text())[
        n[0]
    ]["chosen"]
    l = np.load("learning/" + n + ".npz")
    z = np.load(f"run/{n}.halo.npz")["y"]
    g, t, y, d, ix = record(n, "top")
    raw = l["x"]
    adc, tm = tactile(raw)
    shared = infer(models("shared8"), raw)[0]

    # Clamp the fitted near-contact extension only on the unresolved inner rim.
    def rigid(p, m):
        return complete(p, d * 2.5, m, n[0])

    w = field(g, "band")
    a = motion(raw, 1000)
    b = motion(raw, 2600)
    c = (a + b + tm) / 3.0
    base = field(g, "top")
    ext = motion(raw, 6100)
    vote = (ext + b + tm) * (1 / 3)
    pair = 0.5 * (ext + b)

    def plain(m):
        return complete(m @ base, d, m, n[0])

    # Estimate a broad response shape from past active frames only.
    past = np.cumsum(shared**2, axis=0)
    past = past / (np.cumsum(shared.max(1) ** 2)[:, None] + 1.0)
    profile = 0.55 * shared / (shared.max(1)[:, None] + 0.45) + 0.45 * np.sqrt(past)
    scaled = profile * (0.85 * c[:, 0, None] + 0.1 * shared.max(1)[:, None])
    preds = {
        "long": plain(ext),
        "pair": plain(pair),
        "vote": plain(vote),
        "blind": scaled,
        "old": shared,
        "adc": adc,
        "guided": rigid(tm @ w, tm),
        "rig0": complete(t @ field(g, "top"), d, t, n[0]),
        "rig": rigid(t @ w, t),
        "pose": plain(tm),
        "early": plain(a),
        "late": plain(b),
        "mix": plain(c),
    }
    result = {}
    out = {}
    correction, start = prior(n, l, preds["rig0"], d)
    keep = ix >= start
    adapted = {}
    for key, motion_data in [
        ("rig0", t),
        ("long", ext),
        ("pair", pair),
        ("vote", vote),
    ]:
        for use in (False, True):
            v = adapt(preds[key], motion_data, correction) if use else preds[key]
            if use:
                free = (d > 0) & (d <= 5)
                v[:, free] = np.minimum(v[:, free], v[:, d <= 0][:, :1] + 0.15)
            label = key + ("_ref" if use else "_raw")
            adapted[label] = scores(
                v[start:], y[start:], l["load"][start:], d, ix[keep] - start, z[keep]
            )
            if use:
                out[label] = v[ix]
    out["valid_ref"] = keep
    targets = {k: record(n, k) for k in ["outer", "edge"]}
    for k, p in preds.items():
        r = scores(p, y, l["load"], d, ix, z)
        surface = p[ix]
        if k in ["old", "adc", "rig0", "long", "blind"]:
            grid = o["g"]
            drive = drive_field(*grid[:2], surface)
            u, force, _j = simulate(
                *grid, drive, params["nu"], params["skin"], steps=74
            )
            outer, edge = observe(grid, u)
            r.update(
                mpm_outer=err(outer, o["outer"]),
                mpm_edge=err(edge, o["edge"]),
                reaction=err(params["E"] * force, o["force"]),
            )
            if k in ["rig0", "long", "blind", "old"]:
                out[k + "_mpm"] = u
        if k in ["old", "adc", "blind"]:
            r.update(outer=r["mpm_outer"], edge=r["mpm_edge"])
        else:
            for key, (features, _, target, _, _) in targets.items():
                aux = {
                    "long": ext,
                    "vote": vote,
                    "pair": pair,
                    "guided": tm,
                    "pose": tm,
                    "early": a,
                    "late": b,
                    "mix": c,
                }.get(k, t)[ix] @ field(features, key)
                r[key] = err(aux, target)
                out[k + "_" + key] = aux
        result[k] = r
        out[k] = surface
    np.savez("run/" + n + ".pred.npz", **out)
    print(
        n,
        {
            k: np.round(
                [r[j] for j in ["loaded", "dent", "near", "rim", "outer", "edge"]], 2
            ).tolist()
            for k, r in result.items()
        },
        flush=True,
    )
    return result, adapted


if __name__ == "__main__":
    import sys

    info = meta()
    for part in sys.argv[1:] or ["val"]:
        names = [n for n, r in info.items() if r["part"] == part]
        with ProcessPoolExecutor(5) as pool:
            full, extra = zip(*pool.map(evaluate, names))
        rows = dict(zip(names, full))
        other = dict(zip(names, extra))
        result = grouped(rows, info)
        print(
            part, {k: {q: round(v, 3) for q, v in s.items()} for k, s in result.items()}
        )
        Path(f"run/{part}.json").write_text(
            json.dumps(
                {
                    "sessions": rows,
                    "mean": result,
                    "reference": grouped(other, info),
                    "adapted": other,
                },
                allow_nan=False,
                indent=2,
            )
        )
