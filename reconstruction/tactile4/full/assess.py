"""Locked split evaluator, with complete-field errors and active-only summaries."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from body_fit import mae
from fit_material import drive_field, fill, load_obs, observe, simulate
from learn import Surface, predict
from train_all import FAMILIES, RUN, SEEDS, load, read


def models(key):
    if key == "flat":
        return []
    if key == "pilot04":
        m = Surface(8)
        m.load_state_dict(
            torch.load(RUN / "whole.pt", map_location="cpu", weights_only=True)["state"]
        )
        return [m.eval()]
    return [load(RUN / f"{key}-{s}.pt") for s in SEEDS]


def infer(nets, x):
    preds = [predict(net, torch.as_tensor(x)) for net in nets]
    return tuple(torch.stack(a).mean(0).numpy() for a in zip(*preds))


def measures(err, y, force):
    use = force > 1
    dent = y > 1
    di = err[dent]
    active = err[use]

    def quant(x):
        return float(np.percentile(x, 90))

    return {
        "n": len(err),
        "loaded_n": int(use.sum()),
        "visible": float(np.nanmean(err)),
        "loaded": float(np.nanmean(active)),
        "dent": float(di.mean()),
        "p90": quant(di),
        "below": float((di <= 1).mean()),
        "coverage": float(np.isfinite(err).mean()),
        "active_dent": float(np.mean(err[dent & use[:, None]])),
    }


def evaluate(key):
    torch.set_num_threads(1)
    meta = json.loads(Path("quality.json").read_text())
    test = {n: r for n, r in meta.items() if r["part"] == "test"}
    samples = {}
    nets = models(key)
    all_e = []
    all_y = []
    all_f = []
    seeds = [[] for _ in nets]
    traces = {}
    for n in test:
        a = read(n)
        x = a["x"]
        y = a["y"].astype("f")
        f = a["load"]
        preds = []
        for i, m in enumerate(nets):
            pred = predict(m, torch.tensor(x))[0].numpy()
            preds.append(pred)
            seeds[i].append(measures(abs(pred - y), y, f))
        p = np.mean(preds, axis=0) if preds else np.zeros_like(y)
        err = abs(p - y)
        samples[n] = measures(err, y, f)
        all_e.append(err)
        all_y.append(y)
        all_f.append(f)
        # Per-frame comparisons and synchronized fields every 12th eligible time.
        if nets:
            ids = np.unique(np.r_[np.arange(0, len(f), 12), np.nanargmax(f)])
            chunk = p[ids]
            np.rint(chunk * 10).clip(0, 254).astype("u1").tofile(
                Path("site") / (n + "-" + key + ".raw")
            )
            if key == "pilot04":
                np.nan_to_num(np.rint(y[ids] * 10), nan=-32768).astype("<i2").tofile(
                    Path("site") / (n + ".depth")
                )
                traces[n] = {
                    "ids": a["ids"][ids].tolist(),
                    "force": np.where(
                        np.isfinite(f[ids]), np.round(f[ids].astype(float), 2), -999
                    ).tolist(),
                    "peak": int(np.argmax(np.nan_to_num(f[ids]))),
                }
    if traces:
        Path("site/traces.json").write_text(json.dumps(traces))

    def aggregate(seq):
        xy = np.array([r["xy"] for r in test.values()])
        return {
            k: float(
                np.mean(
                    [
                        np.mean([s[k] for s, a in zip(seq, xy) if np.array_equal(a, t)])
                        for t in np.unique(xy, axis=0)
                    ]
                )
            )
            for k in ("visible", "loaded", "dent", "p90", "below", "active_dent")
        }

    report = {
        "pooled": measures(
            np.concatenate(all_e), np.concatenate(all_y), np.concatenate(all_f)
        ),
        "by_position": aggregate(list(samples.values())),
        "sessions": samples,
        "seeds": [aggregate(a) for a in seeds],
    }
    Path("run/" + key + ".test.json").write_text(json.dumps(report, allow_nan=False))
    print(key, report["pooled"], flush=True)
    return report


def body_eval(name):
    torch.set_num_threads(1)
    d = load_obs(name)
    assert d["part"] == "test"
    prev = json.loads(Path("../foam-pilot/body/run/full_fit.json").read_text())[
        name[0]
    ]["chosen"]
    fit = json.loads(Path("run/full_fit.json").read_text())[name[0]]
    c = fit["chosen"]
    chosen = json.loads(Path("run/selection.json").read_text())["selected"]
    pilot = infer(models("pilot04"), d["x"])[0]
    new = infer(models(chosen), d["x"])[0]
    g = d["g"]
    res = {}
    for method, fields, params in [
        ("pilot04", pilot, prev),
        ("refit", pilot, c),
        ("selected", new, c),
        ("assisted", new, c),
        ("depth", fill(d, fit["length"]), c),
    ]:
        drive = drive_field(*g[:2], fields)
        applied = d["force"] / params["E"] if method == "assisted" else None
        u, R, j = simulate(
            *g, drive, params["nu"], params["skin"], steps=74, loads=applied
        )
        a, b = observe(g, u)
        res[method] = {
            "outer": mae(a, d["outer"]),
            "edge": mae(b, d["edge"]),
            "reaction": mae(params["E"] * R, d["force"]),
            "inward": float(b[np.isfinite(d["edge"])].mean()),
            "min_j": j,
        }
    return {
        "name": name,
        "frames": len(d["force"]),
        "measured": float(np.nanmean(d["edge"])),
        "methods": res,
    }


if __name__ == "__main__":
    Path("site").mkdir(exist_ok=True)
    meta = json.loads(Path("quality.json").read_text())
    select = json.loads(Path("run/selection.json").read_text())
    keys = ["flat", "pilot04", *FAMILIES, "joint"]
    names = [n for n, r in meta.items() if r["part"] == "test"]
    with ProcessPoolExecutor(7) as pool:
        bodies = list(pool.map(body_eval, names))
        Path("run/body.json").write_text(json.dumps(bodies, allow_nan=False, indent=2))
        results = dict(zip(keys, pool.map(evaluate, keys)))
    means = {
        k: {
            q: float(np.mean([r["methods"][k][q] for r in bodies]))
            for q in ("outer", "edge", "reaction", "inward")
        }
        for k in bodies[0]["methods"]
    }
    report = {
        "models": results,
        "physics": means,
        "body": bodies,
        "selection": select,
        "sessions": meta,
        "fit": json.loads(Path("run/full_fit.json").read_text()),
    }
    Path("site/report.json").write_text(json.dumps(report, allow_nan=False))
    print(means)
