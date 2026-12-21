"""Whole-object refinement using nonlinear TL-MPM sensitivities, isolated by split."""

import json
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from body_fit import drive_field, observe, simulate
from body_train import body_loss, parameters, sensitivities
from fit_material import fill, load_obs
from train_all import (
    FAMILIES,
    RUN,
    SEEDS,
    load,
    objective,
    predict,
    training_data,
    val_score,
)


def subset(d, take):
    for key in ["x", "ids", "t", "patch", "edge", "outer", "force"]:
        d[key] = d[key][take]
    return d


def response_cache(name):
    d = load_obs(name)
    assert d["part"] == "train"
    result = Path("jac") / (name + ".npz")
    if result.exists():
        return
    # 10 loaded times per session across the full range of forces.
    subset(
        d, np.argsort(d["force"])[np.linspace(0, len(d["force"]) - 1, 10).astype(int)]
    )
    length = json.loads((RUN / "full_fit.json").read_text())[name[0]]["length"]
    d["filled"] = fill(d, length)
    try:
        a = sensitivities(d)
    except ValueError:
        # A perturbation of a stable frame can still invert an element. Keep only fully valid stencils.
        values = []
        for j in range(len(d["x"])):
            local = subset(d.copy(), [j])
            local["filled"] = d["filled"][j : j + 1]
            try:
                values.append(sensitivities(local))
            except ValueError:
                continue
        if not values:
            raise ValueError(name)
        a = [np.concatenate(v) for v in zip(*values)]
    np.savez(result, *[v.astype("f") for v in a])


def prepare(meta):
    fit = json.loads((RUN / "full_fit.json").read_text())
    names = [n for n, r in meta.items() if r["part"] == "train"]
    assert sorted(names) == sorted(fit["A"]["train"] + fit["B"]["train"])
    Path("jac").mkdir(exist_ok=True)
    with ProcessPoolExecutor(13) as p:
        list(p.map(response_cache, names))


def solve_metrics(net, d):
    c = parameters(d["name"])
    g = d["g"]
    p = predict(net, torch.tensor(d["x"]))[0].numpy()
    u, R, _ = simulate(
        *g, drive_field(*g[:2], p), c["nu"], c["skin"], steps=74, independent=True
    )
    a, b = observe(g, u)
    return np.array(
        [
            np.nanmean(abs(a - d["outer"])),
            np.nanmean(abs(b - d["edge"])),
            np.mean(abs(c["E"] * R - d["force"])),
        ]
    )


def validation(net, val, body):
    a = val_score(net, val)
    with ThreadPoolExecutor(5) as pool:
        b = np.mean(list(pool.map(lambda d: solve_metrics(net, d), body)), 0)
    return {
        "score": float(a[0] + b[0] + b[1] + 0.12 * b[2]),
        "patch": a[1],
        "body": b.tolist(),
    }


def refine(meta):
    torch.set_num_threads(2)
    x, y, val = training_data(meta)
    vbody = [
        subset(load_obs(n), slice(None, None, 3))
        for n, r in meta.items()
        if r["part"] == "val"
    ]
    ranking = {
        f: float(
            np.mean(
                [
                    json.loads((RUN / f"{f}-{s}.json").read_text())["score"]
                    for s in SEEDS
                ]
            )
        )
        for f in FAMILIES
    }
    winner = min(ranking, key=ranking.get)
    print("family", ranking, winner, flush=True)
    a = []
    for n, r in meta.items():
        if r["part"] == "train":
            with np.load(Path("jac") / (n + ".npz")) as rec:
                a.append([rec[k] for k in rec.files])
    extra = tuple(torch.tensor(np.concatenate(t), dtype=torch.float32) for t in zip(*a))
    summary = {
        "ranking": ranking,
        "winner": winner,
        "stencils": len(extra[0]),
        "runs": {},
    }
    for seed in SEEDS:
        family = winner
        net = load(RUN / f"{winner}-{seed}.pt")
        torch.manual_seed(seed)
        opt = torch.optim.AdamW(net.parameters(), lr=0.00025)
        best = float("inf")
        history = []
        for it in range(481):
            if it:
                ids = torch.randint(len(x), (64,))
                ib = torch.randint(len(extra[0]), (24,))
                xx = x[ids].reshape(-1, 6, 4, 4)
                yy = y[ids].float().reshape(-1, 45, 45)
                for dim in (-1, -2):
                    if torch.rand(()) < 0.5:
                        xx, yy = xx.flip(dim), yy.flip(dim)
                loss = objective(net(xx)[0], yy.flatten(1)) + 0.24 * body_loss(
                    net(extra[0][ib])[0], *[v[ib] for v in extra[1:]]
                )
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            if it % 120 == 0:
                try:
                    metric = validation(net, val, vbody)
                except ValueError:
                    if it == 0:
                        raise
                    continue
                history.append(dict(step=it, **metric))
                if metric["score"] < best and it:
                    best = metric["score"]
                    chosen = it
                    torch.save(
                        {
                            "family": family,
                            "n": net.n,
                            "state": net.state_dict(),
                            "seed": seed,
                            "step": it,
                            "score": best,
                        },
                        RUN / f"joint-{seed}.pt",
                    )
        summary["runs"][seed] = {"chosen": chosen, "score": best, "history": history}
        print(seed, chosen, best, history[0]["score"], flush=True)
    base = np.mean([r["history"][0]["score"] for r in summary["runs"].values()])
    joint = np.mean([r["score"] for r in summary["runs"].values()])
    summary.update(
        selected="joint" if joint < base else winner,
        base_score=float(base),
        joint_score=float(joint),
    )
    (RUN / "selection.json").write_text(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    meta = json.loads(Path("quality.json").read_text())
    prepare(meta)
    while not all((RUN / f"{f}-{s}.json").exists() for f in FAMILIES for s in SEEDS):
        time.sleep(4)
    refine(meta)
