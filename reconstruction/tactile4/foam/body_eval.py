"""Use exact nonlinear solves on disjoint locations, without a surrogate at evaluation."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from body_fit import drive_field, mae, observe, rows, simulate
from body_train import parameters
from expand import solve
from learn import RUN, load, predict


def models():
    old, _ = load(8)
    new, _ = load(8)
    new.load_state_dict(
        torch.load(RUN / "whole.pt", map_location="cpu", weights_only=True)["state"]
    )
    return old, new


def evaluate(d):
    c = parameters(d["name"])
    g = d["g"]
    old, new = models()
    x = torch.tensor(d["x"])
    prev = predict(old, x)[0].numpy()
    curr = predict(new, x)[0].numpy()
    report = {}
    for mode, p in [
        ("old", prev),
        ("materials", prev),
        ("net", curr),
        ("combined", curr),
    ]:
        drive = drive_field(*g[:2], p)
        if mode == "old":
            u, _ = solve(*g, drive, nu=0.2, steps=74)
            R = None
        else:
            hybrid = mode == "combined"
            u, R, _j = simulate(
                *g,
                drive,
                c["nu"],
                c["skin"],
                steps=74,
                loads=d["force"] / c["E"] if hybrid else None,
            )
        outer, edge = observe(g, u)
        relevant = np.isfinite(d["edge"])
        err = abs(p - d["patch"])
        report[mode] = {
            "patch": float(np.nanmean(err)),
            "dent": float(err[d["patch"] > 1].mean()),
            "outer": mae(outer, d["outer"]),
            "edge": mae(edge, d["edge"]),
            "inward": float(edge[relevant].mean()),
            "force": mae(c["E"] * R, d["force"]) if R is not None else None,
        }
    return {
        "frames": len(d["ids"]),
        "name": d["name"],
        "part": d["part"],
        "measured_inward": float(np.nanmean(d["edge"])),
        "metrics": report,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    test = [r for r in rows() if r["part"] != "train"]
    with ThreadPoolExecutor(3) as pool:
        res = list(pool.map(evaluate, test))
    means = {}
    for mode in res[0]["metrics"]:
        means[mode] = {
            k: float(
                np.mean([r["metrics"][mode][k] for r in res if r["part"] == "test"])
            )
            for k, v in res[0]["metrics"][mode].items()
            if v is not None
        }
    print(means)
    (RUN / "body_eval.json").write_text(
        json.dumps({"average": means, "detail": res}, allow_nan=False, indent=2)
    )
