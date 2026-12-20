"""Self-contained held-out tactile benchmark replay."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import torch

from campaign import Spatial, load


def encode(x):
    arr = np.where(np.isfinite(x), np.rint(x * 100).clip(-32767, 32767), -32768)
    return base64.b64encode(arr.astype("<i2").tobytes()).decode()


def numbers(v, digits=2):
    return [round(float(n), digits) if np.isfinite(n) else None for n in v]


@torch.no_grad()
def export(root, runs, html, surface=None):
    data = load(root, surface)["test"]
    nets = {}
    variants = {}
    coverage = {}
    measured_sessions = set()
    pred = {}
    for run in runs:
        report = json.loads((run / "summary.json").read_text())
        if surface:
            measured_sessions.update(report["surface_sessions"]["test"])
            coverage = {k: len(v) for k, v in report["surface_sessions"].items()}
        if report["groups"]["test"] != [a[0] for a in data]:
            raise ValueError("Test clips mismatch")
        for mode, m in report["models"].items():
            pred[mode] = dict(np.load(run / (mode + ".npz")))
            variants[mode] = m
            if surface:
                if "dent_mm" not in m:
                    raise ValueError("No test surfaces")
                net = Spatial(mode)
                net.load_state_dict(torch.load(run / (mode + ".pt"), weights_only=True))
                nets[mode] = net.eval()
    selected = min(variants, key=lambda k: variants[k]["val_score"])
    clips = []
    start = 0
    for name, ids, t, x, features, f, s, pos, match in data:
        if name not in measured_sessions:
            match = {}
        sl = slice(start, start + len(t))
        output = {}
        mask = f > 1
        for k, p in pred.items():
            force = p["force"][sl]
            xy = p["xy"][sl]
            output[k] = {
                "f": numbers(force),
                "s": numbers(p["sink"][sl]),
                "x": numbers(xy[:, 0]),
                "y": numbers(xy[:, 1]),
                "err": [
                    float(np.nanmean(abs(force[mask] - f[mask]))),
                    float(np.linalg.norm(xy[mask] - pos[mask], axis=1).mean()),
                    float(np.nanmean(abs(p["sink"][sl][mask] - s[mask]))),
                ],
            }
        if surface:
            for mode, net in nets.items():
                output[mode]["params"] = encode(
                    net(torch.tensor(features), "parameters").numpy()
                )
        clips.append(
            dict(
                name=name,
                t=numbers(t, 3),
                id=ids.tolist(),
                x=x.round().astype(int).tolist(),
                f=numbers(f),
                s=numbers(s),
                target=pos[0].tolist(),
                p=output,
                obs={str(j): encode(match[k]) for j, k in enumerate(ids) if k in match},
            )
        )
        start = sl.stop
    result = dict(
        clips=clips,
        models=variants,
        selected=selected,
        groups=report["groups"],
        coverage=coverage,
    )
    text = json.dumps(result, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    html.write_text(
        Path(__file__)
        .with_name("campaign.html")
        .read_text()
        .replace("__REPORT__", text)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("html", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--surface", type=Path)
    args = p.parse_args()
    export(args.root, args.runs, args.html, args.surface)
