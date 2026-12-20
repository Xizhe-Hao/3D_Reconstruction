"""Split by entire session groups, train on causal windows and export held-out predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import TactileNet

WINDOW = 24


def split(root, by, test, val):
    seen = set()
    groups = {"train": [], "val": [], "test": []}
    for path in sorted(root.glob("*.npz")):
        with np.load(path) as d:
            pilot = bool(d["pilot"])
            if pilot != (by == "press"):
                raise ValueError(
                    "Separate fixed-position pilot clips and new recordings"
                )
            if by == "position":
                group = ",".join(f"{v:g}" for v in d["xy"])
            else:
                group = path.stem if pilot else str(d[by])
            seen.add(group)
            groups[
                "test" if group in test else "val" if group in val else "train"
            ].append(path)
    if (set(test) | set(val)) - seen:
        raise ValueError("Unknown group, available groups: " + str(sorted(seen)))
    if set(test) & set(val) or not all(groups.values()):
        raise ValueError(
            "Require disjoint, nonempty training / validation / test groups"
        )
    return groups


def read_clip(path):
    with np.load(path) as d:
        x = torch.tensor(d["tactile"], dtype=torch.float32)
        t = torch.tensor(d["time"], dtype=torch.float32)
        # Do not feed another recording or bridge a dropout into this history.
        start = (
            torch.where(torch.diff(t, prepend=t[:1]) > 0.4, torch.arange(len(t)), 0)
            .cummax(0)
            .values
        )
        i = torch.arange(len(t))[:, None] + torch.arange(1 - WINDOW, 1)
        return (
            x[i.maximum(start[:, None])],
            torch.tensor(d["force"], dtype=torch.float32),
            torch.tensor(d["xy"], dtype=torch.float32).expand(len(x), 2),
            torch.tensor(d["drop"], dtype=torch.float32),
            t,
            torch.tensor(
                d["punch"] if "punch" in d else np.full_like(d["drop"], np.nan)
            ),
        )


def load(paths):
    return tuple(torch.cat(v) for v in zip(*(read_clip(p) for p in paths)))


def loss(out, batch, fixed, auxiliary=True):
    f, xy, z = out
    _, load_n, pos, drop, _, punch = batch
    valid = torch.isfinite(load_n)
    force_loss = (f[valid] - load_n[valid]).abs().sum() / valid.sum().clamp_min(1)
    weight = torch.isfinite(drop).float() * (1 + 6 * (drop > 1))
    shape_loss = (
        (z - drop.nan_to_num()).abs() * weight
    ).sum() / weight.sum().clamp_min(1)
    hit = valid & (load_n > 1)
    loc_loss = (xy[hit] - pos[hit]).abs().sum() / hit.sum().clamp_min(1)
    if auxiliary:
        image = z.reshape(-1, 45, 45)
        shape_loss = shape_loss + 0.3 * sum(
            image.diff(n=2, dim=k).square().mean() for k in [1, 2]
        )
        if fixed:
            contact = torch.isfinite(punch)
            shape_loss = shape_loss + 0.12 * (
                z[contact] - punch[contact]
            ).abs().sum() / contact.sum().clamp_min(1)
    return force_loss / 5 + shape_loss + (0 if fixed else loc_loss / 20)


@torch.no_grad()
def predict(net, data):
    return tuple(torch.cat(a) for a in zip(*(net(x) for x in data[0].split(128))))


def score(out, batch, fixed):
    f, xy, z = out
    _, force, target, drop, _, _ = batch
    hit = force > 1
    err = (z - drop).abs()
    dent = err[drop > 1]
    if not len(dent) or not hit.any():
        raise ValueError("Test needs contact and visible depressions")
    return {
        "frames": len(f),
        "load_mae": float((f - force).abs().nanmean()),
        "pos_mm": None if fixed else float((xy[hit] - target[hit]).norm(dim=1).mean()),
        "all_mm": float(err.nanmean()),
        "dent_mm": float(dent.mean()),
        "p90_mm": float(np.percentile(dent.cpu().numpy(), 90)),
        "dent_cells": len(dent),
    }


def train(a):
    torch.set_num_threads(2)
    groups = split(a.root, a.by, a.test, a.val)
    fixed = a.by == "press"
    data, val, test = [load(groups[s]) for s in ("train", "val", "test")]
    if a.device != "cpu":
        val, test = [tuple(t.to(a.device) for t in d) for d in (val, test)]
    a.dest.mkdir(exist_ok=True, parents=True)
    report = {
        "groups": {k: [p.stem for p in v] for k, v in groups.items()},
        "split": a.by,
        "seed": a.seed,
        "steps": a.steps,
        "models": {},
    }
    for variant in ("dense", "frame", "field"):
        torch.manual_seed(a.seed)
        net = TactileNet(variant).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        rng = torch.Generator().manual_seed(a.seed)
        best = float("inf")
        path = a.dest / (variant + ".pt")
        for step in range(1, a.steps + 1):
            ids = torch.randint(len(data[0]), (48,), generator=rng)
            batch = [x[ids].to(a.device) for x in data]
            opt.zero_grad()
            loss(net(batch[0]), batch, fixed).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            schedule.step()
            if step % 50 == 0 or step == a.steps:
                v = float(loss(predict(net, val), val, fixed, auxiliary=False))
                if v < best:
                    best, chosen = v, step
                    torch.save({"weights": net.state_dict(), "fixed": fixed}, path)
        net.load_state_dict(torch.load(path, weights_only=True)["weights"])
        pred = predict(net, test)
        result = dict(score(pred, test, fixed), best_step=chosen, val_loss=best)
        report["models"][variant] = result
        print(variant, result, flush=True)
        np.savez_compressed(
            a.dest / (variant + ".npz"),
            force=pred[0].cpu().numpy(),
            xy=pred[1].cpu().numpy(),
            drop=pred[2].cpu().numpy(),
        )
    report["selected"] = min(
        report["models"], key=lambda v: report["models"][v]["val_loss"]
    )
    (a.dest / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument(
        "--by", choices=["press", "position", "indenter", "sponge"], required=True
    )
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--val", nargs="+", required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--seed", type=int, default=20)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train(p.parse_args())
