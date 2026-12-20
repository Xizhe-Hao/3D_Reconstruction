"""Predict normal displacement at independent spatial knots, using tactile features only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from campaign import Spatial, load
from model import GRID, PADS


class Controls(nn.Module):
    def __init__(self, side=8):
        super().__init__()
        axis = torch.linspace(-42, 42, side)
        nodes = torch.cartesian_prod(axis, axis).flip(-1)
        self.register_buffer("nodes", nodes)
        self.register_buffer("r2", torch.cdist(GRID, nodes).square())
        self.register_buffer(
            "pad_kernel",
            torch.softmax(-torch.cdist(nodes, PADS).square() / (2 * 13**2), 1),
        )
        self.register_buffer("nearest", torch.cdist(nodes, GRID).argmin(1))
        self.width = nn.Parameter(torch.tensor(0.0))
        self.field = nn.Sequential(
            nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )

    def kernel(self):
        sigma = 3 + 6 * self.width.sigmoid()
        return torch.softmax(-self.r2 / (2 * sigma.square()), 1)

    def forward(self, x, sink, xy):
        # Shared, position-relative head at every knot. Amplitude vanishes at zero sink.
        offset = (self.nodes[None] - xy[:, None]) / 22
        local = (x @ self.pad_kernel.T).transpose(1, 2)
        v = torch.cat(
            [
                local,
                offset.abs(),
                offset.square().sum(-1, True).sqrt(),
                sink[:, None, None].expand(-1, len(self.nodes), 1) / 10,
            ],
            2,
        )
        u = 1.5 * sink[:, None] * self.field(v).squeeze(-1).sigmoid()
        return u, u @ self.kernel().T


def valid_reference(ids, force, sink, frames):
    first = np.asarray(frames[:3])
    indices = np.flatnonzero(np.isin(ids, first))
    if len(indices) != 3:
        return False
    return not (np.any(force[indices] > 1) or np.any(sink[indices] > 0.25))


def screen(groups, maps):
    for samples in groups.values():
        for name, ids, _, _, _, f, s, _, match in samples:
            if match:
                with np.load(maps / (name + ".npz")) as data:
                    if not valid_reference(ids, f, s, data["frame"]):
                        match.clear()


def fit(groups, signal, side):
    torch.manual_seed(1220)
    model = Controls(side)
    opt = torch.optim.AdamW(model.parameters(), lr=0.015)

    def batch(samples):
        pairs = [
            (row[4][i], row[-1][k])
            for row in samples
            for i, k in enumerate(row[1])
            if k in row[-1]
        ]
        if not pairs:
            return None
        x, y = [torch.tensor(np.stack(a), dtype=torch.float32) for a in zip(*pairs)]
        with torch.no_grad():
            _, s, xy, _ = signal(x)
        return x, s, xy, y

    data = {k: batch(v) for k, v in groups.items()}
    x, s, xy, y = data["train"]

    def loss(pred, truth):
        ok = truth.isfinite()
        a = nn.functional.smooth_l1_loss(
            pred[ok], truth[ok], beta=0.7, reduction="none"
        )
        return (a * (1 + 2 * (truth[ok] > 1))).mean()

    best = float("inf")
    for step in range(1, 241):
        u, p = model(x, s, xy)
        objective = loss(p, y) + 0.35 * loss(u, y[:, model.nearest])
        opt.zero_grad()
        objective.backward()
        opt.step()
        if step % 20 == 0:
            with torch.no_grad():
                val = data["val"]
                score = float(loss(model(*val[:3])[1], val[3])) if val else -step
                if score < best:
                    best = score
                    state = {k: v.clone() for k, v in model.state_dict().items()}
                    chosen = step
    model.load_state_dict(state)
    stats = {
        "side": side,
        "step": chosen,
        "sigma": round(float(3 + 6 * model.width.detach().sigmoid()), 3),
    }
    with torch.no_grad():
        for key, items in data.items():
            if items is None:
                continue
            *args, target = items
            err = (model(*args)[1] - target).abs()
            ok = target.isfinite()
            dent = target > 1
            stats[key] = {
                "groups": sum(bool(r[-1]) for r in groups[key]),
                "frames": len(target),
                "mae": round(float(err[ok].mean()), 3),
                "dent": round(float(err[dent].mean()), 3) if dent.any() else None,
            }
    return model, stats


def save(path, obj):
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))


def compact(arr):
    return np.round(np.asarray(arr, dtype=float), 3).tolist()


@torch.no_grad()
def export(groups, signal, model, dest, stats):
    info = {
        "models": stats,
        "sessions": [],
        "nodes": compact(model.nodes),
        "pads": compact(PADS),
    }
    model.kernel().numpy().astype("<f4").tofile(dest / "kernel.bin")
    for name, ids, t, d, x, f, s, xy, match in groups["test"]:
        inp = torch.from_numpy(x)
        fp, sp, loc, _ = signal(inp)
        u = torch.cat(
            [model(*a)[0] for a in zip(inp.split(256), sp.split(256), loc.split(256))]
        )
        (u.numpy() * 100).round().astype("<i2").tofile(dest / (name + ".bin"))
        meas = {
            str(i): np.where(np.isfinite(a), np.rint(a * 100), -32768)
            .astype(int)
            .tolist()
            for i, a in match.items()
        }

        def labels(a):
            return [round(float(v), 3) if np.isfinite(v) else None for v in a]

        save(
            dest / (name + ".json"),
            {
                "name": name,
                "ids": ids.tolist(),
                "t": compact(t),
                "adc": d.round().astype(int).tolist(),
                "force": labels(f),
                "sink": labels(s),
                "xy": compact(xy[0]),
                "f": compact(fp),
                "s": compact(sp),
                "p": compact(loc),
                "maps": meas,
            },
        )
        info["sessions"].append(name)
    save(dest / "index.json", info)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ["root", "maps", "checkpoint", "dest"]:
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    groups = load(a.root, a.maps)
    screen(groups, a.maps)
    signal = Spatial("shared")
    signal.load_state_dict(
        torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    )
    signal.eval().requires_grad_(False)
    stats = []
    for side in [4, 8]:
        model, report = fit(groups, signal, side)
        print(report, flush=True)
        stats.append(report)
        torch.save(model.state_dict(), a.dest.parent / f"nodes{side**2}.pt")
    export(groups, signal, model, a.dest, stats)
