"""Fit force + contact geometry + D405 sink -> shared 4 x 4 tactile transducer."""

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from campaign import group, positions, signals
from prepare import ROOT
from torch import nn

TIPS = {
    "A1": (35, 10, 350, 0),
    "A2": (18.7, 18.7, 350, 0),
    "B1": (15, 15, 177, 1),
    "B2": (21.1, 21.1, 350, 1),
    "B3": (30, 30, 707, 1),
    "B4": (45, 45, 1590, 1),
    "C1": (21.1, 21.1, 350, 2),
}
PADS = np.array(
    [[(c - 1.5) * 21.5, (r - 1.5) * 21.5] for r in range(4) for c in range(4)]
)
KNOTS = np.array([0, 1, 2, 3, 5, 7, 10, 13, 16, 20, 24, 28, 32, 36, 40], float)


def features(xy, tip, b, force, sink):
    w, h, area, kind = TIPS[tip]
    dx, dy = abs(PADS - np.asarray(xy)).T
    gap = (
        np.hypot((dx - w / 2).clip(0), (dy - h / 2).clip(0))
        if kind == 0
        else (np.hypot(dx, dy) - w / 2).clip(0)
    )
    if kind:
        inside = (w / 2 - np.hypot(dx, dy)).clip(0)
    else:
        inside = np.minimum(w / 2 - dx, h / 2 - dy).clip(0)
    # Soft pad/footprint overlap and deformation outside the footprint.
    overlap = np.clip(0.5 + (inside - gap) / 8, 0, 1)
    f = np.atleast_1d(force).astype(float).clip(0, 40)[:, None]
    d = np.atleast_1d(sink).astype(float).clip(0, 25)[:, None]
    values = [
        dx / 32,
        dy / 32,
        gap / 24,
        overlap,
        np.exp(-gap / 9),
        np.hypot(dx, dy) / 40,
        w / 35,
        h / 35,
        area / 700,
        float(kind == 2),
        float(b),
        f / 16,
        d / 16,
        f / (area * 0.05),
        d * np.exp(-gap / 16) / 16,
        f * np.exp(-gap / 9) / 16,
        abs(PADS[:, 0]) / 33,
        abs(PADS[:, 1]) / 33,
    ]
    return np.stack(np.broadcast_arrays(*values), axis=-1).astype("f")


def calibrated_curve(force, sink):
    # Per-tip, per-sample median relation; only training positions contribute.
    ok = (force > 0.25) & (sink > 0.3) & (force <= 40) & np.isfinite(sink)
    x = force[ok]
    y = sink[ok]
    if len(x) < 40:
        raise ValueError("insufficient loaded samples")
    curve = [0.0]
    base = KNOTS[KNOTS <= 24]
    for f in base[1:]:
        nearest = np.argsort(abs(x - f))[: max(30, len(x) // 35)]
        curve.append(float(np.median(y[nearest])))
    d = np.maximum.accumulate(curve).clip(0, 20)
    # Smooth a sparse load grid with a through-origin nonnegative slope.
    slope = np.dot(d, base) / np.dot(base, base)
    result = (0.65 * d + 0.35 * slope * base).clip(0, 19).tolist()
    # Above 24 N, use local data where available. Else continue with
    # decreasing compliance towards the simulation's 20 mm sink limit.
    headroom = 20 - result[-1]
    for f in KNOTS[KNOTS > 24]:
        near = y[abs(x - f) < 2]
        prev = result[-1]
        high = prev + (20 - prev) * (1 - np.exp(-4 * slope / headroom))
        if len(near) >= 12:
            high = 0.7 * max(prev, float(np.median(near))) + 0.3 * high
        result.append(min(19.99, high))
    return result


class Transducer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, 36), nn.SiLU(), nn.Linear(36, 24), nn.SiLU(), nn.Linear(24, 1)
        )

    def forward(self, x):
        a = self.net(x).squeeze(-1)
        # Bounded, zero in free space and at zero load.
        proximity = torch.exp(-1.75 * x[..., 2])
        ramp = (x[..., 11] * 5 + x[..., 12] * 3).clamp(0, 1)
        return (
            2250
            * torch.sigmoid(a - 3.3)
            * ramp
            * proximity
            * (1 - x[..., 2] / 1.8).clamp(0, 1)
        )


def build():
    groups = {s: [] for s in ("train", "val", "test")}
    for name, xy in positions(ROOT / "README.md").items():
        material, tip, _ = name.split("_", 2)
        if tip not in TIPS:
            continue
        path = ROOT / "signals" / (name + ".zip")
        _ids, t, delta, f, s = signals(path)
        use = (t >= 3) & (f > 0.3) & (s > 0.25) & np.isfinite(f) & np.isfinite(s)
        with zipfile.ZipFile(path) as archive:
            rows = csv.DictReader(
                io.StringIO(archive.read(name + "/sensor_raw.csv").decode("utf-8-sig"))
            )
            first = [r for r, tt in zip(rows, t) if tt < 3]
        base = np.median(
            [
                [int(r[f"r{i}c{j}_adc12"]) for i in range(1, 5) for j in range(1, 5)]
                for r in first
            ],
            0,
        )
        groups[group(xy)].append(
            {
                "name": name,
                "tip": tip,
                "b": material == "B",
                "xy": xy,
                "f": f[use],
                "s": s[use],
                "y": delta[use],
                "baseline": base,
            }
        )
    return groups


def tensors(records, curves=None):
    def sink(r):
        if curves is None:
            return r["s"]
        return np.interp(r["f"], KNOTS, curves[r["name"][0]][r["tip"]])

    x = [features(r["xy"], r["tip"], r["b"], r["f"], sink(r)) for r in records]
    return torch.from_numpy(np.concatenate(x)), torch.from_numpy(
        np.concatenate([r["y"] for r in records])
    )


@torch.no_grad()
def report(p, y):
    err = (p - y).abs()
    strong = y > 100
    return {
        "frames": len(y),
        "mae": float(err.mean()),
        "active_mae": float(err[strong].mean()),
        "peak_mae": float((p.amax(1) - y.amax(1)).abs().mean()),
        "active_count": int(strong.sum()),
    }


def fit():
    torch.manual_seed(1220)
    torch.set_num_threads(2)
    groups = build()
    train = groups["train"]
    curves = {}
    ranges = {}
    for mat in "AB":
        curves[mat] = {}
        ranges[mat] = {}
        for tip in TIPS:
            records = [r for r in train if r["tip"] == tip and r["name"][0] == mat]
            ranges[mat][tip] = float(max(r["f"].max() for r in records))
            curves[mat][tip] = calibrated_curve(
                *[np.concatenate([r[k] for r in records]) for k in ["f", "s"]]
            )
    x, y = tensors(train)
    v, w = tensors(groups["val"])
    net = Transducer()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    best = float("inf")
    for i in range(1801):
        idx = torch.randint(len(y), (96,))
        pred = net(x[idx])
        target = y[idx].clamp_min(0)
        e = F.smooth_l1_loss(pred / 350, target / 350, beta=0.18, reduction="none")
        loss = (
            e.mean()
            + 0.10 * (torch.asinh(pred / 70) - torch.asinh(target / 70)).abs().mean()
            + 0.045
            * F.smooth_l1_loss(pred.amax(1) / 350, target.amax(1) / 350, beta=0.18)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i % 60 == 0:
            with torch.no_grad():
                stats = report(net(v), w)
            score = stats["mae"] + 0.11 * stats["active_mae"] + 0.06 * stats["peak_mae"]
            if score < best:
                best = score
                torch.save(
                    {"state": net.state_dict(), "step": i, "validation": stats},
                    "virtual.pt",
                )
    ck = torch.load("virtual.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(ck["state"])
    test, truth = tensors(groups["test"])
    approx, _ = tensors(groups["test"], curves)
    with torch.no_grad():
        summary = {
            "step": ck["step"],
            "sessions": {k: [r["name"] for r in rs] for k, rs in groups.items()},
            "train": len(x),
            "validation": ck["validation"],
            "test": report(net(test), truth),
            "estimated": report(net(approx), truth),
            "zero": report(torch.zeros_like(truth), truth),
        }
        refs = []
        for tip in TIPS:
            args = [[-8.25, 17], tip, True, 40.0, 15.0]
            refs.append(
                {"args": args, "out": net(torch.tensor(features(*args)))[0].tolist()}
            )
    params = {
        "tips": TIPS,
        "maxNormal": ranges,
        "curves": curves,
        "knots": KNOTS.tolist(),
        "baseline": np.median([r["baseline"] for r in train], 0).round().tolist(),
        "metrics": summary,
        "layers": [
            {"w": m.weight.detach().tolist(), "b": m.bias.detach().tolist()}
            for m in net.net
            if isinstance(m, nn.Linear)
        ],
    }
    Path("site/virtual.json").write_text(json.dumps(params, allow_nan=False))
    Path("references.json").write_text(json.dumps(refs))
    print(summary, flush=True)


if __name__ == "__main__":
    fit()
