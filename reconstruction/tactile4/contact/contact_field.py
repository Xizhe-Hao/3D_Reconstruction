"""Factorized contact response field. Geometry is a fixture input, never a depth label."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.sparse import diags, eye, kronsum
from scipy.sparse.linalg import splu
from torch import nn

Y, X = np.mgrid[-44:45:2, -44:45:2].reshape(2, -1)
V, U = np.mgrid[-100:101:4, -100:101:4].reshape(2, -1)


def geometry(tip, x, y):
    a, b = {"A1": (17.5, 5.0), "A2": (9.35, 9.35)}.get(tip, (0.0, 0.0))
    sep = {"D1": 10.75, "D2": 21.5, "D3": 32.25}.get(tip, 0.0)
    r = {
        "A3": 28.4 / np.sqrt(3),
        "B1": 7.5,
        "B2": 10.55,
        "B3": 15.0,
        "B4": 22.5,
        "C1": 10.55,
    }.get(tip, 7.5)
    if a:
        i, j = abs(x) - a, abs(y) - b
        s = np.hypot(i.clip(0), j.clip(0)) + np.minimum(np.maximum(i, j), 0)
        return s, a, b, 0, 0
    # A3 is represented by its circumcircle for the training mask only.
    return np.hypot(abs(x) - sep, y) - r, r + sep, r, sep, r


def features(n, xy, bb, kind):
    l, r, b, t = bb
    if kind == "edge":
        along = np.arange(-36, 37, 12)
        x, y = (
            np.r_[along * 0 + l, along * 0 + r, along, along],
            np.r_[along, along, along * 0 + b, along * 0 + t],
        )
    else:
        x, y = (X, Y) if kind == "top" else (U, V)
    tx, ty = xy
    u, v = x - tx, y - ty
    tip = n.split("_")[1]
    d, a, h, sep, rad = geometry(tip, u, v)
    z = d.clip(0)
    edgeX = np.minimum(x - l, r - x)
    edgeY = np.minimum(y - b, t - y)
    data = [
        z / 30,
        np.exp(-z / 15),
        abs(u) / 50,
        abs(v) / 50,
        np.hypot(u, v) / 45,
        np.maximum(abs(u) - a, 0) / 30,
        np.maximum(abs(v) - h, 0) / 30,
        (np.hypot(abs(u) + sep, v) - rad) / 50 if sep else z / 50,
        a / 20,
        h / 15,
        sep / 20,
        float(tip == "C1"),
        float(n[0] == "B"),
        float(tip == "A1"),
        float(tip == "A3"),
        u / 60,
        v / 60,
        x / 55,
        y / 55,
        edgeX / 60,
        edgeY / 60,
        (44 - abs(x)) / 40,
        (44 - abs(y)) / 40,
        np.minimum(tx - l, r - tx) / 60,
        np.minimum(ty - b, t - ty) / 60,
    ]
    if kind == "edge":
        data.extend(np.eye(4).repeat(7, axis=0).T)
    return np.stack(np.broadcast_arrays(*data), 1).astype("f"), d


def temporal(tr):
    s = np.nan_to_num(tr).clip(0, 30)
    a = (s - 8).clip(0)

    def past(n):
        return uniform_filter1d(a, n, origin=(n - 1) // 2, mode="nearest")

    return np.stack(
        [
            a,
            (s - 5).clip(0) - a,
            (s - 14).clip(0),
            (s - 21).clip(0),
            past(5) - a,
            past(30) - a,
            past(100) - a,
            np.minimum(a, 2),
        ],
        1,
    ).astype("f")


def record(n, kind):
    with np.load("obs/" + n + ".npz") as o:
        g, d = features(n, o["xy"], o["bb"], kind)
        with np.load("learning/" + n + ".npz") as l:
            tr = np.load("run/" + n + ".npy")
            ix = np.searchsorted(l["ids"], o["ids"])
            assert np.array_equal(l["ids"][ix], o["ids"])
            tm = temporal(tr)
            if kind == "top":
                y = l["y"].astype("f")
            else:
                tm = tm[ix]
                y = o[kind].reshape(len(ix), -1).astype("f")
    return g, tm, y, d, ix


def network(dim):
    return nn.Sequential(
        nn.Linear(dim, 48),
        nn.SiLU(),
        nn.Linear(48, 48),
        nn.SiLU(),
        nn.Linear(48, 8, bias=False),
    )


def meta():
    return json.loads(Path("quality.json").read_text())


def train(arg):
    kind, seed = arg
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    inputs = [record(n, kind)[:3] for n, m in meta().items() if m["part"] == "train"]
    g, t, y = [
        torch.from_numpy(
            np.array(
                [
                    np.pad(
                        s,
                        ((0, max(map(len, col)) - len(s)), (0, 0)),
                        constant_values=np.nan,
                    )
                    for s in col
                ]
            )
        )
        for col in zip(*inputs)
    ]
    model = network(g.shape[-1])
    steps = {"top": 3900, "outer": 2500, "edge": 1300}[kind]
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    for i in range(steps):
        a = torch.randint(len(g), (24, 1))
        b = torch.randint(g.size(1), (24, min(80, g.size(1))))
        c = torch.randint(t.size(1), (24, 14))
        labels = y[a[:, :, None], c[:, :, None], b[:, None, :]]
        pred = torch.bmm(t[a, c].nan_to_num(), model(g[a, b]).transpose(1, 2))
        diff = pred - labels.nan_to_num()
        weights = labels.isfinite() * (
            1.0 + 0.6 * (labels > 1) if kind == "top" else 1.0
        )
        loss = (
            torch.sqrt(0.04 + diff.square()) * weights
        ).sum() / weights.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    torch.save(model.state_dict(), f"run/{kind}-{seed}.pt")
    print(kind, seed, loss.item(), flush=True)


SEEDS = (11, 21, 31)


def field(g, kind):
    with torch.no_grad():

        def single(s):
            model = network(g.shape[-1])
            model.load_state_dict(
                torch.load(f"run/{kind}-{s}.pt", map_location="cpu", weights_only=True)
            )
            return model(torch.tensor(g)).numpy()

        return np.mean([single(s) for s in SEEDS], 0).T


@lru_cache(maxsize=8)
def transition(mask):
    # Same 2 mm grid and training-selected 14 mm screening length as Full 01.
    n = 45
    line = diags(
        [-np.ones(n - 1), np.r_[1, np.full(n - 2, 2), 1], -np.ones(n - 1)], [-1, 0, 1]
    )
    matrix = (eye(n * n) + kronsum(line, line) * 49.0).tocsc()
    free = np.frombuffer(mask, dtype=bool)
    fixed = np.unique(matrix[free][:, ~free].nonzero()[1])
    cols = np.where(~free)[0][fixed]
    return cols, splu(matrix[free][:, free]).solve(-matrix[free][:, cols].toarray())


def complete(p, d, tm, material):
    # Fix rigid contacts and exterior. Solve the screened membrane in the narrow gap.
    depth = np.maximum(0, tm[:, 0] - (1 if material == "A" else -1) * tm[:, 1] / 3)
    # Underestimated punch depth can leave an impossible annular trench.
    # Use only the model's own rim estimate to bound the contact, never camera data.
    ring = (d > 2) & (d <= 5)
    if ring.any():
        predicted = np.quantile(p[:, ring], 0.9, axis=1)
        depth += np.clip(predicted - depth, 0, 3)
    z = p.copy()
    z[:, d <= 0] = depth[:, None]
    free = (d > 0) & (d <= 5)
    if free.any():
        cols, transfer = transition(free.tobytes())
        membrane = z[:, cols] @ transfer.T
        u = d[free] / 5
        extended = p[:, free] * u * (2 - u) + depth[:, None] * (1 - u) ** 2
        # Only substitute the membrane where the predicted gap would overshoot.
        excess = np.clip((extended - depth[:, None]) / 0.8, 0, 1)
        z[:, free] = np.minimum(
            depth[:, None], extended * (1 - excess) + excess * membrane
        )
    return z.astype("f")


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(9) as pool:
        list(pool.map(train, [(k, s) for k in ("top", "outer", "edge") for s in SEEDS]))
