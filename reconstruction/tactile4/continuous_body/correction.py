"""Continuous exterior supervision, with or without a TL-MPM skip connection."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from contact_field import SEEDS, features, meta, network


def sample(n, kind, mode):
    assert meta()[n]["part"] == "train"
    with (
        np.load("obs/" + n + ".npz") as o,
        np.load("cache/" + n + ".npz") as c,
        np.load("dense/" + n + ".npz") as r,
    ):
        x = features(n, o["xy"], o["bb"], kind)[0]
        t = c["tm"]
        y = r[kind].astype("f")
        assert np.array_equal(r["ids"], c["ids"])
        if mode == "res":
            with np.load("fit/" + n + ".npz") as p:
                assert np.array_equal(p["ids"], r["ids"])
                y -= p[kind].astype("f")
        valid = np.flatnonzero(np.isfinite(y).any(0))
        assert valid.size
        return x, t, y, np.resize(valid, len(x))


def train(args):
    mode, kind, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = [sample(n, kind, mode) for n, m in meta().items() if m["part"] == "train"]
    lengths = torch.tensor([len(a[1]) for a in data])
    x, t, y, indices = [
        torch.from_numpy(
            np.stack(
                [
                    np.pad(
                        a, [(0, max(map(len, col)) - len(a))] + [(0, 0)] * (a.ndim - 1)
                    )
                    for a in col
                ]
            )
        )
        for col in zip(*data)
    ]
    del data
    model = network(x.size(-1))
    steps = 3200 if kind == "outer" else 1700
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    for i in range(steps):
        s = torch.randint(len(x), (24, 1))
        f = (torch.rand(24, 18) * lengths[s]).long()
        idx = indices[s, torch.randint(x.size(1), (24, min(64, x.size(1))))]
        labels = y[s[:, :, None], f[:, :, None], idx[:, None, :]]
        time = t[s, f]
        pred = torch.bmm(time, model(x[s, idx]).transpose(1, 2))
        mask = labels.isfinite() * (1 + (time[:, :, :1] > 3).float())
        loss = (
            (0.04 + (pred - labels.nan_to_num()).square()).sqrt() * mask
        ).sum() / mask.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    torch.save(model.state_dict(), Path("run") / f"{mode}_{kind}-{seed}.pt")
    print(mode, kind, seed, loss.item(), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    assert mode in ("res", "direct")
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(train, [(mode, k, s) for k in ["outer", "edge"] for s in SEEDS]))
