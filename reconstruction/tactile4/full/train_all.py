"""Sensor-only surface comparison. Session sampling, fixed splits and locked model selection."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from full_data import LEARN, records
from learn import Surface, objective, predict
from torch import nn
from torch.nn import functional as F

RUN = Path("run")
FAMILIES = ["single8", "time4", "time8", "time12", "shared8"]
SEEDS = [1220, 1221, 1222]


class Single(Surface):
    def forward(self, x):
        x = x.reshape(-1, 6, 16)
        return super().forward(x[:, :1].expand(-1, 6, -1))


class Shared(nn.Module):
    """Common pad encoder with global context and separable local influence functions."""

    n = 8

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.response = nn.Sequential(nn.Linear(72, 48), nn.SiLU(), nn.Linear(48, 5))
        self.register_buffer(
            "pads", torch.cartesian_prod(*[(torch.arange(4) - 1.5) * 21.5] * 2)
        )
        self.register_buffer("axis", (torch.arange(8) - 3.5) * 11.25)

    def forward(self, x):
        a = x.reshape(-1, 6, 16).transpose(1, 2)
        h = self.encoder(a)
        z = torch.cat(
            [
                h,
                h.mean(1, keepdim=True).expand_as(h),
                h.amax(1, keepdim=True).expand_as(h),
            ],
            2,
        )
        out = self.response(z)
        weights = (
            F.softplus(out[:, :, 0]) * (0.1 + a[:, :, 1].abs().clamp(max=1.8))
        ) * 5
        scale = 6 + out[:, :, 1:3].sigmoid() * 24
        share = a[:, :, 1].clamp_min(0) + 0.01
        xy = (share @ self.pads) / share.sum(1, keepdim=True)
        centers = self.pads + (xy[:, None] - self.pads) * (
            0.55 * out[:, :, 3:5].sigmoid()
        )
        dist = (self.axis[None, None, :, None] - centers[:, :, None]) / scale[
            :, :, None
        ]
        ky, kx = (-0.5 * dist.square()).exp().unbind(-1)
        z = ky.transpose(1, 2).bmm(kx * weights[:, :, None])
        return F.interpolate(
            z[:, None], size=45, mode="bicubic", align_corners=False
        ).clamp_min(0).flatten(1), z.flatten(1)


def make(family):
    if family == "shared8":
        return Shared()
    if family == "single8":
        return Single(8)
    if family.startswith("time"):
        return Surface(int(family[4:]))
    raise ValueError(family)


def read(name):
    with np.load(LEARN / (name + ".npz")) as a:
        return dict(a)


def val_score(net, validation):
    vals = {}
    for xy, x, y, loaded in validation:
        p = predict(net, x)[0]
        e = (p - y).abs()
        vals.setdefault(xy, []).append(
            [float(e[loaded].nanmean()), float(e[y > 1].mean()), float(e.nanmean())]
        )
    scores = np.mean([np.mean(v, 0) for v in vals.values()], 0)
    return float(scores[0] + scores[1] + 0.25 * scores[2]), scores.tolist()


def training_data(meta):
    train = []
    validation = []
    for n, r in sorted(meta.items()):
        if r["part"] not in ("train", "val"):
            continue
        a = read(n)
        x = torch.from_numpy(a["x"])
        y = torch.from_numpy(a["y"])
        if r["part"] == "train":
            train.append((x, y))
        else:
            # Fixed validation subsample only for speed. Final metrics use all eligible frames.
            validation.append(
                (
                    tuple(r["xy"]),
                    x[::6],
                    y[::6].float(),
                    torch.from_numpy(a["load"][::6] > 1),
                )
            )
    return (
        torch.cat([t[0] for t in train]),
        torch.cat([t[1] for t in train]),
        validation,
    )


def learn(arg):
    family, seed = arg
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    dst = RUN / f"{family}-{seed}.pt"
    if dst.with_suffix(".json").exists():
        return
    start = time.monotonic()
    net = make(family)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0035)
    x, y, val = CACHED
    size = 96
    steps = (len(x) + size - 1) // size
    epochs = 5
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.004, total_steps=epochs * steps, pct_start=0.10
    )
    best = float("inf")
    history = []
    for epoch in range(epochs):
        for j, idx in enumerate(torch.randperm(len(x)).split(size)):
            a = x[idx].view(-1, 6, 4, 4)
            b = y[idx].float().view(-1, 45, 45)
            for axis in [-1, -2]:
                if torch.rand(()) < 0.5:
                    a, b = a.flip(axis), b.flip(axis)
            p = net(a)[0]
            loss = objective(p, b.flatten(1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            schedule.step()
            if j in {steps // 2, steps - 1}:
                score, values = val_score(net, val)
                it = epoch * steps + j + 1
                history.append([it, score, *values])
                if score < best:
                    best = score
                    chosen = it
                    torch.save(
                        {
                            "family": family,
                            "state": net.state_dict(),
                            "seed": seed,
                            "n": net.n,
                            "score": score,
                            "step": it,
                        },
                        dst,
                    )
        print(
            family,
            seed,
            epoch + 1,
            round(best, 4),
            int(time.monotonic() - start),
            flush=True,
        )
    dst.with_suffix(".json").write_text(
        json.dumps(
            {
                "family": family,
                "seed": seed,
                "score": best,
                "chosen": chosen,
                "history": history,
                "seconds": time.monotonic() - start,
                "train": len(x),
            },
            allow_nan=False,
        )
    )


def load(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    m = make(ck["family"])
    m.load_state_dict(ck["state"])
    return m.eval()


if __name__ == "__main__":
    import multiprocessing

    torch.set_num_threads(1)
    meta = records()
    assert len(meta) == 62
    CACHED = training_data(meta)
    print("training", len(CACHED[0]), "validation groups", len(CACHED[2]), flush=True)
    with ProcessPoolExecutor(
        15, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(learn, [(f, s) for s in SEEDS for f in FAMILIES]))
