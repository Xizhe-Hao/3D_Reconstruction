"""Causal ADC model with travel supervision. Does not read fixture pose or travel at inference."""

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from torch import nn
from torch.nn import functional as F

from contact_field import SEEDS, meta, temporal


def pads(x):
    a = x[:, 0].copy()

    def past(z, n):
        return uniform_filter1d(z, n, axis=0, origin=(n - 1) // 2, mode="nearest")

    lag = [past(a, n) for n in (3, 9, 30, 80, 200)]
    z = [a, *lag]
    feat = z + [np.arcsinh(10 * (i - j)) for i, j in itertools.pairwise(z)]
    feat.extend([np.arcsinh(8 * past(abs(a - lag[0]), n)) for n in (6, 24, 60)])
    feat.extend([np.maximum.accumulate(lag[0], 0), np.minimum.accumulate(lag[0], 0)])
    return np.stack(feat, 2).astype("f")


class Touch(nn.Module):
    def __init__(self):
        super().__init__()
        self.pad = nn.Sequential(
            nn.Linear(16, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU()
        )
        self.global_head = nn.Sequential(
            nn.Linear(64, 64), nn.SiLU(), nn.Dropout(0.12), nn.Linear(64, 32), nn.SiLU()
        )
        self.travel = nn.Linear(32, 1)
        self.local = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 16))
        self.pred = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.PixelShuffle(4),
        )

    def forward(self, x):
        h = self.pad(x)
        g = self.global_head(torch.cat((h.mean(1), h.amax(1)), 1))
        z = self.local(torch.cat((h, g[:, None].expand_as(h)), 2))
        spatial = self.pred(z.transpose(1, 2).reshape(-1, 16, 4, 4))
        a = self.travel(g) * 10.0
        # independent spatial decoder, no nominal shape prior
        return F.interpolate(
            spatial, size=45, mode="bicubic", align_corners=False
        ).flatten(1), a.flatten()


def train(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)

    def sample(n):
        with np.load("learning/" + n + ".npz") as l:
            return (
                pads(l["x"]),
                l["y"].astype("f"),
                temporal(np.load("run/" + n + ".npy"))[:, 0],
            )

    data = [sample(n) for n, m in meta().items() if m["part"] == "train"]
    x, y, t = [torch.tensor(np.concatenate(col)) for col in zip(*data)]
    del data
    model = Touch()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    steps = 4800
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    for j in range(steps):
        idx = torch.randint(len(x), (96,))
        src = x[idx]
        truth = y[idx].reshape(-1, 45, 45)
        for axis in (1, 2):
            if torch.rand(1) < 0.5:
                src = src.reshape(-1, 4, 4, 16).flip(axis).reshape(-1, 16, 16)
                truth = truth.flip(axis)
        truth = truth.flatten(1)
        pred, tr = model(src)
        w = truth.isfinite() * (1 + 1.5 * (truth > 1))
        error = F.smooth_l1_loss(pred, truth.nan_to_num(), beta=0.5, reduction="none")
        loss = (w * error).sum() / w.sum() + 0.22 * F.smooth_l1_loss(tr, t[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if j % 1000 == 999:
            print(seed, j, loss.item(), flush=True)
    torch.save(model.state_dict(), f"run/adc-{seed}.pt")


@torch.no_grad()
def tactile(x):
    def single(seed):
        net = Touch()
        net.load_state_dict(
            torch.load(f"run/adc-{seed}.pt", map_location="cpu", weights_only=True)
        )
        return net.eval()(torch.tensor(pads(x)))

    p, tr = [
        torch.stack(col).mean(0).numpy()
        for col in zip(*(single(seed) for seed in SEEDS))
    ]
    return p, temporal((tr + 8).clip(0, 30))


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(train, SEEDS))
