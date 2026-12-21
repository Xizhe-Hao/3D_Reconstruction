"""Causal temporal encoder for indentation with training-only crosshead labels."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from torch import nn
from torch.nn import functional as F

from contact_field import SEEDS, meta, temporal


def describe(x):
    a = x[:, 0]

    def past(z, n):
        return uniform_filter1d(z, n, axis=0, origin=(n - 1) // 2, mode="nearest")

    # order invariant across pads, no wall time, frame index, contact pose or material
    out = []
    for v in [
        a,
        a - past(a, 3),
        a - past(a, 12),
        a - past(a, 36),
        past(a, 3) - past(a, 24),
        past(a, 6) - past(a, 90),
        a - np.vstack([a[:1], a[:-1]]),
    ]:
        for z in [v, -v]:
            s = np.sort(z, axis=1)
            out.extend([s[:, -1], s[:, -2], s[:, -4], z.clip(0).sum(axis=1)])
    return np.arcsinh(12 * np.stack(out)).astype("f")


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.left = 2 * d
        self.net = nn.Sequential(
            nn.Conv1d(32, 32, 3, dilation=d),
            nn.SiLU(),
            nn.Dropout1d(0.1),
            nn.Conv1d(32, 32, 1),
        )

    def forward(self, x):
        return x + self.net(F.pad(x, (self.left, 0)))


def build():
    return nn.Sequential(
        nn.Conv1d(56, 32, 1),
        *[Block(d) for d in (1, 2, 4, 8, 16, 32)],
        nn.Conv1d(32, 1, 1),
    )


def train(seed, extend=False):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    names = [n for n, m in meta().items() if m["part"] == "train"]
    seqs = []
    for n in names:
        x = describe(np.load("learning/" + n + ".npz")["x"])
        t = temporal(np.load("run/" + n + ".npy"))[:, 0]
        seqs.append(torch.tensor(np.vstack([x, t])))
    lens = torch.tensor([s.size(1) for s in seqs])
    seq = torch.stack(
        [F.pad(s, (126, int(max(lens)) - s.size(1))) for s in seqs]
    ).transpose(1, 2)
    model = build()
    steps = 3500 if extend else 2600
    if extend:
        model.load_state_dict(torch.load(f"run/tcn-2600-{seed}.pt", weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=0.00065 if extend else 0.002)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    for j in range(steps):
        ix = torch.randint(len(names), (20, 1))
        starts = (torch.rand(20, 1) * (lens[ix] - 95)).long()
        batch = seq[ix, starts + torch.arange(222)].transpose(1, 2)
        x = batch[:, :-1]
        y = batch[:, -1, 126:]
        pred = model(x * (0.82 + 0.36 * torch.rand(20, 1, 1)))[:, 0, 126:] * 10
        loss = F.smooth_l1_loss(pred, y, beta=1.5)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        opt.step()
        sch.step()
        if (j + 1) % 500 == 0:
            print(seed, j, loss.item(), flush=True)
        if j + 1 == steps or (not extend and j == 999):
            torch.save(model.state_dict(), f"run/tcn-{j + 1 + 2600 * extend}-{seed}.pt")


@torch.no_grad()
def motion(x, step):
    def single(seed):
        m = build()
        m.load_state_dict(
            torch.load(
                f"run/tcn-{step}-{seed}.pt", weights_only=True, map_location="cpu"
            )
        )
        return m.eval()(torch.tensor(describe(x))[None])[0, 0].numpy() * 10

    t = np.mean([single(seed) for seed in SEEDS], axis=0)
    return temporal(np.clip(t + 8, 0, 30))


if __name__ == "__main__":
    import sys

    with ProcessPoolExecutor(3) as pool:
        list(pool.map(train, SEEDS, ["--extend" in sys.argv] * 3))
