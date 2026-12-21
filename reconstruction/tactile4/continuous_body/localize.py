"""Contact centroid & tool classifier. No per-record identifiers in the input."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from contact_field import SEEDS, meta
from scipy.ndimage import uniform_filter1d
from torch import nn
from torch.nn import functional as F

TOOLS = ("A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "D1", "D2", "D3")
PADS = torch.cartesian_prod(*[(torch.arange(4) - 1.5) * 21.5] * 2).flip(-1)


def evidence(x, stroke):
    # A stationary site per recording. Integrate only the prefix, including pauses.
    def lag(a, k):
        return uniform_filter1d(a, k, axis=0, origin=(k - 1) // 2, mode="nearest")

    def prefix(a):
        return np.cumsum(a, axis=0, dtype="d") / np.arange(1, len(a) + 1)[:, None]

    z = x[:, 0].astype("d")
    v = lag(z, 3)
    d = stroke[:, None].astype("d") / 15.0
    cov = prefix(v * d) - prefix(v) * prefix(d)
    spread = np.sqrt(np.maximum(prefix(v * v) - prefix(v) ** 2, 0))
    jump = np.diff(v, axis=0, prepend=v[:1])
    steps = np.diff(d, axis=0, prepend=d[:1])
    channels = [
        v,
        lag(z, 18),
        lag(z, 100),
        lag(abs(jump), 60) * 10,
        np.maximum.accumulate(v, 0),
        np.minimum.accumulate(v, 0),
        spread,
        cov * 4,
        prefix(jump * steps) * 120,
        lag(v * d, 30),
    ]

    def normalize(a):
        return a / (np.max(abs(a), axis=1, keepdims=True) + 0.03)

    return np.stack(
        [np.arcsinh(4 * a) for a in channels] + [normalize(a) for a in channels],
        axis=-1,
    ).astype("f")


class Locator(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.register_buffer("pads", PADS)
        self.encode = nn.Sequential(
            nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(24, 24, (3 if context else 1), padding=int(context)), nn.SiLU()
        )
        self.score = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 3))
        self.tip = nn.Sequential(
            nn.Linear(51, 48), nn.SiLU(), nn.Dropout(0.18), nn.Linear(48, len(TOOLS))
        )

    def forward(self, x):
        h = self.encode(x)
        h = h + self.spatial(h.transpose(1, 2).reshape(-1, 24, 4, 4)).flatten(
            2
        ).transpose(1, 2)
        g = torch.cat((h.mean(1), h.amax(1)), 1)
        raw = self.score(torch.cat([h, g[:, None].expand(-1, 16, -1)], -1))
        w = raw[:, :, :1].softmax(1)
        mid = (w * self.pads).sum(1)
        loc = mid + 9 * (w * raw[:, :, 1:].tanh()).sum(1)
        delta = (self.pads - mid[:, None]) / 20
        moments = torch.cat([(w * delta.square()).sum(1), w.amax(1)], 1)
        return loc, self.tip(torch.cat([g, moments], 1))


def dataset(n):
    with np.load("learning/" + n + ".npz") as a, np.load("cache/" + n + ".npz") as c:
        return evidence(a["x"], c["tm"][:, 0]), a["load"] > 1


def train(arg):
    context, seed = arg
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = meta()
    names = [n for n, r in data.items() if r["part"] == "train"]
    train = [a[mask] for a, mask in (dataset(n) for n in names)]
    lens = torch.tensor(list(map(len, train)))
    x = torch.tensor(np.concatenate(train))
    y = torch.tensor([data[n]["xy"] for n in names], dtype=torch.float32)
    tip = torch.tensor([TOOLS.index(n.split("_")[1]) for n in names])
    model = Locator(context)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    steps = 2300
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    for i in range(steps):
        sess = torch.randint(len(names), (112,))
        idx = (lens.cumsum(0) - lens)[sess] + (torch.rand(112) * lens[sess]).long()
        src = x[idx].view(-1, 4, 4, 20)
        truth = y[sess].clone()
        for axis in [1, 2]:
            if torch.rand(1) < 0.5:
                src = src.flip(axis)
                truth[:, 2 - axis] *= -1
        src = src.reshape(-1, 16, 20)
        src = src * (0.75 + 0.5 * torch.rand(112, 16, 1))
        src = src * (torch.rand(112, 16, 1) > 0.055)
        loc, logits = model(src)
        loss = F.smooth_l1_loss(
            loc / 10, truth / 10, beta=0.35
        ) + 0.12 * F.cross_entropy(logits, tip[sess], label_smoothing=0.04)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i + 1 in [500, 2300]:
            torch.save(model.state_dict(), f"run/local-{context}-{seed}-{i + 1}.pt")
    print(context, seed, loss.item(), flush=True)


@torch.no_grad()
def locate(x, stroke, context, step):
    a = torch.tensor(evidence(x, stroke))

    def run(seed):
        m = Locator(context)
        m.load_state_dict(
            torch.load(
                f"run/local-{context}-{seed}-{step}.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        return m.eval()(a)

    xy, logits = [
        torch.stack(col).mean(0).numpy() for col in zip(*(run(s) for s in SEEDS))
    ]
    # Accumulate credible samples for a fixed tool and position, without peeking ahead.
    weights = 0.01 + (np.maximum(stroke, 0) / 10) ** 2

    def pool(z):
        return (
            np.cumsum(z * weights[:, None], 0, dtype="d")
            / np.cumsum(weights, dtype="d")[:, None]
        ).astype("f")

    return pool(xy).clip(-38, 38), pool(logits)


def select():
    torch.set_num_threads(1)
    data = meta()
    names = [n for n, m in data.items() if m["part"] == "val"]
    results = []
    for context in [0, 1]:
        for step in [500, 2300]:
            records = []
            for n in names:
                a = np.load("learning/" + n + ".npz")
                mask = a["load"] > 1
                xy, logits = locate(
                    a["x"], np.load("cache/" + n + ".npz")["tm"][:, 0], context, step
                )
                err = np.linalg.norm(xy[mask] - data[n]["xy"], axis=1)
                acc = (logits[mask].argmax(1) == TOOLS.index(n.split("_")[1])).mean()
                records.append((err.mean(), acc))
            loc, acc = np.mean(records, 0)
            results.append(
                {
                    "context": context,
                    "step": step,
                    "mm": loc,
                    "accuracy": acc,
                    "loss": loc + 2 * (1 - acc),
                }
            )
    print(results, flush=True)
    best = min(results, key=lambda a: a["loss"])
    Path("run/locator.json").write_text(
        json.dumps(
            {
                "variants": results,
                "chosen": best,
                "params": sum(p.numel() for p in Locator(best["context"]).parameters()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(train, [(c, s) for c in (0, 1) for s in SEEDS]))
    select()
