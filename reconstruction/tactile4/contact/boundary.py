"""Contact band supervision from training recordings exclusively."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from contact_field import SEEDS, meta, network, record


def samples(n):
    g, t, y, d, ix = record(n, "top")
    # preserve original measurements and add near-boundary rows
    halo = np.load(f"run/{n}.halo.npz")["y"]
    halo[:, d <= 1.5] = np.nan
    mask = (d <= 14) & (d > 1.5)
    halo[:, ~mask] = np.nan
    # weighted sampling keeps the expensive four-camera rows in every minibatch
    return g, np.r_[t[::4], t[ix]], np.r_[y[::4], halo], mask, len(ix)


def train(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = [samples(n) for n, m in meta().items() if m["part"] == "train"]
    g = torch.tensor(np.stack([row[0] for row in data]))
    model = network(g.size(-1))
    steps = 4400
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    counts = torch.tensor([row[-1] for row in data])
    lengths = torch.tensor([len(row[1]) - row[-1] for row in data])
    t, y = [
        torch.tensor(
            np.stack(
                [
                    np.pad(
                        col,
                        ((0, max(map(len, cols)) - len(col)), (0, 0)),
                        constant_values=np.nan,
                    )
                    for col in cols
                ]
            )
        )
        for cols in zip(*[r[1:3] for r in data])
    ]
    near = torch.tensor(
        np.stack([np.resize(np.where(row[-2])[0], 2048) for row in data])
    )
    for j in range(steps):
        a = torch.randint(len(g), (24, 1))
        b = torch.cat(
            (
                torch.randint(g.size(1), (24, 64)),
                near[a, torch.randint(2048, (24, 32))],
            ),
            1,
        )
        c = torch.cat(
            (
                (torch.rand(24, 13) * lengths[a]).long(),
                lengths[a] + (torch.rand(24, 7) * counts[a]).long(),
            ),
            1,
        )
        labels = y[a[:, :, None], c[:, :, None], b[:, None, :]]
        pred = torch.bmm(t[a, c], model(g[a, b]).transpose(1, 2))
        diff = pred - labels.nan_to_num()
        weights = labels.isfinite() * (1.0 + 0.5 * (labels > 1))
        loss = (
            torch.sqrt(0.04 + diff.square()) * weights
        ).sum() / weights.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    torch.save(model.state_dict(), f"run/band-{seed}.pt")
    print(seed, loss.item(), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(train, SEEDS))
