"""Causal surface-only regression, with whole-position splits and no load or pose input."""

import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from campaign import causal, group, positions, signals
from mask import footprint, measured
from torch import nn

from prepare import MAP, OUT, ROOT

RUN = Path("run")


def session(name):
    return signals(ROOT / "signals" / (name + ".zip"))


def fields(name, xy):
    # Recheck camera timing for legacy keyframes. Only store cells with multiple views.
    frames = measured(MAP / (name + ".npz"), name, xy)
    if not frames:
        return {}
    with zipfile.ZipFile(ROOT / "samples" / (name + ".zip")) as z:
        allowed = set(frames)
        for path in (p for p in z.namelist() if p.endswith("/frames.csv")):
            rows = csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig")))
            allowed.intersection_update(
                int(r["capture_sequence_index"])
                for r in rows
                if abs(float(r["dt_ms"])) <= 40
            )
    frames = {i: v for i, v in frames.items() if i in allowed}
    f = OUT / (name + ".npz")
    if f.exists():
        with np.load(f) as data:
            frames.update(
                {
                    int(i): a
                    for i, a in zip(data["ids"], data["drop"])
                    if np.isfinite(a).mean() > 0.25
                }
            )
    return frames


def dataset():
    rows = {k: [] for k in ("train", "val", "test")}
    log = {}
    for name, xy in positions(ROOT / "README.md").items():
        frames = fields(name, xy)
        if not frames:
            continue
        ids, t, delta, _, _ = session(name)
        x = causal(delta, t)
        ix = [i for i, k in enumerate(ids) if k in frames]
        target = np.stack([frames[ids[i]] for i in ix])
        target[:, footprint(name.split("_")[1], xy)] = np.nan
        part = group(xy)
        log[name] = {
            "part": part,
            "xy": xy,
            "n": len(ix),
            "expanded": (OUT / (name + ".npz")).exists(),
        }
        rows[part].append((x[ix], target, np.full(len(ix), len(ix) ** -0.65)))
    return {
        s: tuple(
            torch.as_tensor(np.concatenate(b), dtype=torch.float32) for b in zip(*a)
        )
        for s, a in rows.items()
    }, log


class Surface(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(38, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, 1, 1)
        )

    def forward(self, x):
        z = x.reshape(-1, 6, 4, 4)
        z = torch.cat([z, self.encoder(z)], 1)
        z = F.interpolate(z, size=self.n, mode="bilinear", align_corners=False)
        ctrl = F.softplus(self.head(z) - 1.5) * 3
        field = F.interpolate(
            ctrl, size=45, mode="bicubic", align_corners=False
        ).clamp_min(0)
        return field.flatten(1), ctrl.flatten(1)


def objective(pred, y):
    mask = y.isfinite()
    ref = y.nan_to_num()
    w = mask * (1 + 3 * (ref > 1))
    data = (F.smooth_l1_loss(pred, ref, reduction="none") * w).sum(1) / w.sum(
        1
    ).clamp_min(1)
    a = pred.view(-1, 45, 45)
    return data.mean() + 0.08 * sum(a.diff(n=2, dim=i).abs().mean() for i in (1, 2))


@torch.no_grad()
def metrics(p, y):
    err = (p - y).abs()
    dent = err[y > 1]
    return {
        "mae": float(err.nanmean()),
        "dent": float(dent.mean()),
        "p90": float(torch.quantile(dent, 0.9)),
        "coverage": float(y.isfinite().float().mean()),
        "frames": len(y),
    }


@torch.no_grad()
def predict(model, x):
    return tuple(torch.cat(a) for a in zip(*(model(batch) for batch in x.split(128))))


def train(data, n):
    torch.manual_seed(1220)
    model = Surface(n)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    x, y, w = data["train"]
    score = float("inf")
    for iteration in range(801):
        idx = torch.multinomial(w, 48, replacement=True)
        a = x[idx].view(-1, 6, 4, 4)
        b = y[idx].view(-1, 45, 45)
        for j in (-1, -2):
            if torch.rand(()) < 0.5:
                a, b = a.flip(j), b.flip(j)
        opt.zero_grad()
        loss = objective(model(a)[0], b.flatten(1))
        loss.backward()
        opt.step()
        if iteration % 40 == 0:
            vx, vy, _ = data["val"]
            m = metrics(predict(model, vx)[0], vy)
            val = m["mae"] + m["dent"]
            if val < score:
                score = val
                torch.save(
                    {
                        "n": n,
                        "state": model.state_dict(),
                        "iteration": iteration,
                        "val": m,
                    },
                    RUN / f"surface{n}.pt",
                )
    return score


def load(n):
    ck = torch.load(RUN / f"surface{n}.pt", map_location="cpu", weights_only=True)
    model = Surface(n)
    model.load_state_dict(ck["state"])
    return model.eval(), ck


if __name__ == "__main__":
    torch.set_num_threads(2)
    RUN.mkdir(exist_ok=True)
    data, log = dataset()
    print({k: len(a[0]) for k, a in data.items()}, flush=True)
    scores = {}
    for n in [4, 8, 12]:
        scores[n] = train(data, n)
        print(n, scores[n], flush=True)
    winner = min(scores, key=scores.get)
    tx, ty, _ = data["test"]
    results = {}
    for n in scores:
        model, ck = load(n)
        results[n] = {
            "val": ck["val"],
            "iteration": ck["iteration"],
            "test": metrics(predict(model, tx)[0], ty),
        }
    report = {
        "chosen": winner,
        "runs": results,
        "zero": metrics(torch.zeros_like(ty), ty),
        "sessions": log,
    }
    (RUN / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(winner, results, flush=True)
