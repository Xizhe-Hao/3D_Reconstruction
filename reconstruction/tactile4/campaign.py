"""Force, load centre and displacement benchmarks with coordinate-disjoint sessions."""

import argparse
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mask import measured
from model import GRID, PADS

# Fixed before training. Keep repeats and both materials together.
TEST = {(0.0, 0.0), (21.5, -10.75), (-16.5, 3.5), (1.5, 17.0), (10.75, 32.25)}
VAL = {(-21.5, 21.5), (5.5, -12.5), (-7.0, -20.5)}


def positions(path):
    out = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("| "):
            continue
        cells = [x.strip(" `") for x in line.split("|")[1:]]
        if len(cells) < 6 or cells[1] not in ("A", "B") or cells[3] == "pilot":
            continue
        x, y = map(float, cells[4].split(","))
        out[cells[0]] = (x, y)
    return out


def group(xy):
    return "test" if xy in TEST else "val" if xy in VAL else "train"


def signals(path):
    with zipfile.ZipFile(path) as z:

        def rows(fname):
            text = z.read(path.stem + "/" + fname).decode("utf-8-sig")
            data = list(csv.DictReader(io.StringIO(text)))
            by_id = {int(r["frame_index"]): r for r in data}
            if len(by_id) != len(data):
                raise ValueError("Duplicate frame")
            return by_id

        adc = rows("sensor_raw.csv")
        labels = rows("force_alignment/force_labels.csv")
    ids = np.array(sorted(adc))
    t = np.array([int(adc[i]["host_received_ns"]) for i in ids])
    t = (t - t[0]) * 1e-9
    if np.any(np.diff(t) <= 0):
        raise ValueError("Timestamp regression")
    pads = np.array(
        [
            [float(adc[i][f"r{r}c{c}_adc12"]) for r in range(1, 5) for c in range(1, 5)]
            for i in ids
        ],
        np.float32,
    )

    def label(name):
        return np.array(
            [float(labels.get(i, {}).get(name) or "nan") for i in ids], np.float32
        )

    force, sink = label("load_N"), label("sink_mm")
    if np.any(force[t < 3] > 1):
        raise ValueError("Initial reference loaded")
    delta = np.median(pads[t < 3], 0) - pads
    return ids, t, delta, force, sink


def causal(delta, t):
    """Six causal channels, resampled by counting frames at the nominal 6 Hz."""
    start = np.maximum.accumulate(
        np.where(np.diff(t, prepend=t[0]) > 0.4, np.arange(len(t)), 0)
    )

    def history(n):
        idx = np.arange(len(t))[:, None] + np.arange(1 - n, 1)
        return delta[np.maximum(idx, start[:, None])]

    recent = history(4)
    long = history(24)
    x = (
        np.stack(
            [
                delta,
                recent.mean(1),
                long.mean(1),
                long.max(1),
                delta - recent.mean(1),
                recent.mean(1) - long.mean(1),
            ],
            1,
        )
        / 500.0
    )
    return np.arcsinh(x).astype("f")


class Spatial(nn.Module):
    """Pressure shares and local influence widths. Only the 16 readings are inputs."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        c = 1 if mode == "frame" else 6
        self.register_buffer("pads", PADS)
        self.register_buffer("axis", GRID[:45, 0])
        if mode == "shared":
            # Pointwise pad features have no pad ID. The sum and maximum ignore pad order.
            self.encoder = nn.Sequential(
                nn.Linear(c, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU()
            )
            self.global_head = nn.Sequential(
                nn.Linear(64 + 16 * c, 64),
                nn.SiLU(),
                nn.Linear(64, 32),
                nn.SiLU(),
                nn.Linear(32, 2),
            )
            self.influence = nn.Sequential(
                nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3)
            )
        elif mode == "dense":
            self.dense = nn.Sequential(
                nn.Linear(16 * c, 96),
                nn.SiLU(),
                nn.Linear(96, 64),
                nn.SiLU(),
                nn.Linear(64, 4 + 225),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(c, 24, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(24, 32, 3, padding=1),
                nn.SiLU(),
            )
            self.local = nn.Conv2d(32, 6, 1)
            self.head = nn.Sequential(
                nn.Linear(64 + 2 * c, 64), nn.SiLU(), nn.Linear(64, 2)
            )

    def forward(self, x, maps=False):
        if self.mode == "shared":
            h = self.encoder(x.transpose(1, 2))
            features = torch.cat([h.mean(1), h.amax(1), x.sort(2).values.flatten(1)], 1)
            f, s = nn.functional.softplus(self.global_head(features)).unbind(1)
            adjustment = self.influence(
                torch.cat([h, h.mean(1, keepdim=True).expand_as(h)], 2)
            )
            prior = (x[:, 1] - 0.03).clamp_min(0) + 0.001
            w = (prior.log() + adjustment[:, :, 0].tanh() * 1.5).softmax(1)
            xy = w @ self.pads
            drop = None
            if maps:
                centers = 0.7 * self.pads + 0.3 * xy[:, None, :]
                widths = 4.0 + 23 * adjustment[:, :, 1].sigmoid()
                d = (self.axis[None, None, :, None] - centers[:, :, None, :]) / widths[
                    :, :, None, None
                ]
                kx, ky = (-0.5 * d.square()).exp().unbind(-1)
                amp = 6 * s[:, None] * w * (0.5 + 3 * adjustment[:, :, 2].sigmoid())
                if maps == "parameters":
                    return torch.cat(
                        [
                            centers,
                            widths[:, :, None].expand(-1, -1, 2),
                            amp[:, :, None],
                        ],
                        2,
                    )
                drop = ky.transpose(1, 2).bmm(kx * amp[:, :, None]).flatten(1)
            return f * 10, s * 6, xy, drop
        if self.mode == "dense":
            z = self.dense(x.flatten(1))
            f, s = nn.functional.softplus(z[:, :2]).unbind(1)
            xy = z[:, 2:4] * 30
            drop = None
            if maps:
                if maps == "parameters":
                    return z[:, 4:] * 5.0
                drop = (
                    nn.functional.interpolate(
                        z[:, 4:].view(-1, 1, 15, 15),
                        size=(45, 45),
                        mode="bilinear",
                        align_corners=True,
                    ).flatten(1)
                    * 5
                )
            return f * 10, s * 6, xy, drop
        if self.mode == "frame":
            x = x[:, :1]
        features = self.conv(x.reshape(len(x), -1, 4, 4))
        flat = features.flatten(2)
        pooled = torch.cat([a for v in [flat, x] for a in [v.mean(2), v.amax(2)]], 1)
        f, s = nn.functional.softplus(self.head(pooled)).unbind(1)
        p = self.local(features).flatten(2).transpose(1, 2)
        prior = (x[:, 0] - 0.04).clamp_min(0) + 0.004
        w = (prior.log() + p[:, :, 0].tanh() * 1.6).softmax(1)
        centers = self.pads + 10.75 * p[:, :, 1:3].tanh()
        xy = (centers * w[:, :, None]).sum(1)
        drop = None
        if maps:
            widths = 4 + 23 * p[:, :, 3:5].sigmoid()
            d = (self.axis[None, None, :, None] - centers[:, :, None, :]) / widths[
                :, :, None, :
            ]
            kx, ky = (-0.5 * d.square()).exp().unbind(-1)
            amp = 6 * s[:, None] * w * (0.5 + 3 * p[:, :, 5].sigmoid())
            if maps == "parameters":
                return torch.cat([centers, widths, amp[:, :, None]], 2)
            drop = ky.transpose(1, 2).bmm(kx * amp[:, :, None]).flatten(1)
        return f * 10, s * 6, xy, drop


def load(root, surface=None):
    xy = positions(root / "README.md")
    groups = {k: [] for k in ("train", "val", "test")}
    for name, target in xy.items():
        path = root / "signals" / (name + ".zip")
        if not path.exists():
            continue
        ids, t, d, f, s = signals(path)
        match = {}
        if surface and (surface / (name + ".npz")).is_file():
            match = measured(surface / (name + ".npz"), name, target)
        data = (
            name,
            ids,
            t,
            d,
            causal(d, t),
            f,
            s,
            np.tile(np.array(target, "f"), (len(ids), 1)),
            match,
        )
        groups[group(target)].append(data)
    return groups


def tensors(samples):
    def stack(i):
        return torch.from_numpy(np.concatenate([a[i] for a in samples]))

    x, f, s, xy = [stack(i) for i in (4, 5, 6, 7)]
    valid = torch.isfinite(f)
    inds = torch.where(valid)[0]
    chosen = []
    maps = []
    start = 0
    for _, ids, *_, match in samples:
        for i, k in enumerate(ids):
            if k in match and np.isfinite(match[k]).any():
                chosen.append(start + i)
                maps.append(match[k])
        start += len(ids)
    return (
        x,
        f,
        s,
        xy,
        inds,
        torch.tensor(chosen, dtype=torch.long),
        torch.tensor(np.array(maps), dtype=torch.float32),
    )


def measures(model, data):
    x, f, s, xy, idx, fi, maps = data
    with torch.no_grad():
        fp, sp, loc = [
            torch.cat(z) for z in zip(*(model(batch)[:3] for batch in x.split(512)))
        ]
        mask = (f > 1) & torch.isfinite(f)

        def mae(a):
            return float(a.abs().nanmean())

        res = {
            "force_N": mae(fp[idx] - f[idx]),
            "loaded_N": mae(fp[mask] - f[mask]),
            "xy_mm": mae((loc[mask] - xy[mask]).norm(dim=1)),
            "sink_mm": mae(sp[mask] - s[mask]),
            "loaded_frames": int(mask.sum()),
            "labeled_frames": len(idx),
        }
        if len(fi):
            z = model(x[fi], True)[3]
            err = (z - maps).abs()
            dent = maps > 1
            if dent.any():
                res.update(
                    observed_mm=mae(err),
                    dent_mm=mae(err[dent]),
                    p90_mm=float(err[dent].quantile(0.9)),
                    map_frames=len(fi),
                )
        return res, (fp, sp, loc)


def fit(groups, dest, steps=1200, modes=("dense", "frame", "field", "shared")):
    torch.set_num_threads(2)
    dest.mkdir(parents=True, exist_ok=True)
    train, val, test = [tensors(groups[k]) for k in ["train", "val", "test"]]
    x, f, s, xy, idx, fi, maps = train
    report = {"groups": {k: [a[0] for a in v] for k, v in groups.items()}, "models": {}}
    report["surface_sessions"] = {
        k: [a[0] for a in v if a[-1]] for k, v in groups.items()
    }
    print({k: len(v) for k, v in groups.items()}, len(fi), flush=True)
    for mode in modes:
        torch.manual_seed(21)
        gen = torch.Generator().manual_seed(734)
        net = Spatial(mode)
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        best = float("inf")
        for step in range(1, steps + 1):
            j = idx[torch.randint(len(idx), (160,), generator=gen)]
            fp, sp, loc, _ = net(x[j])
            pos = f[j] > 1
            error = (fp - f[j]).abs()
            loss = (
                (error * (1 + pos.float())).mean() / 5
                + (sp - s[j]).abs().nanmean() / 3
                + ((loc - xy[j]).abs().sum(1) * pos).mean() / 10
            )
            if len(fi):
                q = torch.randint(len(fi), (32,), generator=gen)
                truth = maps[q]
                pred = net(x[fi[q]], True)[3]
                w = torch.isfinite(truth).float() * (1 + 6 * (truth > 1))
                loss += (
                    (truth.nan_to_num() - pred).abs() * w
                ).sum() / w.sum().clamp_min(1)
                loss += 0.2 * sum(
                    pred.reshape(-1, 45, 45).diff(n=2, dim=k).square().mean()
                    for k in [1, 2]
                )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sch.step()
            if step % 200 == 0 or step == steps:
                v, _ = measures(net, val)
                objective = (
                    v["loaded_N"] / 5
                    + v["sink_mm"] / 3
                    + v["xy_mm"] / 10
                    + v.get("dent_mm", 0.0)
                )
                if objective < best:
                    best = objective
                    chosen = step
                    torch.save(net.state_dict(), dest / (mode + ".pt"))
        net.load_state_dict(torch.load(dest / (mode + ".pt"), weights_only=True))
        metrics, (fp, sp, loc) = measures(net, test)
        metrics.update(val_score=best, step=chosen)
        report["models"][mode] = metrics
        np.savez_compressed(
            dest / (mode + ".npz"), force=fp.numpy(), sink=sp.numpy(), xy=loc.numpy()
        )
        print(mode, metrics, flush=True)
    report["selected"] = min(
        report["models"], key=lambda k: report["models"][k]["val_score"]
    )
    (dest / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--surface", type=Path)
    p.add_argument("--steps", type=int, default=1200)
    a = p.parse_args()
    fit(load(a.root, a.surface), a.dest, a.steps)
