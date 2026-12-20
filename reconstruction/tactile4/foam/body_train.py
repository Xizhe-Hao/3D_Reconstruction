"""Whole-body supervision via projected finite differences of the same nonlinear TL-MPM."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from body_fit import drive_field, observe, rows, simulate
from learn import RUN, dataset, metrics, objective, predict


def parameters(name):
    return json.loads((RUN / "full_fit.json").read_text())[name[0]]["chosen"]


def response(d, drive, c):
    u, R, _ = simulate(*d["g"], drive, c["nu"], c["skin"], independent=True)
    a, b = observe(d["g"], u)
    return np.column_stack((a.reshape(len(a), -1), b, R * c["E"]))


def sensitivities(d):
    assert d["part"] == "train"
    c = parameters(d["name"])
    g = d["g"]
    drive = drive_field(*g[:2], d["filled"])
    # Piecewise bilinear perturbations on the 88 mm patch, plus the dent mode.
    xy = np.linspace(-1, 1, 9)
    hat = np.maximum(0, 1 - abs(xy[None, :] - np.arange(-1, 2)[:, None]))
    B = np.einsum("ij,kl->ikjl", hat, hat).reshape(9, 81)
    mask = np.outer(abs(g[1]) <= 44, abs(g[0]) <= 44)
    base = drive[:, mask]
    directions = np.zeros((len(base), 10, 81))
    directions[:, :9] = B
    directions[:, 9] = base / base.max(axis=1, keepdims=True).clip(min=1)
    proj = np.linalg.pinv(directions, rcond=0.04)
    center = response(d, drive, c)
    grads = []
    for direction in directions.transpose(1, 0, 2):
        diff = np.zeros_like(drive)
        diff[:, mask] = 0.45 * direction
        grads.append(
            (response(d, drive + diff, c) - response(d, drive - diff, c)) / 0.9
        )
    target = np.column_stack((d["outer"].reshape(len(base), -1), d["edge"], d["force"]))
    print("jacobian", d["name"], len(base), flush=True)
    return d["x"], base, proj, center, np.stack(grads, axis=1), target


def body_loss(p, ref, inverse, center, jac, target):
    vals = F.interpolate(
        p.reshape(-1, 1, 45, 45), size=9, mode="bilinear", align_corners=True
    ).flatten(1)
    coeff = torch.bmm((vals - ref)[:, None], inverse)
    estimate = center + torch.bmm(coeff, jac).squeeze(1)
    losses = F.smooth_l1_loss(estimate, target.nan_to_num(), reduction="none")

    def avg(sl):
        valid = target[:, sl].isfinite()
        return ((losses[:, sl] * valid).sum(1) / valid.sum(1).clamp_min(1)).mean()

    return (
        avg(slice(None, -29)) + 0.8 * avg(slice(-29, -1)) + 0.12 * avg(slice(-1, None))
    )


def batch_data(train):
    with ThreadPoolExecutor(3) as pool:
        info = list(pool.map(sensitivities, train))
    return tuple(
        torch.tensor(np.concatenate(t), dtype=torch.float32) for t in zip(*info)
    )


def validate_body(data, model):
    # Exact forward runs with no fitted-depth completion and no load input.
    def score(d):
        c = parameters(d["name"])
        p = predict(model, torch.tensor(d["x"]))[0].numpy()
        g = d["g"]
        u, R, _ = simulate(*g, drive_field(*g[:2], p), c["nu"], c["skin"], steps=74)
        a, b = observe(g, u)
        return [
            float(np.nanmean(abs(estimate - gt)))
            for estimate, gt in [
                (a, d["outer"]),
                (b, d["edge"]),
                (R * c["E"], d["force"]),
            ]
        ]

    return np.mean([score(d) for d in data], axis=0)


def run():
    torch.set_num_threads(2)
    from learn import Surface

    torch.manual_seed(1220)
    model = Surface(8)
    raw = rows()
    train = [r for r in raw if r["part"] == "train"]
    valbody = [r for r in raw if r["part"] == "val"]
    data, log = dataset()
    initial = json.loads((RUN / "metrics.json").read_text())
    assert json.loads(json.dumps(log)) == initial["sessions"]
    x, y, w = data["train"]
    vx, vy, _ = data["val"]
    extra = batch_data(train)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float("inf")
    history = []
    for it in range(801):
        ix = torch.multinomial(w, 48, replacement=True)
        ib = torch.randint(len(extra[0]), (24,))
        xx = x[ix].view(-1, 6, 4, 4)
        yy = y[ix].view(-1, 45, 45)
        for dim in (-1, -2):
            if torch.rand(()) < 0.5:
                xx, yy = xx.flip(dim), yy.flip(dim)
        p = model(xx)[0]
        a = objective(p, yy.flatten(1))
        aug = body_loss(model(extra[0][ib])[0], *[k[ib] for k in extra[1:]])
        loss = a + 0.28 * min(1, it / 200) * aug
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        if it % 80 == 0 and it >= 160:
            val = metrics(predict(model, vx)[0], vy)
            outer, edge, force = validate_body(valbody, model)
            score = val["mae"] + val["dent"] + outer + edge + 0.12 * force
            print(it, round(score, 3), round(float(aug.detach()), 3), flush=True)
            history.append(
                {
                    "it": it,
                    "score": score,
                    "body": float(aug.detach()),
                    "outer": outer,
                    "edge": edge,
                    "force": force,
                    "patch": val,
                }
            )
            if score < best:
                torch.save(
                    {"n": 8, "state": model.state_dict(), "val": val, "iteration": it},
                    RUN / "whole.pt",
                )
                best = score
    ck = torch.load(RUN / "whole.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(ck["state"])
    tx, ty, _ = data["test"]
    report = {
        "history": history,
        "chosen": ck["iteration"],
        "val": ck["val"],
        "test": metrics(predict(model, tx)[0], ty),
        "train_names": [r["name"] for r in train],
    }
    print(report["test"])
    (RUN / "whole.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    run()
