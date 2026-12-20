"""Replay the new weights with independent normal-only and measured-load-assisted drives."""

import json
from pathlib import Path

import numpy as np
import torch

from body_eval import models
from body_fit import drive_field, simulate
from body_train import parameters
from learn import causal, predict, session


def save(root, info, m, kind, g, drive, c):
    combine = kind == "phys"
    load = np.maximum(0, np.asarray(info["force"])) / c["E"] if combine else None
    steps = 36 if info["files"] else 74
    u, R, J = simulate(*g, drive, c["nu"], c["skin"], steps=steps, loads=load)
    center = (np.argmin(abs(g[1])), np.argmin(abs(g[0])))
    shift = -u[:, -1, center[0], center[1], 2] - drive[:, center[0], center[1]]
    info["combined" if combine else "reaction"] = np.round(c["E"] * R, 4).tolist()
    if combine:
        info["shift"] = np.round(shift, 4).tolist()
    shell = np.ones(u.shape[1:4], bool)
    shell[1:-1, 1:-1, 1:-1] = False
    if abs(u).max() > 90:
        raise ValueError("divergent")
    (u * 100).round().astype("<i2").tofile(root / m[kind]["grid"])
    (u[:, shell, :] * 100).round().astype("<i2").tofile(root / m[kind]["file"])
    m[kind]["minJ"] = J
    m[kind]["side"] = float(abs(u[:, :, [0, -1], :, 1]).max())
    print(
        info["name"],
        kind,
        "J",
        round(J, 3),
        "force residual",
        round(float(np.mean(abs(c["E"] * R - info["force"]))), 3),
        "shift",
        np.round([shift.min(), shift.max()], 2),
        flush=True,
    )


def export():
    torch.set_num_threads(2)
    _, model = models()
    old = Path("../site")
    out = Path("site")
    meta = json.loads((old / "data.json").read_text())
    volumes = json.loads((old / "volume.json").read_text())
    for row in meta["clips"]:
        name = row["name"]
        c = parameters(name)
        ids, t, delta, _, _ = session(name)
        ix = np.searchsorted(ids, row["ids"])
        assert np.array_equal(ids[ix], row["ids"])
        field, ctrl = predict(model, torch.tensor(causal(delta, t)[ix]))
        field = np.round(field.numpy() * 100) / 100
        raw = np.fromfile(old / row["binary"], "<i2").reshape(len(ix), -1)
        obs = raw[:, 2025:4050].astype(float)
        obs[obs == -32768] = np.nan
        obs /= 100
        row["mae"] = np.nanmean(abs(field - obs), axis=1).tolist()
        row["dent"] = float(np.mean(abs(field - obs)[obs > 1]))
        row["material"] = c
        for k in ("mode", "sim", "area", "depth"):
            row.pop(k, None)
        raw[:, :2025] = np.rint(100 * field)
        raw[:, 4050:] = np.rint(100 * ctrl.numpy())
        raw.tofile(out / row["binary"])
        m = volumes[name]
        m["nu"] = c["nu"]
        g = [np.array(m[q], dtype=float) for q in "xyz"]
        drive = drive_field(*g[:2], field)
        for kind in ["net", "phys"]:
            save(out, row, m, kind, g, drive, c)
        combined = field + np.asarray(row["shift"])[:, None]
        row["combinedMae"] = np.nanmean(abs(combined - obs), axis=1).tolist()
    meta["metrics"] = json.loads(Path("run/whole.json").read_text())
    meta["comparison"] = json.loads(Path("run/body_eval.json").read_text())
    (out / "data.json").write_text(json.dumps(meta, allow_nan=False))
    (out / "volume.json").write_text(json.dumps(volumes, allow_nan=False))


if __name__ == "__main__":
    export()
