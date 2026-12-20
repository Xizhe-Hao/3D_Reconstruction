"""Run just the surface head on a raw ADC CSV."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from campaign import causal

from learn import RUN, load, predict


def infer(model, stream):
    rows = list(csv.DictReader(stream))
    frames = np.array([int(row["frame_index"]) for row in rows])
    ts = np.array([int(row["host_received_ns"]) for row in rows])
    if len(rows) < 4 or np.any(np.diff(ts) <= 0) or np.any(np.diff(frames) <= 0):
        raise ValueError("Need increasing timestamps and frame indices")
    t = (ts - ts[0]) / 1.0e9
    adc = np.array(
        [
            [float(row[f"r{i}c{j}_adc12"]) for i in range(1, 5) for j in range(1, 5)]
            for row in rows
        ],
        np.float32,
    )
    if not np.isfinite(adc).all() or np.any((adc < 0) | (adc > 4095)):
        raise ValueError("Invalid ADC values")
    if (t < 3).sum() < 3 or t[-1] < 3:
        raise ValueError("Start with three seconds hands off")
    x = np.median(adc[t < 3], axis=0) - adc
    inp = torch.from_numpy(causal(x, t)[t >= 3])
    field, ctrl = predict(model, inp)
    return {
        "frame": frames[t >= 3],
        "time_s": t[t >= 3],
        "drop_mm": field.numpy().reshape(-1, 45, 45),
        "control_mm": ctrl.numpy().reshape(-1, model.n, model.n),
    }


def load_checkpoint(path):
    from learn import Surface

    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = Surface(ck["n"])
    net.load_state_dict(ck["state"])
    return net.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--checkpoint", type=Path, help="Explicit surface weights, e.g. run/whole.pt"
    )
    args = p.parse_args()
    if args.checkpoint:
        m = load_checkpoint(args.checkpoint)
    else:
        m, _ = load(json.loads((RUN / "metrics.json").read_text())["chosen"])
    with args.source.open(encoding="utf-8-sig") as f:
        np.savez_compressed(args.out, **infer(m, f))
