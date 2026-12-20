"""Run a trained model on a sensor_raw.csv alone, starting with hands off."""

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
import torch

from model import TactileNet
from train import WINDOW


@torch.no_grad()
def infer(path, checkpoint, baseline_seconds=3.0):
    model = TactileNet(checkpoint.stem)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    fixed = state["fixed"]
    model.load_state_dict(state["weights"])
    model.eval()
    history = deque(maxlen=WINDOW)
    rest, frames, forces, positions, fields = [], [], [], [], []
    last = None
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            t = int(r["host_received_ns"])
            if last is None:
                start = t
            elif t <= last:
                raise ValueError("Non-monotone timestamps")
            elif t - last > 400_000_000:
                history.clear()
            last = t
            adc = np.array(
                [float(r[f"r{i}c{j}_adc12"]) for i in range(1, 5) for j in range(1, 5)],
                "f",
            )
            if (t - start) / 1e9 < baseline_seconds:
                rest.append(adc)
                continue
            if len(rest) < 3:
                raise ValueError("Need at least 3 hands-off frames")
            delta = np.median(rest, 0) - adc
            if fixed:
                delta = delta.clip(0)
            history.append(delta)
            x = [history[0]] * (WINDOW - len(history)) + list(history)
            force, xy, drop = model(torch.from_numpy(np.stack(x))[None])
            frames.append(int(r["frame_index"]))
            forces.append(force.item())
            positions.append(
                xy[0].numpy() if force.item() > 1 and not fixed else [np.nan, np.nan]
            )
            fields.append(drop[0].numpy().reshape(45, 45))
    if not fields:
        raise ValueError("No readings after baseline")
    return {"frame": frames, "force_N": forces, "xy_mm": positions, "drop_mm": fields}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("csv", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline-seconds", type=float, default=3.0)
    a = p.parse_args()
    torch.set_num_threads(2)
    np.savez_compressed(a.output, **infer(a.csv, a.checkpoint, a.baseline_seconds))
