"""Apply the campaign checkpoint to a recording with no camera or force input."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from campaign import Spatial, causal


@torch.no_grad()
def predict(checkpoint, stream):
    info = json.loads((checkpoint.parent / "summary.json").read_text())
    mode = checkpoint.stem
    if not info.get("surface_sessions", {}).get("train") or mode not in info["models"]:
        raise ValueError("A checkpoint trained with surface supervision is required")
    net = Spatial(mode)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    net.eval()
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
    force, sink, pos, surface = [
        torch.cat(v).numpy() for v in zip(*(net(xx, True) for xx in inp.split(256)))
    ]
    pos[force <= 1] = np.nan
    return dict(
        frame=frames[t >= 3],
        time_s=t[t >= 3],
        force_N=force,
        xy_mm=pos,
        sink_mm=sink,
        drop_mm=surface.reshape(-1, 45, 45),
        axis_mm=np.arange(-44, 45, 2),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    with a.csv.open(encoding="utf-8-sig", newline="") as stream:
        np.savez_compressed(a.out, **predict(a.checkpoint, stream))
