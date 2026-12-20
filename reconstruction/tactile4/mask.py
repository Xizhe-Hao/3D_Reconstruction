"""Mask likely punch surfaces and isolate multi-view observations."""

import json

import numpy as np


def footprint(tip, xy, margin=5.0):
    y, x = (np.indices((45, 45)) * 2 - 44).reshape(2, -1)
    x = x - xy[0]
    y = y - xy[1]
    if tip in ("A1", "A2"):
        a, b = (17.5, 5.0) if tip == "A1" else (9.35, 9.35)
        return (abs(x) <= a + margin) & (abs(y) <= b + margin)
    if tip.startswith("D"):
        sep = {"D1": 21.5, "D2": 43.0, "D3": 64.5}[tip]
        return np.hypot(abs(x) - 0.5 * sep, y) <= 7.5 + margin
    radius = {
        "A3": 28.4 / np.sqrt(3),
        "B1": 7.5,
        "B2": 10.55,
        "B3": 15.0,
        "B4": 22.5,
        "C1": 10.55,
    }[tip]
    return np.hypot(x, y) <= radius + margin


def measured(path, name, xy):
    with np.load(path) as d:
        stat = json.loads(str(d["stats"]))
        if (
            stat["count"] < 2
            or stat["median_error"] > 2
            or stat["rest_mae"] > 0.75
            or stat["multi"] < 0.35
        ):
            return {}
        z = d["drop"].copy()
        bits = d["source"]
        z[(bits & (bits - 1)) == 0] = np.nan
        z[3:, footprint(name.split("_")[1], xy)] = np.nan
        return {
            int(k): a for k, a in zip(d["frame"], z) if np.isfinite(a).mean() > 0.25
        }
