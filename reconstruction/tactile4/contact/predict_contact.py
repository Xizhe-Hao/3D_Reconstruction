"""Batch inference for a stationary fixture using ADC only for the changing signal."""

import argparse

import numpy as np
import torch

from contact_field import complete, features, field
from motion import motion


def predict_adc(delta, material, tip, xy, bb):
    """delta = rest ADC minus measured ADC, N x 16, at nominal 6 Hz."""
    delta = np.asarray(delta, dtype="f")
    if (
        delta.ndim != 2
        or delta.shape[1] != 16
        or not len(delta)
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Expected N x 16 finite baseline-corrected ADC deltas")
    if material not in ("A", "B") or tip not in (
        "A1",
        "A2",
        "B1",
        "B2",
        "B3",
        "B4",
        "D1",
        "D2",
        "D3",
    ):
        raise ValueError("Expected a known flat tool and foam A or B")
    if (
        np.shape(xy) != (2,)
        or np.shape(bb) != (4,)
        or not np.isfinite(np.r_[xy, bb]).all()
    ):
        raise ValueError("Invalid location or static bounds")
    if not (bb[0] < xy[0] < bb[1] and bb[2] < xy[1] < bb[3]):
        raise ValueError("Position is outside the block")
    m = motion(np.arcsinh(delta[:, None] / 500), 6100)
    result = {}
    for kind in ("top", "outer", "edge"):
        geo, d = features(material + "_" + tip, xy, bb, kind)
        p = m @ field(geo, kind)
        if kind == "top":
            if not np.any(d <= 0):
                raise ValueError("Contact misses the sensor")
            p = complete(p, d, m, material)
        result[kind] = p
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="NPZ containing delta, xy and bb")
    parser.add_argument("output")
    parser.add_argument("--material", required=True)
    parser.add_argument("--tip", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.input) as data:
        out = predict_adc(
            data["delta"], args.material, args.tip, data["xy"], data["bb"]
        )
    np.savez(args.output, **out)
