"""Run the frozen validation ensemble on a standalone ADC CSV after a hands-off baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from infer_surface import infer
from train_all import FAMILIES, RUN, SEEDS, load


class Ensemble(torch.nn.Module):
    def __init__(self, key):
        super().__init__()
        if key not in [*FAMILIES, "joint"]:
            raise ValueError("unknown architecture")
        self.members = torch.nn.ModuleList([load(RUN / f"{key}-{s}.pt") for s in SEEDS])
        self.n = self.members[0].n

    def forward(self, x):
        return tuple(
            torch.stack(items).mean(0) for items in zip(*(m(x) for m in self.members))
        )


def selected():
    return json.loads((RUN / "selection.json").read_text())["selected"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("adc", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--model", choices=[*FAMILIES, "joint"])
    args = p.parse_args()
    with args.adc.open(encoding="utf-8-sig") as stream:
        result = infer(Ensemble(args.model or selected()).eval(), stream)
    np.savez_compressed(args.output, **result)
