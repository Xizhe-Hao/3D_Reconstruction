"""Secondary stress tests with unseen tip families or a held-out material."""

import argparse
from pathlib import Path

from campaign import VAL, fit, load


def regroup(original, kind):
    groups = {k: [] for k in ("train", "val", "test")}
    for samples in original.values():
        for sample in samples:
            name = sample[0]
            sponge, tip, _ = name.split("_", 2)
            xy = tuple(sample[-2][0])
            if kind == "tip":
                subset = (
                    "test"
                    if tip[0] in ("C", "D")
                    else ("val" if tip in ("B2", "A3") else "train")
                )
            else:
                subset = "test" if sponge == kind else ("val" if xy in VAL else "train")
            groups[subset].append(sample)
    return groups


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    original = load(a.root)
    assert sum(map(len, original.values())) == 60
    for kind in ["tip", "A", "B"]:
        print("hold out", kind, flush=True)
        fit(regroup(original, kind), a.dest / kind, modes=("field", "shared"))
