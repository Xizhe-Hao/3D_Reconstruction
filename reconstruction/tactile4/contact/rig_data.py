import csv
import io
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def timeline(n):
    with zipfile.ZipFile(Path(os.environ["RAW"]) / "signals" / (n + ".zip")) as z:
        rows = list(
            csv.DictReader(
                io.StringIO(
                    z.read(n + "/force_alignment/force_labels.csv").decode("utf-8-sig")
                )
            )
        )
    tr = {int(r["frame_index"]): float(r["travel_mm"] or "nan") for r in rows}
    a = np.load(f"learning/{n}.npz")
    t = np.array([tr.get(k, np.nan) for k in a["ids"]])
    np.save(f"run/{n}.npy", t)
    return n, len(t), int(np.isfinite(t).sum())


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as p:
        for row in p.map(
            timeline,
            [
                n
                for n, m in json.loads(Path("quality.json").read_text()).items()
                if m["part"] != "excluded"
            ],
        ):
            print(*row)
