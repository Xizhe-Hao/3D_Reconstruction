"""Write one offline HTML replay, with no external dependencies."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np


def encode(a):
    # 0.05 mm display quantization. Scores use unquantized predictions.
    b = np.where(np.isfinite(a), np.clip(np.rint(a * 20), -32767, 32767), -32768)
    return base64.b64encode(b.astype("<i2").tobytes()).decode()


def vector(x):
    return [round(float(v), 3) if np.isfinite(v) else None for v in x]


def export(root, run, html):
    report = json.loads((run / "metrics.json").read_text())
    models = {k: dict(np.load(run / (k + ".npz"))) for k in report["models"]}
    clips, start = [], 0
    for name in report["groups"]["test"]:
        with np.load(root / (name + ".npz")) as c:
            sl = slice(start, start + len(c["time"]))
            out = {}
            for k, m in models.items():
                valid = np.isfinite(c["drop"])
                err = np.abs(c["drop"] - m["drop"][sl])
                mae = np.nansum(err, axis=1) / valid.sum(1).clip(1)
                out[k] = {
                    "z": encode(m["drop"][sl]),
                    "force": vector(m["force"][sl]),
                    "xy": m["xy"][sl].tolist(),
                    "mae": vector(np.where(valid.any(1), mae, np.nan)),
                }
            clips.append(
                {
                    "name": name,
                    "t": vector(c["time"]),
                    "tac": c["tactile"].round().astype(int).tolist(),
                    "force": vector(c["force"]),
                    "xy": c["xy"].tolist(),
                    "z": encode(c["drop"]),
                    "out": out,
                }
            )
            start = sl.stop
    data = json.dumps(
        {"report": report, "clips": clips},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    html.write_text(
        Path(__file__).with_name("viewer.html").read_text().replace("__PAYLOAD__", data)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "run", "html"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    export(a.root, a.run, a.html)
