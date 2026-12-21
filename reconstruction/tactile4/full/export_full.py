"""Publish the validation-selected weights and their real, synchronized RGB-D replay."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from assess import infer, models
from body_export import save
from body_fit import drive_field
from body_train import parameters
from learn import causal, session
from train_all import RUN


def export_one(row, volumes, nets, old, out):
    n = row["name"]
    m = volumes[n]
    c = parameters(n)
    ids, t, delta, _, _ = session(n)
    ii = np.searchsorted(ids, row["ids"])
    assert np.array_equal(ids[ii], row["ids"])
    pred, ctrl = infer(nets, causal(delta, t)[ii])
    # Use synchronized fields from the new full sequence, never the old depth reference.
    with np.load(Path("fields") / (n + ".npz")) as d:
        assert np.array_equal(d["ids"], ids)
        z = d["drop"][ii].astype("f")
    row["n"] = nets[0].n
    row["visible"] = np.isfinite(z).mean(1).tolist()
    if not np.isfinite(z).any(1).all():
        raise ValueError("no reliable observations " + n)
    row["material"] = c
    row["mae"] = np.nanmean(abs(pred - z), 1).tolist()
    row["dent"] = float(abs(pred - z)[z > 1].mean())
    matrix = np.concatenate([pred, z, ctrl], 1)
    np.nan_to_num(np.rint(matrix * 100), nan=-32768).astype("<i2").tofile(
        out / row["binary"]
    )
    m["nu"] = c["nu"]
    g = [np.array(m[q], dtype=float) for q in "xyz"]
    drive = drive_field(*g[:2], pred)
    for kind in ["net", "phys"]:
        save(out, row, m, kind, g, drive, c)
    row["combinedMae"] = np.nanmean(
        abs(pred + np.array(row["shift"])[:, None] - z), axis=1
    ).tolist()


if __name__ == "__main__":
    torch.set_num_threads(1)
    old = Path("../foam-pilot/body/site")
    out = Path("site/replay")
    shutil.copytree(old, out, dirs_exist_ok=True)
    meta = json.loads(Path(old / "data.json").read_text())
    vol = json.loads(Path(old / "volume.json").read_text())
    sel = json.loads(Path(RUN / "selection.json").read_text())
    nets = models(sel["selected"])
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(export_one, r, vol, nets, old, out) for r in meta["clips"]]
        for fut in jobs:
            fut.result()
    report = json.loads(Path("site/report.json").read_text())
    meta["metrics"] = {"test": report["models"][sel["selected"]]["pooled"]}
    keys = {
        "pilot04": "old",
        "refit": "materials",
        "selected": "net",
        "assisted": "combined",
    }
    comparison = {"average": {}, "detail": []}
    for k, v in keys.items():
        a = report["physics"][k]
        comparison["average"][v] = dict(a, dent=a["reaction"])
    for r in report["body"]:
        comparison["detail"].append(
            {
                "name": r["name"],
                "measured_inward": r["measured"],
                "metrics": {v: r["methods"][k] for k, v in keys.items()},
            }
        )
    meta["comparison"] = comparison
    meta["selected"] = sel["selected"]
    (out / "data.json").write_text(json.dumps(meta, allow_nan=False))
    (out / "volume.json").write_text(json.dumps(vol, allow_nan=False))
    print("Exported", sel["selected"], flush=True)
