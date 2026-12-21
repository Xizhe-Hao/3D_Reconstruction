"""Aggregate paired runs by position and pack *only* the test predictions."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from contact_field import meta
from score import grouped

from localize import TOOLS

MODES = ("known", "posed", "blind")


def pack(arg):
    n, mode = arg
    assert meta()[n]["part"] == "test"
    with (
        np.load(f"{mode}/{n}.npz") as s,
        np.load(f"mpm/{n}-{mode}.npz") as e,
        np.load(f"learning/{n}.npz") as a,
        np.load(f"dense/{n}.npz") as d,
    ):
        assert np.array_equal(s["ids"], a["ids"]) and np.array_equal(a["ids"], d["ids"])
        fields = ["outer", "edge"]
        if mode != "known":
            fields += ["p", "disp"]
        layout = {}
        with gzip.open(f"site/{n}.{mode}.motion", "wb", compresslevel=3) as out:
            for key in fields:
                v = s[key]
                assert np.isfinite(v).all()
                layout[key] = [out.tell() // 2, v[0].size, 50]
                out.write(
                    np.rint(v.astype("f") * 50)
                    .clip(-32767, 32767)
                    .astype("<i2")
                    .tobytes()
                )

        def values(v):
            return np.round(v.astype(float), 4).tolist()

        def err(k):
            return values(np.nanmean(abs(s[k].astype("f") - d[k].astype("f")), axis=1))

        return {
            "xy": values(s["xy"]),
            "tool": s["tip"].tolist(),
            "error": values(np.nanmean(abs(s["p"] - a["y"].astype("f")), axis=1)),
            "max": values(s["p"].max(1)),
            "outer": err("outer"),
            "edge": err("edge"),
            "geom": values(e["geo"][:, 0]),
            "reaction": values(s["force"]),
            "index": layout,
        }


def report():
    m = meta()
    summary = {
        "tools": TOOLS,
        "locator": json.loads(Path("run/locator.json").read_text()),
        "cases": {},
    }
    for split in ["train", "val", "test"]:
        names = [n for n, a in m.items() if a["part"] == split]
        rows = {}
        for n in names:
            rows[n] = {}
            for k in MODES:
                with np.load(f"mpm/{n}-{k}.npz") as r:
                    rows[n][k] = json.loads(str(r["metrics"]))
        summary[split] = grouped(rows, m)
        print(split, flush=True)
        for k, r in summary[split].items():
            print(k, {q: round(v, 3) for q, v in r.items()}, flush=True)
        if split == "test":
            summary["cases"] = rows
        Path(f"run/{split}_comparison.json").write_text(
            json.dumps(rows, allow_nan=False, indent=2)
        )
    Path("run/comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    jobs = [(n, k) for n in summary["cases"] for k in MODES]
    with ProcessPoolExecutor(5) as pool:
        summary["replay"] = {n: {} for n in summary["cases"]}
        for (n, k), record in zip(jobs, pool.map(pack, jobs)):
            summary["replay"][n][k] = record
    Path("site/comparison.json").write_text(
        json.dumps(summary, separators=(",", ":"), allow_nan=False)
    )


if __name__ == "__main__":
    report()
