"""No adaptation or measured force at inference. Aggregate by unique nominal position."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from contact_field import features, field, meta
from score import grouped

from calibrate import mae


def predict(n, c, o, fit, mode):
    out = []
    for k in ("outer", "edge"):
        if mode == "fit":
            z = fit[k].astype("f")
        else:
            g = features(n, o["xy"], o["bb"], k)[0]
            z = c["tm"] @ field(g, mode + "_" + k)
            if mode == "res":
                z += fit[k].astype("f")
        assert np.isfinite(z).all()
        out.append(z)
    return out


def surface(p, y, use):
    e = abs(p - y)
    return {
        "all": float(np.nanmean(e)),
        "loaded": float(np.nanmean(e[use])),
        "dent": float(e[y > 1].mean()),
        "active": float(e[(y > 1) & use[:, None]].mean()),
        "loaded_below": float((e[use][np.isfinite(e[use])] < 1).mean()),
    }


def whole(p, y, outer, edge, a, b, use):
    # Each 4 mm cell covers four times the area of a 2 mm cell.
    def area(v, w):
        return float(
            (np.nansum(v, dtype="d") + 4 * np.nansum(w, dtype="d"))
            / (np.isfinite(v).sum() + 4 * np.isfinite(w).sum())
        )

    err = abs(outer - a)
    inside = abs(p - y)
    return {
        "outer": mae(outer, a),
        "edge": mae(edge, b),
        "height": area(inside, err),
        "outer_loaded": mae(outer[use], a[use]),
        "edge_loaded": mae(edge[use], b[use]),
        "height_loaded": area(inside[use], err[use]),
    }


def evaluate(n):
    torch.set_num_threads(1)
    with (
        np.load("obs/" + n + ".npz") as o,
        np.load("cache/" + n + ".npz") as c,
        np.load("dense/" + n + ".npz") as d,
        np.load("learning/" + n + ".npz") as l,
        np.load("fit/" + n + ".npz") as fit,
        np.load("old/" + n + ".npz") as old,
    ):
        assert all(np.array_equal(l["ids"], q["ids"]) for q in [c, d, fit, old])
        f = l["load"]
        use = f > 1
        p = c["p"]
        y = l["y"].astype("f")
        a = d["outer"].astype("f")
        b = d["edge"].astype("f")
        assert np.isfinite(a).any(1).all() and np.isfinite(b).any(1).all()
        res = {
            "surface": surface(p, y, use),
            "adc": surface(c["baseline"].astype("f"), y, use),
        }
        for key in ("old", "fit", "direct", "res", "previous"):
            if key == "old":
                pred = [old[k].astype("f") for k in ["outer", "edge"]]
            elif key == "previous":
                pred = [
                    c["tm"] @ field(features(n, o["xy"], o["bb"], k)[0], k)
                    for k in ["outer", "edge"]
                ]
            else:
                pred = predict(n, c, o, fit, key)
            res[key] = whole(p, y, *pred, a, b, use)
            if key in ["old", "fit"]:
                sim = old if key == "old" else fit
                res[key]["force"] = mae(sim["force"][use], f[use])
                res[key]["elastic_force"] = mae(
                    sim["raw"][use] * json.loads(str(sim["parameters"]))["E"], f[use]
                )
        return res, {
            "frames": len(y),
            "loaded": int(use.sum()),
            "minJ": float(fit["minJ"]),
            "convergence": fit["convergence"].tolist()
            if "convergence" in fit
            else None,
            "images": int(d["images"]),
            "qc": d["qc"].tolist(),
        }


def select(rows):
    return min(
        ["fit", "direct", "res", "previous"],
        key=lambda k: rows[k]["outer_loaded"] + rows[k]["edge_loaded"],
    )


if __name__ == "__main__":
    info = meta()
    report = {
        k: json.loads(Path("run/" + k + ".json").read_text())
        for k in ["size", "counts", "materials"]
    }
    for part in ["val", "train", "test"]:
        names = [n for n, r in info.items() if r["part"] == part]
        with ProcessPoolExecutor(6) as pool:
            results, details = zip(*pool.map(evaluate, names))
        agg = grouped(dict(zip(names, results)), info)
        if part == "val":
            report["chosen"] = select(agg)
            Path("run/selected.json").write_text(
                json.dumps({"model": report["chosen"], "validation": agg})
            )
        report[part] = {
            "sessions": dict(zip(names, results)),
            "details": dict(zip(names, details)),
            "metrics": agg,
            "positions": len({tuple(info[n]["xy"]) for n in names}),
            "frames": sum(d["frames"] for d in details),
            "loaded": sum(d["loaded"] for d in details),
        }
        print(part, report["chosen"], agg, flush=True)
    Path("run/report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
