"""Post-selection diagnostics. No change to locked selection."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from assess import drive_field, infer, load_obs, mae, models, observe, simulate
from body_train import parameters
from learn import session
from train_all import FAMILIES, SEEDS, read


def ablate(args):
    torch.set_num_threads(1)
    name, chosen = args
    d = load_obs(name)
    g = d["g"]
    new = parameters(name)
    old = json.loads(Path("../foam-pilot/body/run/full_fit.json").read_text())[name[0]][
        "chosen"
    ]
    result = {}
    for key, net, mat in [
        ("prior", chosen, old),
        ("temporal8", "time8", new),
        ("temporal12", "time12", new),
    ]:
        p = infer(models(net), d["x"])[0]
        u, R, j = simulate(*g, drive_field(*g[:2], p), mat["nu"], mat["skin"], steps=74)
        outer, edge = observe(g, u)
        result[key] = {
            "outer": mae(outer, d["outer"]),
            "edge": mae(edge, d["edge"]),
            "reaction": mae(mat["E"] * R, d["force"]),
            "inward": float(edge[np.isfinite(d["edge"])].mean()),
            "min_j": j,
        }
    return name, result


def finish():
    site = Path("site")
    r = json.loads(Path(site / "report.json").read_text())
    sel = r["selection"]["selected"]
    traces = json.loads(Path(site / "traces.json").read_text())
    target = [n for n, a in r["sessions"].items() if a["part"] == "test"]
    with ProcessPoolExecutor(7) as p:
        added = dict(p.map(ablate, [(n, sel) for n in target]))
    for body in r["body"]:
        body["methods"].update(added[body["name"]])
    for k in ["prior", "temporal8", "temporal12"]:
        r["physics"][k] = {
            metric: float(np.mean([a[k][metric] for a in added.values()]))
            for metric in ["outer", "edge", "reaction", "inward"]
        }
        print(k, r["physics"][k])
    for n, v in traces.items():
        ids, t, _, _, _ = session(n)
        v["t"] = np.round(t[np.searchsorted(ids, v["ids"])], 2).tolist()
    for n, v in r["sessions"].items():
        if v["part"] != "excluded":
            v["learn"] = len(read(n)["ids"])
    r["curves"] = {
        k: [json.loads(Path(f"run/{k}-{s}.json").read_text()) for s in SEEDS]
        for k in FAMILIES
    }
    (site / "traces.json").write_text(json.dumps(traces, allow_nan=False))
    (site / "report.json").write_text(json.dumps(r, allow_nan=False))
    with (site / "results.csv").open("w", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "model",
                "scope",
                "visible_mm",
                "loaded_mm",
                "dent_mm",
                "dent_p90_mm",
                "fraction_dent_within_1mm",
                "loaded_dent_mm",
            ]
        )
        for family, v in r["models"].items():
            for k, s in [
                ("pooled", v["pooled"]),
                ("by_position", v["by_position"]),
                *v["sessions"].items(),
            ]:
                w.writerow(
                    [
                        family,
                        k,
                        *[
                            s[j]
                            for j in [
                                "visible",
                                "loaded",
                                "dent",
                                "p90",
                                "below",
                                "active_dent",
                            ]
                        ],
                    ]
                )
    with (site / "material.csv").open("w", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "mode",
                "outer_mm",
                "edge_mm",
                "reaction_N",
                "signed_inward_mm",
                "observed_inward_mm",
            ]
        )
        for b in r["body"]:
            for k, s in b["methods"].items():
                w.writerow(
                    [
                        b["name"],
                        k,
                        s["outer"],
                        s["edge"],
                        s["reaction"],
                        s["inward"],
                        b["measured"],
                    ]
                )


if __name__ == "__main__":
    finish()
