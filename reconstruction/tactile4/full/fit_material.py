"""Full-campaign material sweep. No test records are used to choose coefficients."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from body_fit import drive_field, grid, observe, simulate
from campaign import group
from full_data import OBS, records
from mask import footprint
from physics import amplitude
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.sparse import diags, eye, kronsum
from scipy.sparse.linalg import spsolve


def shape(xy, tip, length):
    n = 45
    line = diags(
        [-np.ones(n - 1), np.r_[1, np.full(n - 2, 2), 1], -np.ones(n - 1)], [-1, 0, 1]
    )
    a = (eye(n * n) + kronsum(line, line) * (length / 2) ** 2).tocsr()
    punch = footprint(tip, xy, 0)
    if not punch.any():
        raise ValueError(tip)
    phi = np.ones(n * n)
    free = ~punch
    phi[free] = spsolve(a[free][:, free], -a[free][:, punch] @ phi[punch])
    return phi


def fill(d, length):
    phi = shape(d["xy"], d["name"].split("_")[1], length)
    base = amplitude(d["patch"], phi)[:, None] * phi
    filled = []
    for obs, b in zip(d["patch"], base):
        dist, idx = distance_transform_edt(
            ~np.isfinite(obs.reshape(45, 45)), return_indices=True
        )
        r = (obs - b).reshape(45, 45)[tuple(idx)]
        filled.append(
            gaussian_filter(b.reshape(45, 45) + np.exp(-dist / 3) * r, 0.85).clip(
                -2, 30
            )
        )
    return np.array(filled)


def load_obs(name):
    with np.load(OBS / (name + ".npz")) as z:
        d = dict(z)
    d.update(name=name, g=grid(d["bb"], d["H"]), part=group(tuple(d["xy"])))
    return d


def estimate(name):
    d = load_obs(name)
    assert d["part"] == "train"
    errors = []
    for length in [10, 14, 18, 22, 26, 30]:
        phi = shape(d["xy"], name.split("_")[1], length)
        errors.append(
            float(
                np.nanmean(abs(d["patch"] - np.outer(amplitude(d["patch"], phi), phi)))
            )
        )
    return name, errors


def simulate_search(arg):
    name, length = arg
    path = Path("sweep") / (name + ".json")
    if path.exists():
        return json.loads(path.read_text())
    d = load_obs(name)
    assert d["part"] == "train"
    g = d["g"]
    drive = drive_field(*g[:2], fill(d, length))
    entry = {"name": name, "length": length, "measure": d["force"].tolist(), "runs": {}}
    for nu in [-0.16, -0.08, 0.0, 0.12, 0.20, 0.32]:
        for skin in [0.0, 10.0, 24.0]:
            try:
                u, R, j = simulate(*g, drive, nu, skin, steps=74, independent=True)
            except ValueError:
                continue
            a, b = observe(g, u)
            entry["runs"][f"{nu}/{skin}"] = {
                "R": R.tolist(),
                "outer": float(np.nanmean(abs(a - d["outer"]))),
                "edge": float(np.nanmean(abs(b - d["edge"]))),
                "minJ": j,
            }
    path.write_text(json.dumps(entry, allow_nan=False))
    print(name, len(entry["runs"]), flush=True)
    return entry


def fit(rows):
    # Average across sessions, so different hold counts cannot dominate.
    choices = []
    for key in sorted(set.intersection(*(set(r["runs"]) for r in rows))):
        nu, skin = map(float, key.split("/"))
        results = [r["runs"][key] for r in rows]
        R = [np.array(r["R"]) for r in results]
        labels = [np.array(r["measure"]) for r in rows]
        E = sum(np.mean(a * b) for a, b in zip(R, labels)) / sum(
            np.mean(a * a) for a in R
        )
        force = float(np.mean([np.mean(abs(E * a - b)) for a, b in zip(R, labels)]))
        outer, edge = [
            float(np.mean([r[k] for r in results])) for k in ["outer", "edge"]
        ]
        choices.append(
            {
                "nu": nu,
                "skin": skin,
                "E": E,
                "force": force,
                "outer": outer,
                "edge": edge,
                "score": outer + edge + force / 4,
            }
        )
    if not choices:
        raise RuntimeError("no stable material candidate")
    return {
        "chosen": min(choices, key=lambda a: a["score"]),
        "search": choices,
        "train": [r["name"] for r in rows],
        "length": rows[0]["length"],
    }


if __name__ == "__main__":
    Path("sweep").mkdir(exist_ok=True)
    train = [n for n, r in records().items() if r["part"] == "train"]
    assert all((OBS / (n + ".npz")).exists() for n in train)
    with ProcessPoolExecutor(16) as pool:
        score = dict(pool.map(estimate, train))
        lengths = {
            m: [10, 14, 18, 22, 26, 30][
                np.mean([v for n, v in score.items() if n[0] == m], axis=0).argmin()
            ]
            for m in "AB"
        }
        print(lengths, flush=True)
        sweep = list(pool.map(simulate_search, [(n, lengths[n[0]]) for n in train]))
    report = {m: fit([r for r in sweep if r["name"][0] == m]) for m in "AB"}
    Path("run/full_fit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print([v["chosen"] for v in report.values()], flush=True)
