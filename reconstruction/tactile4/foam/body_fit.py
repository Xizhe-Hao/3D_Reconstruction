"""Calibrate an effective whole-block stiffness with the actual nonlinear MPM."""

import ctypes
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from body_data import ALONG, GX, GY, OUTDIR, group
from expand import axis
from physics import amplitude, mode


def simulate(x, y, z, drive, nu, skin, steps=74, loads=None, independent=False):
    lib = ctypes.CDLL(str(Path("run/full.so").resolve()))
    buf = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
    i = ctypes.c_int
    f = ctypes.c_double
    lib.full_solve.argtypes = [
        i,
        i,
        i,
        buf,
        buf,
        buf,
        i,
        buf,
        buf,
        f,
        i,
        f,
        buf,
        buf,
        i,
    ]
    lib.full_solve.restype = f
    nt = len(drive)
    if not (
        -0.4 <= nu < 0.45
        and skin >= 0
        and nt > 0
        and drive.shape[1:] == (len(y), len(x))
        and np.isfinite(drive).all()
    ):
        raise ValueError("invalid drive")
    out = np.empty((nt, len(z), len(y), len(x), 3))
    R = np.zeros(nt)
    applied = np.zeros(nt) if loads is None else np.ascontiguousarray(loads, dtype="d")
    if applied.shape != (nt,) or not np.isfinite(applied).all():
        raise ValueError("invalid force")
    jac = lib.full_solve(
        len(x),
        len(y),
        len(z),
        x,
        y,
        z,
        nt,
        np.ascontiguousarray(drive, dtype="d"),
        out,
        nu,
        steps,
        skin,
        R,
        applied,
        2 if independent else int(loads is not None),
    )
    if jac <= 0 or not np.isfinite(out).all():
        raise ValueError(f"invalid J {jac}")
    return out, R, jac


def grid(bb, H):
    return axis(*bb[:2]), axis(*bb[2:]), np.linspace(-float(H), 0, 7)


def drive_field(x, y, fields):
    gy, gx = np.meshgrid(y, x, indexing="ij")
    loc = np.stack([(gy + 44) / 2, (gx + 44) / 2])
    return np.stack(
        [
            map_coordinates(f.reshape(45, 45), loc, order=1, mode="constant")
            for f in fields
        ]
    )


def complete(data):
    # The punch is occluded. Extend the observed field using the previously
    # trained spatial mode plus a tapered residual. No load information here.
    old = json.loads(Path("run/physics.json").read_text())[data["name"][0]]
    phi, _ = mode(data["xy"], old["length"])
    base = amplitude(data["patch"], phi)[:, None] * phi
    filled = []
    for obs, b in zip(data["patch"], base):
        gap = ~np.isfinite(obs.reshape(45, 45))
        dist, idx = distance_transform_edt(gap, return_indices=True)
        diff = (obs - b).reshape(45, 45)[tuple(idx)]
        surface = b.reshape(45, 45) + np.exp(-dist / 3) * diff
        filled.append(gaussian_filter(surface, 0.85).clip(-2, 32))
    return np.stack(filled)


def observe(g, u):
    x, y, _z = g
    # Reproject the moving top to fixed camera XY coordinates via inverse
    # interpolation. The silhouette compares the outer envelope in shoulder bands.
    ix = np.interp(GX, x, np.arange(len(x)))
    iy = np.interp(GY, y, np.arange(len(y)))
    outer = []
    edge = []
    for v in u:
        p, q = ix, iy
        for _ in range(3):
            dx, dy = [
                map_coordinates(v[-1, :, :, j], [q, p], order=1, mode="nearest")
                for j in (0, 1)
            ]
            p = np.interp(GX - dx, x, np.arange(len(x)))
            q = np.interp(GY - dy, y, np.arange(len(y)))
        outer.append(-map_coordinates(v[-1, :, :, 2], [q, p], order=1, mode="nearest"))
        edges = []
        for along, wall, sign in [
            (y, v[:, :, 0, 0], 1),
            (y, v[:, :, -1, 0], -1),
            (x, v[:, 0, :, 1], 1),
            (x, v[:, -1, :, 1], -1),
        ]:
            strip = np.stack([np.interp(ALONG, along, r) for r in wall[-4:-1]])
            edges.extend(np.min(sign * strip, axis=0))
        edge.append(edges)
    return np.array(outer), np.array(edge)


def rows():
    out = []
    for p in sorted(OUTDIR.glob("*.npz")):
        with np.load(p) as rec:
            a = dict(rec)
        a.update(name=p.stem, part=group(tuple(a["xy"])))
        a["g"] = grid(a["bb"], a["H"])
        a["filled"] = complete(a)
        out.append(a)
    return out


def mae(a, b):
    return float(np.nanmean(np.abs(a - b)))


def estimate(d):
    g = d["g"]
    drive = drive_field(*g[:2], d["filled"])
    results = {}
    for nu in [-0.28, -0.16, -0.08, 0.0, 0.02, 0.08, 0.20, 0.32]:
        for skin in [0.0, 10.0, 24.0]:
            try:
                u, R, j = simulate(*g, drive, nu, skin, independent=True)
            except ValueError:
                continue
            outer, edge = observe(g, u)
            results[(nu, skin)] = (R, mae(d["outer"], outer), mae(d["edge"], edge), j)
    print(d["name"], len(results), flush=True)
    return results


def fit(data, material):
    train = [d for d in data if d["part"] == "train" and d["name"][0] == material]
    with ThreadPoolExecutor(3) as p:
        r = list(p.map(estimate, train))
    candidates = []
    for nu, skin in sorted(set.intersection(*(set(a) for a in r))):
        entry = [a[nu, skin] for a in r]
        E = sum(np.mean(v[0] * d["force"]) for v, d in zip(entry, train)) / sum(
            np.mean(v[0] ** 2) for v in entry
        )
        f = np.mean([mae(v[0] * E, d["force"]) for v, d in zip(entry, train)])
        outer, edge = np.mean([v[1:3] for v in entry], axis=0)
        score = outer + edge + f / 4
        candidates.append(
            {
                "E": float(E),
                "nu": nu,
                "skin": skin,
                "outer": outer,
                "edge": edge,
                "force": f,
                "score": score,
            }
        )
    if not candidates:
        raise RuntimeError("No stable material candidates")
    print(material, candidates, flush=True)
    return {
        "chosen": min(candidates, key=lambda a: a["score"]),
        "search": candidates,
        "train": [d["name"] for d in train],
    }


if __name__ == "__main__":
    data = rows()
    report = {}
    for material in "AB":
        report[material] = fit(data, material)
        Path("run/full_fit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False)
        )
