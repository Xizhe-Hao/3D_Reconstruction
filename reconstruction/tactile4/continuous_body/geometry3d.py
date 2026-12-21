"""Common visible-support 3D point error for the physical solve (without neural correction)."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from evaluate_body import surface, whole
from localize import TOOLS
from signals_body import axes, meta

LEVEL, ALONG = np.meshgrid(-np.arange(6, 48, 4), np.arange(-96, 97, 4), indexing="ij")
Y, X = np.mgrid[-100:101:4, -100:101:4]


def chamfer(a, b):
    # Bidirectional mean Euclidean nearest-neighbour distance in mm. No squaring.
    return 0.5 * (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean())


def flank(axis, z, disp, coords, normal):
    # Invert the predicted tangential displacement on the *undeformed* side grid.
    along, depth = coords.T
    p, q = along, depth
    for _ in range(3):
        ij = [
            np.interp(q, z, np.arange(len(z))),
            np.interp(p, axis, np.arange(len(axis))),
        ]
        p = along - map_coordinates(disp[:, :, 1 - normal], ij, order=1, mode="nearest")
        q = depth - map_coordinates(disp[:, :, 2], ij, order=1, mode="nearest")
    return map_coordinates(disp[:, :, normal], ij, order=1, mode="nearest")


def prepare_wall(g, rest, shift):
    x, y, z = g
    points = []
    selected = []
    parts = []
    for face, axis in enumerate([y, y, x, x]):
        idx = np.flatnonzero(
            np.isfinite(shift[:, face * 539 : (face + 1) * 539]).any(0)
        )
        cols = idx + face * 539
        coords = np.column_stack((ALONG.ravel()[idx], LEVEL.ravel()[idx]))
        normal = face // 2
        pts = np.empty((len(idx), 3))
        pts[:, normal] = rest[cols]
        pts[:, [1 - normal, 2]] = coords
        points.append(pts)
        selected.extend(cols)
        parts.append((axis, z, coords, normal))
    return np.vstack(points), np.asarray(selected, dtype=int), parts


def scene(g, Ytop, Ptop, rest, shift, disp):
    w, cols, parts = prepare_wall(g, rest, shift)
    masks = np.repeat([s[3] for s in parts], [len(s[2]) for s in parts])
    top_xy = np.column_stack([X.ravel(), Y.ravel()])
    out = np.empty((len(disp), 5), "f")
    for i, v in enumerate(disp):
        select = np.isfinite(Ytop[i])
        real = np.column_stack((top_xy[select], -Ytop[i, select]))
        pred = np.column_stack((top_xy[select], -Ptop[i, select]))
        m = shift[i, cols]
        keep = np.isfinite(m)
        A = w.copy()
        B = w.copy()
        walls = (v[:, :, 0], v[:, :, -1], v[:, 0], v[:, -1])
        guess = np.concatenate(
            [
                flank(ax, z, wall, coords, normal)
                for (ax, z, coords, normal), wall in zip(parts, walls)
            ]
        )
        A[np.arange(len(w)), masks] += m
        B[np.arange(len(w)), masks] += guess
        gt = np.vstack((real, A[keep]))
        model = np.vstack((pred, B[keep]))
        out[i] = [
            chamfer(gt, model),
            np.linalg.norm(gt - model, axis=1).mean(),
            np.mean(abs(m[keep] - guess[keep])) if keep.any() else np.nan,
            len(real),
            int(keep.sum()),
        ]
    return out


def summary(xy, tip, true_xy, true_tip, use, kind):
    dist = np.linalg.norm(xy[use] - true_xy, axis=1)
    result = {}
    if kind != "known":
        result.update(
            position=float(dist.mean()),
            median=float(np.median(dist)),
            p90=float(np.percentile(dist, 90)),
            within5=float(np.mean(dist <= 5)),
            within10=float(np.mean(dist <= 10)),
        )
    if kind == "blind":
        result["accuracy"] = float(np.mean(tip[use] == true_tip))
    return result


def geometry(arg):
    n, kind = arg
    path = Path("mpm", n + "-" + kind + ".npz")
    if path.exists():
        return "cached", n, kind
    start = time.time()
    with (
        np.load("learning/" + n + ".npz") as a,
        np.load("dense/" + n + ".npz") as d,
        np.load("sides/" + n + ".npz") as s,
        np.load(kind + "/" + n + ".npz") as p,
    ):
        assert all(np.array_equal(a["ids"], v["ids"]) for v in (p, d, s))
        f = a["load"]
        use = f > 1
        y = a["y"].astype("f")
        pred = p["p"]
        outer = d["outer"].astype("f")
        edge = d["edge"].astype("f")
        top = outer.copy().reshape(-1, 51, 51)
        top[:, 14:37, 14:37] = y.reshape(-1, 45, 45)[:, ::2, ::2]
        z = p["outer"].astype("f")
        geo = scene(
            axes(n),
            top.reshape(len(y), -1),
            z,
            s["rest"],
            s["shift"].astype("f"),
            p["disp"].astype("f"),
        )
        row = surface(pred, y, use)
        row.update(whole(pred, y, z, p["edge"].astype("f"), outer, edge, use))
        row.update(
            summary(
                p["xy"],
                p["tip"],
                meta()[n]["xy"],
                TOOLS.index(n.split("_")[1]),
                use,
                kind,
            )
        )
        row["reaction"] = float(np.mean(abs(p["force"][use] - f[use])))
        for flag, mask in [("", np.ones(len(f), bool)), ("_loaded", use)]:
            for j, key in enumerate(
                ["chamfer", "normal", "side", "top_points", "side_points"]
            ):
                row[key + flag] = float(np.nanmean(geo[mask, j]))
        assert np.isfinite(geo[:, :2]).all()
        with path.with_suffix(".part").open("wb") as file:
            np.savez(file, geo=geo, metrics=json.dumps(row, allow_nan=False))
        path.with_suffix(".part").replace(path)
    return n, kind, round(row["chamfer_loaded"], 3), round(time.time() - start, 2)


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["known", "blind", "posed"]
    names = [n for n, r in meta().items() if r["part"] != "excluded"]
    pending = {
        (n, k) for n in names for k in kinds if not Path(f"mpm/{n}-{k}.npz").exists()
    }
    with ProcessPoolExecutor(int(os.getenv("GEO_WORKERS", "10"))) as pool:
        jobs = set()
        while pending or jobs:
            for arg in sorted(pending):
                if len(jobs) >= 20:
                    break
                n, k = arg
                if Path(f"sides/{n}.npz").exists() and Path(f"{k}/{n}.npz").exists():
                    jobs.add(pool.submit(geometry, arg))
                    pending.remove(arg)
            for job in list(jobs):
                if job.done():
                    print(time.ctime(), job.result(), flush=True)
                    jobs.remove(job)
            time.sleep(1)
