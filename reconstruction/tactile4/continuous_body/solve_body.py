"""Full sequential TL-MPM verification, including transitions, on every accepted frame."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from calibrate import branches, mae, observe, simulate
from signals_body import axes, meta


def parameters(n, kind):
    if kind == "old":
        mat = json.loads((Path(os.environ["REF"]) / "run/full_fit.json").read_text())[
            n[0]
        ]["chosen"]
        return {**mat, "moduli": [mat["E"], 0.0, 0.0]}
    return json.loads(Path("run/materials.json").read_text())[n[0]][0]


def solve(n, kind):
    start = time.time()
    path = Path(kind, n + ".npz")
    if path.exists():
        return n, "cached"
    mat = parameters(n, kind)
    geom = axes(n)
    with np.load("cache/" + n + ".npz") as c:
        d = c["drive"]
        t = c["t"]
        u, r, j = simulate(*geom, d, mat["nu"], mat["skin"], steps=24)
        outer, edge = observe(geom, u)
        force = (branches(r, t) @ mat["moduli"]).clip(0)
        out = {
            "outer": outer.reshape(len(d), -1).astype("f2"),
            "edge": edge.astype("f2"),
            "force": force,
            "raw": r,
            "minJ": j,
            "ids": c["ids"],
            "parameters": json.dumps(mat),
        }
        if kind == "fit" and meta()[n]["part"] == "test":
            out["disp"] = u.astype("f2")
        if kind == "fit" and n in [
            "A_A1_r1-left",
            "B_A1_r3-left",
            "A_D1_r2-on-pads",
            "B_B4_r3-on-pads",
        ]:
            # Same initial state. Include first rapid compression and release.
            tr = np.load("run/" + n + ".npy")
            k = np.where(tr > 22)[0][0] + 55
            v, q, _ = simulate(*geom, d[:k], mat["nu"], mat["skin"], steps=74)
            a, b = observe(geom, v)
            out["convergence"] = [
                mae(outer[:k], a),
                mae(edge[:k], b),
                mae(r[:k] * mat["E"], q * mat["E"]),
            ]
        with path.with_suffix(".part").open("wb") as f:
            np.savez(f, **out)
        path.with_suffix(".part").replace(path)
    return n, round(j, 3), round(time.time() - start, 1)


if __name__ == "__main__":
    kind = sys.argv[1]
    assert kind in ("old", "fit")
    Path(kind).mkdir(exist_ok=True)
    names = [n for n, r in meta().items() if r["part"] != "excluded"]
    errors = []
    with ProcessPoolExecutor(int(os.getenv("SOLVE_WORKERS", "18"))) as pool:
        pending = {pool.submit(solve, n, kind): n for n in names}
        for job in as_completed(pending):
            try:
                print(time.ctime(), job.result(), flush=True)
            except (ValueError, RuntimeError, AssertionError, OSError) as exc:
                print("ERROR", pending[job], repr(exc), flush=True)
                errors.append(exc)
    if errors:
        raise errors[0]
