"""Replay top displacement on a 3D total-Lagrangian MPM block."""

import ctypes
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates


def axis(lo, hi):
    return np.r_[
        np.linspace(lo, -44, round((-44 - lo) / 11) + 1)[:-1],
        np.linspace(-44, 44, 9),
        np.linspace(44, hi, round((hi - 44) / 11) + 1)[1:],
    ]


def solve(x, y, z, drive, steps=24, nu=0.2):
    if not 0 <= nu < 0.45 or not all(np.all(np.diff(a) > 0) for a in (x, y, z)):
        raise ValueError("invalid grid")
    lib = ctypes.CDLL(str(Path("run/tlmpm.so").resolve()))
    buf = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
    i = ctypes.c_int
    lib.solve.argtypes = [i, i, i, buf, buf, buf, i, buf, buf, ctypes.c_double, i]
    lib.solve.restype = ctypes.c_double
    if drive.shape[1:] != (len(y), len(x)) or not np.isfinite(drive).all():
        raise ValueError("invalid boundary")
    out = np.empty((len(drive), len(z), len(y), len(x), 3))
    j = lib.solve(
        len(x),
        len(y),
        len(z),
        x,
        y,
        z,
        len(drive),
        np.ascontiguousarray(drive, dtype="d"),
        out,
        nu,
        steps,
    )
    if j <= 0 or not np.isfinite(out).all():
        raise ValueError(f"check Jacobian {j}")
    return out, j


def generate(row, geom, root):
    name = row["name"]
    bounds = geom["bounds"]
    x, y = axis(*bounds[:2]), axis(*bounds[2:])
    z = np.linspace(-geom["height"], 0, 7)
    out = {
        "x": x.tolist(),
        "y": y.tolist(),
        "z": z.tolist(),
        "nu": 0.2,
        "particles": (len(x) - 1) * (len(y) - 1) * (len(z) - 1) * 8,
    }
    gy, gx = np.meshgrid(y, x, indexing="ij")
    loc = np.stack([(gy + 44) / 2, (gx + 44) / 2])
    raw = np.fromfile(root / row["binary"], "<i2").reshape(len(row["ids"]), -1)
    for kind in ["net", "phys"]:
        fields = (
            raw[:, :2025] / 100 if kind == "net" else np.outer(row["sim"], row["mode"])
        )
        drive = np.stack(
            [
                map_coordinates(f.reshape(45, 45), loc, order=1, mode="constant")
                for f in fields
            ]
        )
        u, j = solve(x, y, z, drive, steps=26 if row["files"] else 45)
        fn = name + "-" + kind + ".i16"
        # Retain interior nodes, indexed [frame, z, y, x, xyz]. The viewer
        # evaluates the solver's eight quadrature points with these same DOFs.
        if abs(u).max() > 100:
            raise ValueError("excess motion")
        volume_file = name + "-" + kind + "-grid.i16"
        (u * 100).round().astype("<i2").tofile(root / volume_file)
        # Exterior-only file is retained for the original surface metrics.
        surface = np.ones(u.shape[1:4], dtype=bool)
        surface[1:-1, 1:-1, 1:-1] = False
        shell = u[:, surface, :]
        if abs(shell).max() > 100:
            raise ValueError("excess motion")
        (shell * 100).round().astype("<i2").tofile(root / fn)
        side = float(np.max(np.linalg.norm(u[:, :, [0, -1], :, :2], axis=-1)))
        out[kind] = {"file": fn, "grid": volume_file, "minJ": j, "side": side}
        print(name, kind, round(j, 3), round(side, 2), flush=True)
    return out


if __name__ == "__main__":
    root = Path("site")
    data = json.loads((root / "data.json").read_text())
    bounds = json.loads(Path("run/bounds.json").read_text())
    meta = {
        row["name"]: generate(row, bounds[row["name"]], root) for row in data["clips"]
    }
    (root / "volume.json").write_text(json.dumps(meta))
