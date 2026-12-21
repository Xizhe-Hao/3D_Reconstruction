"""Reconstruct the continuous four-view sensor field for every capture index."""

import csv
import ctypes
import fcntl
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from mask import footprint
from reconstruct import median, project

ROOT = Path(os.environ["RAW"])
MAP = Path(os.environ["MAP"])
DEST = Path("fields")
cv2.setNumThreads(1)


def positions():
    xy = {}
    for line in (ROOT / "README.md").read_text(encoding="utf-8-sig").splitlines():
        if not line.startswith("| "):
            continue
        c = [s.strip(" `") for s in line.split("|")[1:]]
        if len(c) > 5 and c[1] in ("A", "B") and c[3] != "pilot":
            xy[c[0]] = tuple(map(float, c[4].split(",")))
    return xy


def transform(camera, w, rot, off, h):
    k = camera["depth_intrinsics"]
    corr = w["depth_correction"]
    assert (k["width"], k["height"]) == (1280, 720)
    basis = np.eye(3)
    basis[:2, :2] = rot
    matrix = np.array(w["R_world_to_depth"]) @ basis
    base = np.r_[off, 0] - np.array(w["t_world_to_depth"]).ravel() @ matrix
    return np.array(
        [
            k["fx"],
            k["fy"],
            k["ppx"],
            k["ppy"],
            camera["depth_scale_m"] * 1000 / (1 + corr["scale_error"]),
            -corr["offset_mm"] / (1 + corr["scale_error"]),
            *matrix.ravel(),
            *base,
            h - 30,
            h + 4,
        ],
        "d",
    )


def pointer(a):
    return ctypes.c_void_p(a.ctypes.data)


def heights(bits, k, dst, lib, buf, check=None):
    if lib.decode(bits, len(bits), pointer(buf)):
        buf = cv2.imdecode(np.frombuffer(bits, np.uint8), -1)
        if buf is None or buf.shape != (720, 1280) or buf.dtype != np.uint16:
            raise ValueError("invalid frame")
    lib.project_mm(pointer(buf), pointer(k), pointer(dst))
    if check:
        c, w, rot, off, h = check
        im = cv2.imdecode(np.frombuffer(bits, np.uint8), -1)
        np.testing.assert_array_equal(im, buf)
        ref = project(im, c, w, (rot, off, None), (h - 30, h + 4), stride=2)
        if (
            np.nanmean(abs(ref - dst)) > 0.025
            or (np.isfinite(ref) != np.isfinite(dst)).mean() > 0.02
        ):
            raise ValueError("projection disagreement")


def run(name):
    start = time.monotonic()
    out = DEST / (name + ".npz")
    if out.exists():
        return name, "cached"
    src = next(
        ROOT / d / (name + ".zip")
        for d in ["sessions", "depth"]
        if (ROOT / d / (name + ".zip")).exists()
    )
    lib = ctypes.CDLL(str(Path("fast.so").resolve()))
    lib.decode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.project_mm.restype = lib.fuse4.restype = None
    with (
        np.load(MAP / (name + ".npz")) as m,
        zipfile.ZipFile(ROOT / "samples" / src.name) as sm,
        zipfile.ZipFile(src) as z,
    ):
        cams = m["cameras"]
        stats = json.loads(str(m["stats"]))
        h = stats["height"]
        assert len(cams) == 4
        prefix = name + "/"

        def rows(path):
            return list(
                csv.DictReader(io.StringIO(sm.read(prefix + path).decode("utf-8-sig")))
            )

        sensor = rows("sensor_raw.csv")
        ids = np.array([int(r["frame_index"]) for r in sensor])
        ts = np.array([int(r["host_received_ns"]) for r in sensor])
        t = (ts - ts[0]) * 1e-9
        index = {n: i for i, n in enumerate(ids)}
        assert len(index) == len(sensor)
        stack = np.full((4, len(ids), 2025), np.nan, "f")
        dt = np.full((4, len(ids)), np.nan, "f")
        buf = np.empty((720, 1280), "u2")
        params = []
        counts = []
        for cam in cams:
            w = json.loads(
                (ROOT / "calibration" / ("d405_world_" + cam[5:] + ".json")).read_text()
            )
            c = json.loads(sm.read(prefix + cam + "/d455.json"))
            assert str(w["serial"]) == cam[5:] == str(c["serial"])
            params.append((c, w, m["rotation"], m["offset"], h))
            row = rows(cam + "/frames.csv")
            for r in row:
                dt[len(params) - 1, index[int(r["capture_sequence_index"])]] = float(
                    r["dt_ms"]
                )
            counts.append(len(row))
        k = [transform(*p) for p in params]
        seen = np.zeros_like(dt, bool)
        cid = {c: i for i, c in enumerate(cams)}
        for obj in z.infolist():
            if "/depth/" not in obj.filename or not obj.filename.endswith(".png"):
                continue
            folder, cam, _, file = obj.filename.split("/")
            view = cid[cam]
            i = index[int(file[:-4])]
            if seen[view, i] or folder != name:
                raise ValueError("duplicate or foreign image")
            bits = z.read(obj)
            heights(
                bits,
                k[view],
                stack[view, i],
                lib,
                buf,
                params[view] if not seen[view].any() else None,
            )
            seen[view, i] = True
        assert np.array_equal(seen.sum(1), counts)
        refs = []
        for vi in range(4):
            ok = seen[vi] & (abs(dt[vi]) <= 40)
            rest = np.where(ok & (t < 3))[0][:10]
            if len(rest) < 3:
                rest = np.where(ok)[0][:3]
            refs.append(ids[rest].tolist())
            ref = median(stack[vi, rest])
            ref[abs(ref - h) > 5] = np.nan
            stack[vi] = ref - stack[vi]
            stack[vi, ~ok] = np.nan
        a = np.empty_like(stack[0])
        b = np.empty_like(a, dtype="u1")
        lib.fuse4(pointer(stack), len(ids), pointer(a), pointer(b))
        xy = positions().get(name)
        if xy is not None:
            exclude = footprint(name.split("_")[1], xy)
            a[:, exclude] = np.nan
            b[:, exclude] = 0
        cov = np.isfinite(a).mean(1)
        stats.update(
            name=name,
            images=int(seen.sum()),
            synced=int((seen & (abs(dt) <= 40)).sum()),
            frames=len(ids),
            coverage=float(cov.mean()),
            usable=int((cov > 0.25).sum()),
            rest=float(np.nanmean(abs(a[t < 3])))
            if np.isfinite(a[t < 3]).any()
            else None,
            refs=refs,
        )
        tmp = out.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(
                f,
                ids=ids,
                drop=a.astype("f2"),
                source=b,
                dt=dt,
                stats=json.dumps(stats),
            )
        tmp.replace(out)
        return (
            name,
            stats["images"],
            stats["usable"],
            round(stats["coverage"], 3),
            round(time.monotonic() - start, 1),
        )


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    with open("rebuild.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        names = [
            a["folder"]
            for a in csv.DictReader((ROOT / "sessions.csv").open(encoding="utf-8-sig"))
        ]
        names.sort(key=lambda n: ("_A1_" not in n, n))
        print(time.ctime(), len(names), flush=True)
        with ProcessPoolExecutor(int(sys.argv[1])) as pool:
            tasks = {pool.submit(run, n): n for n in names}
            for fut in as_completed(tasks):
                if fut.exception():
                    print(
                        "FAIL",
                        tasks[fut],
                        str(fut.exception())[:180],
                        str(fut.exception().__cause__)[-360:],
                        flush=True,
                    )
                else:
                    print(time.ctime(), *fut.result(), flush=True)
        assert all((DEST / (n + ".npz")).exists() for n in names)
