"""Continuous exterior observations in the same reference frame as the contact patch."""

import ctypes as C
import fcntl
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from body_data import GX, GY, combine, median
from rebuild import MAP, ROOT, pointer, transform

cv2.setNumThreads(1)


def process(n):
    start = time.time()
    target = Path("dense", n + ".npz")
    if target.exists():
        return n, "cached"
    lib = C.CDLL(str(Path("run/exterior.so").resolve()))
    lib.decode.argtypes = [C.c_char_p, C.c_size_t, C.c_void_p]
    lib.measure.argtypes = [C.c_void_p] * 3 + [C.c_double, C.c_void_p]
    lib.measure.restype = None
    src = next(
        ROOT / q / (n + ".zip")
        for q in ("depth", "sessions")
        if (ROOT / q / (n + ".zip")).exists()
    )
    with (
        np.load("fields/" + n + ".npz") as f,
        np.load("learning/" + n + ".npz") as learn,
        np.load("obs/" + n + ".npz") as o,
        np.load(MAP / (n + ".npz")) as m,
        zipfile.ZipFile(src) as z,
    ):
        ids = learn["ids"]
        pos = np.searchsorted(f["ids"], ids)
        assert np.array_equal(f["ids"][pos], ids)
        stats = json.loads(str(f["stats"]))
        h = stats["height"]
        bb = o["bb"].astype("d")
        dt = f["dt"][:, pos]
        buf = np.empty((720, 1280), "u2")
        outer = np.full((4, len(ids), 2601), np.nan, "f")
        edge = np.full((4, len(ids), 28), np.nan, "f")
        total = 0
        for j, cam in enumerate(m["cameras"]):
            w = json.loads(
                (ROOT / "calibration" / ("d405_world_" + cam[5:] + ".json")).read_text()
            )
            k = transform(w, w, m["rotation"], m["offset"], h)

            def project(i, cam=cam, k=k):
                data = z.read(f"{n}/{cam}/depth/{i:09d}.png")
                img = buf
                if lib.decode(data, len(data), pointer(buf)):
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), -1)
                    assert img.shape == buf.shape and img.dtype == buf.dtype
                v = np.empty(2629, "f")
                lib.measure(pointer(img), pointer(k), pointer(bb), h, pointer(v))
                return v

            base = median(np.stack([project(i) for i in stats["refs"][j][:3]]))
            valid = np.flatnonzero(abs(dt[j]) <= 40)
            total += len(valid)
            v = base - np.stack([project(ids[i]) for i in valid])
            a, e = v[:, :2601], v[:, 2601:]
            a[(a < -4) | (a > 32) | (abs(base[None, :2601] - h) > 6)] = np.nan
            e[(abs(e) > 12) | (abs(base[None, 2601:] - np.repeat(abs(bb), 7)) > 11)] = (
                np.nan
            )
            outer[j, valid] = a
            edge[j, valid] = e
        keep = (
            (GX > bb[0] + 7)
            & (GX < bb[1] - 7)
            & (GY > bb[2] + 7)
            & (GY < bb[3] - 7)
            & (np.maximum(abs(GX), abs(GY)) >= 48)
        )
        a = np.full(outer.shape[1:], np.nan, "f")
        e = combine(edge, 1, 1.8)
        e[:, (abs(o["still"]) > 0.9) | ~np.isfinite(o["still"])] = np.nan
        mask = keep.ravel()
        for i in range(0, len(ids), 128):
            a[i : i + 128, mask] = combine(outer[:, i : i + 128, :][:, :, mask], 2, 1.5)
        check = np.searchsorted(ids, o["ids"])
        qc = []
        for pred, ref in [
            (a[check], o["outer"].reshape(len(check), -1)),
            (e[check], o["edge"]),
        ]:
            dev = np.nanmean(abs(pred - ref))
            miss = (np.isfinite(pred) != np.isfinite(ref)).mean()
            if not (dev < 0.02 and miss < 0.005):
                raise ValueError((n, dev, miss))
            qc.extend([float(dev), float(miss)])
        with target.with_suffix(".part").open("wb") as out:
            np.savez(
                out,
                ids=ids,
                outer=a.astype("f2"),
                edge=e.astype("f2"),
                images=total,
                qc=qc,
            )
        target.with_suffix(".part").replace(target)
    return n, total, round(time.time() - start, 1), np.round(qc, 6)


if __name__ == "__main__":
    meta = json.loads(Path("quality.json").read_text())
    with (
        open("dense.lock", "w") as lock,
        ProcessPoolExecutor(int(os.getenv("WORKERS", "20"))) as pool,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        futures = [
            pool.submit(process, n)
            for n, r in sorted(meta.items(), key=lambda it: it[1]["part"] != "train")
            if r["part"] != "excluded"
        ]
        errors = []
        for job in as_completed(futures):
            try:
                print(time.ctime(), job.result(), flush=True)
            except (ValueError, RuntimeError, AssertionError, OSError) as exc:
                print(repr(exc), flush=True)
                errors.append(exc)
        if errors:
            raise errors[0]
