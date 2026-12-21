"""Per-face surface shifts from synchronized D405s at fixed tangential coordinates."""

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
from body_data import combine, median
from rebuild import MAP, ROOT, pointer, transform

cv2.setNumThreads(1)


def process(n):
    start = time.time()
    target = Path("sides", n + ".npz")
    if target.exists():
        return n, "cached"
    lib = C.CDLL(str(Path("run/wall.so").resolve()))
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
        wall = np.full((4, len(ids), 2156), np.nan, "f")
        reference = np.full((4, 2156), np.nan, "f")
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
                v = np.empty(2156, "f")
                lib.measure(pointer(img), pointer(k), pointer(bb), h, pointer(v))
                return v

            base = median(np.stack([project(i) for i in stats["refs"][j][:3]]))
            valid = np.flatnonzero(abs(dt[j]) <= 40)
            total += len(valid)
            base[abs(base - np.repeat(bb, 11 * 49)) > 11] = np.nan
            reference[j] = base
            values = np.stack([project(ids[i]) for i in valid]) - base
            wall[j, valid] = values
        rest = median(reference)
        shift = np.full((len(ids), 2156), np.nan, "f")
        for i in range(0, len(ids), 100):
            shift[i : i + 100] = combine(wall[:, i : i + 100], 1, 1.8)
        valid = int(np.isfinite(shift).sum())
        if valid == 0:
            raise ValueError(n)
        with target.with_suffix(".part").open("wb") as out:
            np.savez(out, ids=ids, rest=rest, shift=shift.astype("f2"), images=total)
        target.with_suffix(".part").replace(target)
    return n, total, round(time.time() - start, 1), round(valid / len(ids), 2)


if __name__ == "__main__":
    meta = json.loads(Path("quality.json").read_text())
    with (
        open("sides.lock", "w") as lock,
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
