"""Revisit the excluded band without relaxing the official benchmark mask."""

import ctypes
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rebuild import MAP, ROOT, heights, median, pointer, transform


def narrow(n, reference=False):
    out = Path(f"run/{n}.ref.npz" if reference else f"run/{n}.halo.npz")
    if out.exists():
        return
    src = next(
        ROOT / d / (n + ".zip")
        for d in ["sessions", "depth"]
        if (ROOT / d / (n + ".zip")).exists()
    )
    lib = ctypes.CDLL(str(Path(os.environ["REF"]) / "fast.so"))
    lib.decode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.project_mm.restype = lib.fuse4.restype = None
    ids = np.load("obs/" + n + ".npz")["ids"]
    if reference:
        tr = np.load(f"run/{n}.npy")
        l = np.load("learning/" + n + ".npz")
        start = np.where(tr >= 24.2)[0][0]
        ix = np.arange(start, start + 6)
        ix = ix[tr[ix] > 23]
        assert np.all(tr[ix] > 23)
        ids = l["ids"][ix]
    stats = json.loads(str(np.load("fields/" + n + ".npz")["stats"]))
    with (
        np.load(MAP / (n + ".npz")) as m,
        zipfile.ZipFile(ROOT / "samples" / src.name) as sm,
        zipfile.ZipFile(src) as z,
    ):
        stack = np.empty((4, len(ids), 2025), "f")
        buf = np.empty((720, 1280), "u2")
        for j, cam in enumerate(m["cameras"]):
            w = json.loads(
                (ROOT / "calibration" / ("d405_world_" + cam[5:] + ".json")).read_text()
            )
            c = json.loads(sm.read(n + "/" + cam + "/d455.json"))
            h = stats["height"]
            k = transform(c, w, m["rotation"], m["offset"], h)

            def frame(i, cam=cam, k=k):
                dst = np.full(2025, np.nan, "f")
                heights(z.read(f"{n}/{cam}/depth/{i:09d}.png"), k, dst, lib, buf)
                return dst

            rest = median(np.array([frame(i) for i in stats["refs"][j]]))
            rest[abs(rest - h) > 5] = np.nan
            stack[j] = rest - np.array(
                [
                    frame(i)
                    if f"{n}/{cam}/depth/{i:09d}.png" in z.NameToInfo
                    else np.full(2025, np.nan, "f")
                    for i in ids
                ]
            )
            if reference:
                with np.load("fields/" + n + ".npz") as rec:
                    ok = abs(rec["dt"][j, np.searchsorted(rec["ids"], ids)]) <= 40
                stack[j, ~ok] = np.nan
        a = np.empty_like(stack[0])
        b = np.empty_like(a, dtype="u1")
        lib.fuse4(pointer(stack), len(ids), pointer(a), pointer(b))
        y = (
            l["y"][ix].astype("f")
            if reference
            else np.load("obs/" + n + ".npz")["patch"].astype("f")
        )
        mask = np.isfinite(y)
        np.testing.assert_allclose(a[mask], y[mask], atol=0.02)
        np.savez(out, y=a, support=b, ids=ids)
    print(n, mask.sum(), flush=True)


if __name__ == "__main__":
    import sys

    ref = "--reference" in sys.argv
    names = [
        n
        for n, m in json.loads(Path("quality.json").read_text()).items()
        if m["part"] in (["val", "test"] if ref else ["train", "val", "test"])
    ]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(narrow, names, [ref] * len(names)))
