"""Fuse calibrated depth-only and original session packages on a common schedule."""

import csv
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from campaign import positions, signals
from mask import footprint
from reconstruct import fuse, median, project

ROOT = Path(os.environ.get("RAW", "."))
MAP = Path(os.environ.get("MAP", "maps"))
OUT = Path("expanded")


def choose_sessions(available, cached, manifest):
    if not manifest:
        return sorted(available)
    data = json.loads(Path(manifest).read_text())["sessions"]
    selected = {name for name, row in data.items() if row["expanded"]}
    if not selected or not selected.issubset(available) or set(cached) - selected:
        raise ValueError("Use a clean cache and supply all frozen archives")
    return sorted(selected)


def unpack(name):
    target = OUT / (name + ".npz")
    if target.exists():
        return
    ids, _t, _, _force, _ = signals(ROOT / "signals" / (name + ".zip"))
    xy = positions(ROOT / "README.md")[name]
    src = next(
        f for d in ("depth", "sessions") if (f := ROOT / d / (name + ".zip")).exists()
    )
    with (
        np.load(MAP / (name + ".npz")) as meta,
        zipfile.ZipFile(src) as archive,
        zipfile.ZipFile(ROOT / "samples" / src.name) as sample,
    ):
        stats = json.loads(str(meta["stats"]))
        if (
            stats["median_error"] > 2
            or stats["count"] < 2
            or stats["multi"] < 0.35
            or stats["rest_mae"] > 0.75
        ):
            return
        alignment = (meta["rotation"], meta["offset"], None)
        paths = set(archive.namelist())
        cams = meta["cameras"]
        ok = set(ids[::10])
        for cam in cams:
            prefix = name + "/" + cam + "/"
            rows = csv.DictReader(
                io.StringIO(sample.read(prefix + "frames.csv").decode("utf-8-sig"))
            )
            ok.intersection_update(
                int(r["capture_sequence_index"])
                for r in rows
                if abs(float(r["dt_ms"])) <= 40
                and prefix + "depth/" + r["capture_sequence_index"].zfill(9) + ".png"
                in paths
            )
        keys = sorted(ok)
        if not keys:
            raise ValueError(name)
        views = []
        for cam in cams:
            prefix = name + "/" + cam + "/"
            c = json.loads(sample.read(prefix + "d455.json"))
            w = json.loads(
                (ROOT / "calibration" / ("d405_world_" + cam[5:] + ".json")).read_text()
            )
            if str(c["serial"]) != cam[5:] or str(w["serial"]) != cam[5:]:
                raise ValueError(cam)
            z = stats["height"]

            def h(file, k, p=prefix, camera=c, world=w, height=z):
                pix = cv2.imdecode(
                    np.frombuffer(file.read(p + f"depth/{k:09d}.png"), np.uint8), -1
                )
                return project(
                    pix, camera, world, alignment, (height - 30, height + 4), stride=2
                )

            ref = median(np.stack([h(sample, i) for i in meta["frame"][:3]]))
            ref[abs(ref - z) > 5] = np.nan
            views.append(np.stack([ref - h(archive, i) for i in keys]))
        fields = []
        for frame in np.stack(views, axis=1):
            a, b = fuse(frame)
            a[(b & (b - 1)) == 0] = np.nan
            a[footprint(name.split("_")[1], xy)] = np.nan
            fields.append(a)
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, ids=keys, drop=fields)
        tmp.replace(target)
        print(name, len(keys), round(float(np.isfinite(fields).mean()), 3), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    known = positions(ROOT / "README.md")
    names = choose_sessions(
        {
            f.stem
            for d in ["sessions", "depth"]
            for f in (ROOT / d).glob("*.zip")
            if f.stem in known
        },
        {p.stem for p in OUT.glob("*.npz")},
        os.getenv("FOAM_MANIFEST"),
    )
    print(names, flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(unpack, names))
