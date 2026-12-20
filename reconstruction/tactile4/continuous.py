"""Reconstruct time-aligned D405 clips for display only. Never train on clip labels."""

import csv
import io
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from mask import footprint
from reconstruct import fuse, median, project
from rig_media import frames


def aligned_ids(z, folder):
    rows = csv.DictReader(
        io.StringIO(z.read(folder + "frames.csv").decode("utf-8-sig"))
    )
    eligible = {
        int(r["capture_sequence_index"]) for r in rows if abs(float(r["dt_ms"])) <= 40
    }
    return eligible.intersection(frames(z, folder, "depth")[1])


def clip_mask(views, excluded):
    drop, src = fuse(views)
    drop[(src & (src - 1)) == 0] = np.nan
    drop[excluded] = np.nan
    if np.isfinite(drop).mean() <= 0.25:
        return None
    return np.where(np.isfinite(drop), np.rint(drop * 100), -32768).astype("<i2")


def export_clip(root, maps, out, name, cameras):
    paths = {s: root / "video" / f"{name}__{s}__depth.zip" for s in cameras}
    if len(paths) != 4 or not all(p.is_file() for p in paths.values()):
        return None
    row = json.loads((out / (name + ".json")).read_text())
    if not row["maps"]:
        return None
    with np.load(maps / (name + ".npz")) as calib:
        ref_ids = calib["frame"][:3]
        alignment = (calib["rotation"], calib["offset"], None)
        height = json.loads(str(calib["stats"]))["height"]
    common = set(row["ids"])
    for serial, path in paths.items():
        with zipfile.ZipFile(path) as z:
            common.intersection_update(aligned_ids(z, f"{name}/d405_{serial}/"))
    ids = sorted(common)
    if not ids:
        return None

    def view(s):
        folder = f"{name}/d405_{s}/"
        world = json.loads((root / "calibration" / f"d405_world_{s}.json").read_text())
        with (
            zipfile.ZipFile(paths[s]) as clip,
            zipfile.ZipFile(root / "samples" / (name + ".zip")) as sample,
        ):
            camera = json.loads(clip.read(folder + "d455.json"))
            if (
                str(camera["serial"]) != s
                or str(world["serial"]) != s
                or camera != json.loads(sample.read(folder + "d455.json"))
            ):
                raise ValueError("Inconsistent capture metadata")

            def heightmap(archive, k):
                raw = archive.read(folder + f"depth/{k:09d}.png")
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), -1)
                return project(
                    image, camera, world, alignment, (height - 30, height + 4), stride=2
                )

            ref = median(np.stack([heightmap(sample, k) for k in ref_ids]))
            ref[abs(ref - height) > 5] = np.nan
            return np.stack([ref - heightmap(clip, k) for k in ids])

    views = np.stack([view(s) for s in cameras], axis=1)
    excluded = footprint(name.split("_")[1], row["xy"])
    selected = []
    values = []
    for i, v in zip(ids, views):
        a = clip_mask(v, np.zeros_like(excluded) if i in ref_ids else excluded)
        if a is None:
            continue
        original = row["maps"].get(str(i))
        if original is not None and not np.array_equal(original, a):
            raise ValueError(f"Disagreement in {name} at frame {i}")
        selected.append(i)
        values.append(a)
    if not selected:
        return None
    file = name + "-observed.bin"
    np.stack(values).astype("<i2").tofile(out / file)
    return {"file": file, "ids": selected}


def append_clips(root, maps, out):
    cv2.setNumThreads(1)
    p = out / "media.json"
    meta = json.loads(p.read_text())
    clips = {}
    for name in meta["sessions"]:
        result = export_clip(root, maps, out, name, meta["cameras"])
        if result:
            clips[name] = result
            print("measured clip", name, len(result["ids"]), flush=True)
    meta["observed"] = clips
    p.write_text(json.dumps(meta))


if __name__ == "__main__":
    import sys

    append_clips(*map(Path, sys.argv[1:]))
