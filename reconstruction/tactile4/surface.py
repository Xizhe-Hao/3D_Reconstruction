"""Reconstruct synchronized keyframes without extracting the original archives."""

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from reconstruct import fuse, median, project
from register import pose


def reconstruct(path, calibration, out):
    cv2.setNumThreads(1)
    with zipfile.ZipFile(path) as z:
        cams = sorted({k.split("/")[1] for k in z.namelist() if "/d405_" in k})
        if len(cams) != 4:
            raise ValueError("Incomplete cameras")
        frames = sorted(
            int(Path(k).stem) for k in z.namelist() if "/" + cams[0] + "/depth/" in k
        )
        if len(frames) < 4:
            raise ValueError("No loaded frames")

        def read(cam, rel):
            return z.read(path.stem + "/" + cam + "/" + rel)

        def decode(cam, rel):
            return cv2.imdecode(np.frombuffer(read(cam, rel), np.uint8), -1)

        def dep(cam, k):
            return decode(cam, f"depth/{k:09d}.png")

        worlds = {
            cam: json.loads(
                (
                    calibration / (cam.replace("d405_", "d405_world_") + ".json")
                ).read_text()
            )
            for cam in cams
        }
        first = [
            (decode(c, f"color/{frames[0]:09d}.jpg"), dep(c, frames[0]), worlds[c])
            for c in cams
        ]
        align, stats = pose(first)
        height = stats["height"]
        views = []
        for cam in cams:
            c = json.loads(read(cam, "d455.json"))
            if str(c["serial"]) != cam[5:] or str(worlds[cam]["serial"]) != cam[5:]:
                raise ValueError("Camera mismatch")
            h = np.stack(
                [
                    project(
                        dep(cam, k),
                        c,
                        worlds[cam],
                        align,
                        (height - 30, height + 4),
                        stride=2,
                    )
                    for k in frames
                ]
            )
            ref = median(h[:3])
            ref[abs(ref - height) > 5] = np.nan
            views.append(ref - h)
        views = np.stack(views).transpose(1, 0, 2)
        drop, source = map(np.stack, zip(*(fuse(d) for d in views)))
        stats["coverage"] = float(np.mean(source[3:] != 0))
        stats["multi"] = float(np.mean((source[3:] & (source[3:] - 1)) != 0))
        stats["rest_mae"] = float(np.nanmean(abs(drop[:3])))
        stats["peak_mm"] = round(float(np.nanpercentile(drop[3:], 99.9)), 2)
        stats["name"] = path.stem
        out.mkdir(exist_ok=True, parents=True)
        tmp = out / (path.stem + ".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                frame=frames,
                drop=drop,
                source=source,
                views=views.astype("f2"),
                cameras=cams,
                rotation=align[0],
                offset=align[1],
                stats=json.dumps(stats),
            )
        tmp.replace(out / (path.stem + ".npz"))
        return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--session")
    args = p.parse_args()
    for path in sorted((args.root / "samples").glob("*.zip")):
        if args.session and path.stem != args.session:
            continue
        if not args.session and (args.dest / (path.stem + ".npz")).exists():
            continue
        try:
            result = reconstruct(path, args.root / "calibration", args.dest)
            print(json.dumps(result), flush=True)
        except Exception as e:
            print(path.stem, type(e).__name__, str(e)[:120], flush=True)
