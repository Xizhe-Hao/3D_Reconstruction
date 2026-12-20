"""Export real frame-indexed camera evidence for the campaign viewer."""

import argparse
import csv
import io
import json
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np


def movie(z, keys, dest):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-threads",
        "1",
        "-f",
        "image2pipe",
        "-framerate",
        "6",
        "-vcodec",
        "mjpeg",
        "-i",
        "pipe:0",
        "-vf",
        "scale=640:360",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-threads",
        "2",
        "-g",
        "6",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for key in keys:
            proc.stdin.write(z.read(key))
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("movie export failed")
    video = cv2.VideoCapture(str(dest))
    try:
        if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(keys):
            raise ValueError("Missing encoded frame")
    finally:
        video.release()


def frames(z, folder, kind):
    ext = ".jpg" if kind == "color" else ".png"
    valid = {
        int(r["capture_sequence_index"])
        for r in csv.DictReader(
            io.StringIO(z.read(folder + "frames.csv").decode("utf-8-sig"))
        )
    }
    paths = sorted(
        k for k in z.namelist() if k.startswith(folder + kind + "/") and k.endswith(ext)
    )
    ids = [int(Path(p).stem) for p in paths]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= valid:
        raise ValueError("Unaligned frames")
    return paths, ids


def build(root, out):
    cv2.setNumThreads(1)
    info = json.loads((out / "index.json").read_text())
    cameras = sorted(
        p.stem.split("_")[-1] for p in (root / "calibration").glob("d405_world_*.json")
    )
    if len(cameras) != 4:
        raise ValueError("Expected 4 D405 cameras")
    assets = {"cameras": cameras, "sessions": {}}
    for name in info["sessions"]:
        cams = assets["sessions"][name] = {}
        for serial in cameras:
            folder = name + "/d405_" + serial + "/"
            key = name + "__" + serial
            rec = cams[serial] = {}
            samples = root / "samples" / (name + ".zip")
            if samples.exists():
                with zipfile.ZipFile(samples) as z:
                    for kind in ["color", "depth"]:
                        paths, ids = frames(z, folder, kind)
                        rec[kind] = {}
                        for p, i in zip(paths, ids):
                            im = cv2.imdecode(np.frombuffer(z.read(p), np.uint8), -1)
                            if kind == "depth":
                                if im.dtype != np.uint16:
                                    raise ValueError("Wrong depth format")
                                rgb = cv2.applyColorMap(
                                    np.clip(
                                        (im.astype("f") - 650) * 0.125, 0, 255
                                    ).astype("uint8"),
                                    cv2.COLORMAP_VIRIDIS,
                                )
                                rgb[im == 0] = 0
                                im = rgb
                            file = f"{key}-{kind}-{i}.jpg"
                            if not cv2.imwrite(
                                str(out / file),
                                cv2.resize(
                                    im, (512, 288), interpolation=cv2.INTER_AREA
                                ),
                            ):
                                raise OSError(file)
                            rec[kind][i] = file
            clip = root / "video" / (key + "__color.zip")
            if clip.exists():
                with zipfile.ZipFile(clip) as z:
                    paths, ids = frames(z, folder, "color")
                    file = key + ".mp4"
                    movie(z, paths, out / file)
                    rec["clip"] = {"ids": ids, "file": file, "fps": 6}
                print(file, len(ids), flush=True)
    (out / "media.json").write_text(json.dumps(assets))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    build(args.root, args.out)
