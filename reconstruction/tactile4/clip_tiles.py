"""Generate lightweight previews from existing verified 16-bit clip depth."""

import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from continuous import aligned_ids


def preview(image):
    if image is None or image.dtype != np.uint16 or image.ndim != 2:
        raise ValueError("Expected a uint16 camera frame")
    scaled = cv2.resize(image, (384, 216), interpolation=cv2.INTER_NEAREST)
    rgb = cv2.applyColorMap(
        np.clip((scaled.astype("f") - 650) * 0.125, 0, 255).astype("uint8"),
        cv2.COLORMAP_VIRIDIS,
    )
    rgb[scaled == 0] = 0
    return rgb


def export(root, out):
    cv2.setNumThreads(1)
    media = json.loads((out / "media.json").read_text())
    tiles = out / "tiles"
    tiles.mkdir(exist_ok=True)
    for name, cams in media["sessions"].items():
        for serial, rec in cams.items():
            source = root / "video" / f"{name}__{serial}__depth.zip"
            if not source.is_file():
                continue
            folder = f"{name}/d405_{serial}/"
            with zipfile.ZipFile(source) as z:
                rec["clipDepth"] = {}
                for i in sorted(aligned_ids(z, folder)):
                    frame = tiles / f"{name}-{serial}-{i}.jpg"
                    if not frame.is_file():
                        raw = z.read(folder + f"depth/{i:09d}.png")
                        thumb = preview(cv2.imdecode(np.frombuffer(raw, np.uint8), -1))
                        if not cv2.imwrite(
                            str(frame), thumb, [cv2.IMWRITE_JPEG_QUALITY, 83]
                        ):
                            raise OSError("image write")
                    rec["clipDepth"][i] = "tiles/" + frame.name
    tmp = out / "media.pending"
    tmp.write_text(json.dumps(media))
    tmp.replace(out / "media.json")


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
