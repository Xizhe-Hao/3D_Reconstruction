import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
from rgbd import scan

SITE = Path("site")
OLD = Path(os.environ["REF"]) / "site/replay"


def scan_one(n):
    cv2.setNumThreads(1)
    saved = json.loads((OLD / "scans.json").read_text())
    if n in saved:
        for f in ["-albedo.png", "-height.f32", "-wall.f32"]:
            shutil.copy(OLD / (n + f), SITE)
        return saved[n]
    return scan(n, SITE)


if __name__ == "__main__":
    names = [
        n
        for n, m in json.loads(Path("quality.json").read_text()).items()
        if m["part"] in ["val", "test"]
    ]
    with ProcessPoolExecutor(4) as p:
        results = dict(zip(names, p.map(scan_one, names)))
    (SITE / "scans.json").write_text(json.dumps(results, allow_nan=False))
    shutil.copytree(OLD / "vendor", SITE / "vendor", dirs_exist_ok=True)
