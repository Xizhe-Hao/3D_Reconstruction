"""Build a standalone archive of the approved test viewer. No training directories."""

import argparse
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def files(site):
    result = {
        "index.html",
        "dashboard.css",
        "dashboard.js",
        "material.js",
        "scene.js",
        "metrics.json",
        "comparison.json",
        "cases.json",
        "scans.json",
        "volume.json",
        "data.json",
        "play/index.html",
        "play/play.js",
        "play/style.css",
        "play/solver.js",
        "play/worker.js",
        "play/viewport.js",
        "play/transducer.js",
        "play/virtual.json",
        "vendor/LICENSE",
        "vendor/build/three.module.js",
        "vendor/examples/jsm/controls/OrbitControls.js",
    }
    cases = json.loads((site / "cases.json").read_text())
    clips = json.loads((site / "data.json").read_text())["clips"]
    for n in cases:
        for s in (
            "-albedo.png",
            "-height.f32",
            "-wall.f32",
            ".seq",
            ".mpm",
            ".known.motion",
            ".posed.motion",
            ".blind.motion",
        ):
            result.add(n + s)
    for c in clips:
        if c["name"] not in cases:
            raise ValueError("Unknown test clip")
        result.add(c["name"] + "-coverage.png")
        for f in c["files"]:
            if not f["file"].startswith(c["name"] + "__") or not f["file"].endswith(
                ".mp4"
            ):
                raise ValueError("Unexpected media file")
            result.add(f["file"])
    for s in result:
        f = site / s
        if (
            not f.resolve().is_relative_to(site.resolve())
            or not f.is_file()
            or f.is_symlink()
        ):
            raise ValueError(f"Invalid asset {s}")
    return sorted(result)


def package(site, output):
    paths = files(site)
    with zipfile.ZipFile(
        output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as archive:
        for s in paths:
            archive.write(site / s, "Foam-Web-04/site/" + s)
        archive.write(HERE / "serve_demo.py", "Foam-Web-04/serve_demo.py")
        archive.write(HERE / "START.md", "Foam-Web-04/START.md")
    print(len(paths), "site files,", output.stat().st_size, "bytes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("site", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    package(args.site, args.output)
