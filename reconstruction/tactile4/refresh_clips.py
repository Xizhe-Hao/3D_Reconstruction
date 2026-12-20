"""Publish only derived replay files, tracking verified camera and keyframe receipts."""

import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path


def counts(log):
    files = {
        json.loads(line)["name"]
        for line in log.read_text().splitlines()
        if line.strip()
    }
    return tuple(
        sum(k.startswith(kind + "/") and k.endswith(".zip") for k in files)
        for kind in ("samples", "video")
    )


def active(path):
    with path.open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def update(host, base, dest, train, initial=False):
    args = [
        "ssh",
        "-oBatchMode=yes",
        "-oConnectTimeout=12",
        "-oStrictHostKeyChecking=yes",
        "-T",
        host,
    ]
    run = "runs/controls-v3/site"
    cmd = f"""set -e
umask 077
cd {shlex.quote(base)}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
d=raw/press_20261214_four_d405_zips
exec 8>runs/controls-v3/.update.lock
flock -n 8
"""
    if train:
        cmd += f"""nice -n 15 python3 analysis-clip/surface.py "$d" derived/maps
nice -n 15 python3 analysis-clip/controller.py "$d" derived/maps runs/campaign-shared-v1/shared.pt {run}
"""
    cmd += f"""nice -n 15 python3 analysis-clip/rig_media.py "$d" {run}
nice -n 15 python3 analysis-clip/continuous.py "$d" derived/maps {run}
"""
    subprocess.run([*args, "bash -s"], input=cmd, text=True, check=True, timeout=750)
    ls = subprocess.check_output(
        [*args, "cd " + shlex.quote(base + "/" + run) + " && ls -1"],
        timeout=30,
        text=True,
    )
    names = [name for name in ls.splitlines() if name != "tiles"]
    if not {"media.json", "index.json", "kernel.bin"} <= set(names):
        raise ValueError("Incomplete export")
    for name in sorted(names, key=lambda s: s in ("index.json", "media.json")):
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:bin|json|jpg|mp4)", name):
            raise ValueError("Unexpected file")
        file = dest / name
        if file.exists() and (
            name.endswith((".jpg", ".mp4", "-observed.bin"))
            or (not train and not initial and name != "media.json")
        ):
            continue
        tmp = file.with_suffix(file.suffix + ".new")
        with tmp.open("wb") as f:
            subprocess.run(
                [*args, "cat " + shlex.quote(base + "/" + run + "/" + name)],
                stdout=f,
                check=True,
                timeout=90,
            )
        if not tmp.stat().st_size:
            raise ValueError("Empty file")
        if name.endswith(".json"):
            meta = json.loads(tmp.read_text())
            if name == "media.json" and (dest / "tiles").is_dir():
                for key, cams in meta["sessions"].items():
                    for serial, cam in cams.items():
                        prefix = f"{key}-{serial}-"
                        cam["clipDepth"] = {
                            p.stem[len(prefix) :]: "tiles/" + p.name
                            for p in (dest / "tiles").glob(prefix + "*.jpg")
                            if p.stem[len(prefix) :].isdigit()
                        }
                tmp.write_text(json.dumps(meta))
        tmp.replace(file)


def watch(a):
    prev = (0, 0)
    model_n = a.initial
    while True:
        try:
            current = counts(a.logs / "receipts.jsonl")
            if current != prev:
                train = model_n == 0 or current[0] == 62 and model_n < 62
                update(a.host, a.base, a.dest, train, initial=prev == (0, 0))
                if train:
                    model_n = current[0]
                prev = current
                print("Published", prev, flush=True)
            if current == (62, 40) or not active(a.logs / ".oauth-run.lock") or a.once:
                return
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if a.once or not active(a.logs / ".oauth-run.lock"):
                raise
            print("Temporary export failure", type(exc).__name__, flush=True)
        time.sleep(60)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    for arg in ("host", "base"):
        ap.add_argument(arg)
    for arg in ("logs", "dest"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--initial", type=int, default=0)
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    with (a.logs / ".replay-update.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        watch(a)
