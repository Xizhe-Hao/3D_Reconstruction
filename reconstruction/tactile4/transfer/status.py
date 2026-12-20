"""Publish only aggregate byte counts and verified session counts to a loopback viewer."""

import argparse
import ast
import csv
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

PROBE = """
import json, sys
from pathlib import Path
d=Path(sys.argv[1])
if not d.is_dir():raise FileNotFoundError()
files={p.name:p.stat().st_size for p in (d/'sessions').iterdir() if p.is_file() and (p.suffix=='.zip' or p.name.endswith('.part'))}
depth=[p.stem for p in (d/'depth').glob('*.zip')]
print(json.dumps([files,depth]))
"""


def progress(inventory, rows, files, verified):
    frames = {row["folder"] + ".zip": int(row["tactile_frames"]) for row in rows}
    zipped = set(frames) - set(inventory["missing"])
    if len(zipped) != inventory["count"]:
        raise ValueError("Unexpected archive inventory")
    known = inventory["bytes"]
    est = round(known * sum(frames.values()) / sum(frames[n] for n in zipped))
    sizes = {}
    for key, size in files.items():
        if key.startswith(".") and key.endswith(".part"):
            key = key[1:].rsplit(".", 2)[0]
        if key in frames:
            sizes[key] = max(sizes.get(key, 0), size)

    def count(prefix):
        return sum(prefix + "/" + name in verified for name in frames)

    return {
        "estimate": est,
        "known": known,
        "zipBytes": sum(sizes.get(k, 0) for k in zipped),
        "bytes": sum(sizes.values()),
        "complete": count("sessions"),
        "signals": count("signals"),
        "samples": count("samples"),
        "groups": len(rows),
    }


def renewing(path):
    if not path.is_file():
        return False
    with path.open("r") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def depth_summary(index, files, depth, receipts, events):
    made = set(depth) | {k[:-4] for k in files if k.endswith(".zip")}
    count = {k: (n if k in made else 0) for k, n in index.items()}
    for line in events:
        if not line.strip():
            continue
        try:
            event = json.loads(line.split(" ", 2)[-1])
        except json.JSONDecodeError:
            continue
        name = event.get("name")
        if name not in count:
            continue
        if event["event"] == "progress":
            count[name] = max(count[name], min(event["frames"], index[name]))
    received = sum(
        f"depth/{n}.zip" in receipts or f"sessions/{n}.zip" in receipts for n in index
    )
    return {
        "frames": sum(count.values()),
        "expected": sum(index.values()),
        "packed": sum(n in made for n in index),
        "received": received,
    }


def snapshot(a):
    event = next(
        x
        for x in (a.logs / "afs-progress.log").read_text().splitlines()[::-1]
        if "'event': 'inventory'" in x
    )
    inventory = ast.literal_eval(event.split(" AFS ")[1])
    with a.csv.open() as f:
        rows = list(csv.DictReader(f))
    receipts = {
        json.loads(x)["name"]
        for x in (a.logs / "receipts.jsonl").read_text().splitlines()
        if x.strip()
    }
    files, depth = json.loads(
        subprocess.run(
            [
                "ssh",
                "-oBatchMode=yes",
                "-oConnectTimeout=8",
                "-T",
                a.host,
                "python3",
                "-I",
                "-",
                a.root,
            ],
            input=PROBE,
            text=True,
            capture_output=True,
            timeout=22,
            check=True,
        ).stdout
    )
    obj = progress(inventory, rows, files, receipts)
    index = a.logs / "depth-index.json"
    log = a.logs / "depth-progress.log"
    if index.exists() and log.exists() and (a.logs / ".depth-mode").exists():
        obj["depth"] = depth_summary(
            json.loads(index.read_text()),
            files,
            depth,
            receipts,
            log.read_text().splitlines(),
        )
    obj["time"] = int(time.time())
    temp = a.out.with_suffix(".tmp")
    temp.write_text(json.dumps(obj))
    temp.replace(a.out)
    print(obj, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    for key in ("logs", "csv", "out"):
        ap.add_argument(key, type=Path)
    ap.add_argument("host")
    ap.add_argument("root")
    ap.add_argument("--minutes", type=int, default=0)
    ap.add_argument("--while-active", action="store_true")
    a = ap.parse_args()
    until = time.monotonic() + 60 * a.minutes
    while True:
        try:
            snapshot(a)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(type(exc).__name__, flush=True)
        if time.monotonic() >= until and not (
            a.while_active and renewing(a.logs / ".oauth-run.lock")
        ):
            break
        time.sleep(60)
