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
print(json.dumps({p.name:p.stat().st_size for p in (d/'sessions').iterdir() if p.is_file() and (p.suffix=='.zip' or p.name.endswith('.part'))}))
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
    files = json.loads(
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
