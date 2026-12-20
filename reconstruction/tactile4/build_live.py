"""Run on the destination after verified packages arrive. No cloud or account access."""

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

from campaign import fit, load
from report import export
from surface import reconstruct


def update(root, work, maps):
    seen = set()
    saved = work / "latest.json"
    if saved.exists():
        seen = set(json.loads(saved.read_text())["seen"])
    for path in sorted((root / "samples").glob("*.zip")):
        target = maps / (path.stem + ".npz")
        if not target.exists() and path.stem not in failed:
            try:
                print(
                    json.dumps(reconstruct(path, root / "calibration", maps)),
                    flush=True,
                )
            except Exception as e:
                failed.add(path.stem)
                print("Excluded", path.name, type(e).__name__, str(e)[:100], flush=True)
    present = set(p.stem for p in maps.glob("*.npz"))
    if not present - seen:
        return
    if (
        len(seen) >= 6
        and len(present - seen) < 5
        and len(present) < 62
        and time.time() - saved.stat().st_mtime < 420
    ):
        return
    groups = load(root, maps)
    if sum(len(v) for v in groups.values()) != 60:
        return
    n = {k: sum(bool(a[-1]) for a in v) for k, v in groups.items()}
    if not n["test"] or not n["train"]:
        return
    print("Session counts with surfaces", n, flush=True)
    stage = work / ("snapshot-%02d" % len(present))
    report = fit(groups, stage, steps=600 if n["train"] < 12 else 1200)
    # Re-read only the fixed set of already reconstructed labels for reproducibility.
    summary = dict(
        seen=sorted(present),
        surface_sessions=n,
        selected=report["selected"],
        snapshot=stage.name,
    )
    export(root, [stage], work / "replay.tmp", maps)
    os.replace(work / "replay.tmp", work / "replay.html")
    (work / "latest.tmp").write_text(json.dumps(summary, indent=2))
    os.replace(work / "latest.tmp", saved)
    print("Published", stage.name, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("--minutes", type=float, default=0)
    a = p.parse_args()
    os.umask(0o077)
    a.work.mkdir(parents=True, exist_ok=True)
    a.maps.mkdir(parents=True, exist_ok=True)
    lock = (a.work / "controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    failed = set()
    end = time.monotonic() + 60 * a.minutes
    while True:
        update(a.root, a.work, a.maps)
        if time.monotonic() >= end or len(list(a.maps.glob("*.npz"))) == 62:
            break
        time.sleep(25)
