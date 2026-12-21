"""Download and verify unpacked sessions not already in the archive folder."""

import csv
import fcntl
import hashlib
import os
import re
import resource
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from drive_fetch import CANCEL, FOLDER, Stop, digest, emit, listing
from sample_drive import download


def child(client, items, name):
    if items[name]["mimeType"] != FOLDER:
        raise Stop("invalid subdirectory")
    return listing(client, items[name]["id"])


def plan(client, entry, serials):
    if entry["mimeType"] != FOLDER:
        raise Stop("session must be a folder")
    top = listing(client, entry["id"])
    items = {}

    def include(name, item):
        if (
            not re.fullmatch(r"[A-Za-z0-9_. ()+\-/]+", name)
            or ".." in name
            or name.startswith("/")
        ):
            raise Stop("unsafe path")
        if item["mimeType"].startswith("application/vnd.google-apps.") or not item.get(
            "capabilities", {}
        ).get("canDownload"):
            raise Stop("not a downloadable file")
        if (
            not re.fullmatch("[a-f0-9]{32}", item.get("md5Checksum", ""))
            or not 0 < int(item["size"]) <= 12 * 1024**2
        ):
            raise Stop("unverified source")
        items[name] = item

    for name in ["sensor_raw.csv", "sensor_timing.csv", "session.json"]:
        include(name, top[name])
    force = child(client, top, "force_alignment")
    for name, row in force.items():
        if name.endswith((".csv", ".json", ".png")):
            include("force_alignment/" + name, row)
    if "force_alignment/force_labels.csv" not in items:
        raise Stop("missing force labels")
    for serial in serials:
        cam = child(client, top, serial)
        for name in ["d455.json", "frames.csv"]:
            include(serial + "/" + name, cam[name])
        for sub, ext in [("color", ".jpg"), ("depth", ".png")]:
            frames = child(client, cam, sub)
            for name, item in frames.items():
                if re.fullmatch(r"\d{9}" + re.escape(ext), name):
                    include(serial + "/" + sub + "/" + name, item)
    return items


def checked_pack(folder, items, target, serials):
    for serial in serials:
        with (folder / serial / "frames.csv").open(encoding="utf-8-sig") as f:
            ids = {int(row["capture_sequence_index"]) for row in csv.DictReader(f)}
        if not ids:
            raise Stop("missing frame list")
        for sub, ext in [("color", ".jpg"), ("depth", ".png")]:
            actual = {
                int(Path(k).stem) for k in items if k.startswith(f"{serial}/{sub}/")
            }
            if ids != actual:
                raise Stop("camera file list differs from frames.csv")
    pending = target.with_suffix(".building")
    with zipfile.ZipFile(pending, "w", allowZip64=True) as out:
        for rel, item in sorted(items.items()):
            src = folder / rel
            if (
                src.is_symlink()
                or src.resolve() != src
                or digest(src) != item["md5Checksum"]
            ):
                raise Stop("member mismatch")
            out.write(src, folder.name + "/" + rel)
    with zipfile.ZipFile(pending) as z:
        if z.testzip() or len(z.infolist()) != len(items):
            raise Stop("failed archive check")
    os.link(pending, target)
    pending.unlink()


def run(root, parent, access):
    lock = (root / ".loose.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    local = threading.local()

    def client():
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.headers["Authorization"] = "Bearer " + access
        return local.session

    top = listing(client(), parent)
    loose = child(client(), child(client(), top, "share_press_20261215"), "sessions")
    packed = child(client(), child(client(), top, root.name), "sessions")
    with (root / "sessions.csv").open(encoding="utf-8-sig") as f:
        names = {r["folder"] for r in csv.DictReader(f)}
    serials = sorted(
        "d405_" + p.stem.split("_")[-1]
        for p in (root / "calibration").glob("d405_world_*.json")
    )
    if len(serials) != 4:
        raise Stop("need four camera calibrations")
    names = sorted(s for s in names if s + ".zip" not in packed)
    emit("loose_inventory", count=len(names))
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name not in loose:
            raise Stop("missing session")
        key = "sessions/" + name + ".zip"
        target = root / key
        if not target.exists():
            folder = root / "loose" / name
            if folder.resolve() != folder:
                raise Stop("unexpected destination")
            folder.mkdir(exist_ok=True, parents=True)
            items = plan(client(), loose[name], serials)
            emit(
                "planned",
                name=name,
                files=len(items),
                bytes=sum(int(v["size"]) for v in items.values()),
            )

            def one(rel):
                if CANCEL.is_set():
                    return False
                item = items[rel]
                path = folder / rel
                if path.resolve() != path:
                    raise Stop("invalid path")
                if path.exists() and digest(path) == item["md5Checksum"]:
                    return True
                path.parent.mkdir(parents=True, exist_ok=True)
                for attempt in range(4):
                    if CANCEL.is_set():
                        return False
                    try:
                        data = download(client(), item, 0, int(item["size"]))
                        if hashlib.md5(data).hexdigest() != item["md5Checksum"]:
                            raise Stop("drive checksum")
                        tmp = path.with_suffix(path.suffix + ".part")
                        tmp.write_bytes(data)
                        os.replace(tmp, path)
                        return True
                    except Exception:
                        if attempt == 3:
                            return False
                        time.sleep(2**attempt)

            with ThreadPoolExecutor(6) as pool:
                success = 0
                for index, valid in enumerate(pool.map(one, sorted(items)), 1):
                    success += valid
                    if index % 500 == 0:
                        emit(
                            "loose_files", name=name, verified=success, total=len(items)
                        )
            if CANCEL.is_set():
                return 41
            if success != len(items):
                return 42
            checked_pack(folder, items, target, serials)
        emit("ready", name=key, bytes=target.stat().st_size)
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        sys.exit(
            run(Path(sys.argv[1]).resolve(), sys.argv[2], sys.stdin.readline().strip())
        )
    except Exception as e:
        emit("error", reason=str(e) if isinstance(e, Stop) else type(e).__name__)
        sys.exit(41 if CANCEL.is_set() else 1)
