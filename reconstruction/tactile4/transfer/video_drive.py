"""Read contiguous verified camera clips from stored Drive ZIPs, no account on disk."""

import fcntl
import os
import resource
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from drive_fetch import CANCEL, FOLDER, Stop, emit, listing
from sample_drive import Archived, download, pack


def region(reader, client, item, files):
    entries = sorted(
        [reader.z.getinfo(name) for name in files], key=lambda x: x.header_offset
    )
    if not entries or any(
        e.compress_type != zipfile.ZIP_STORED or e.file_size > 3 * 1024**2
        for e in entries
    ):
        raise Stop("unexpected camera layout")
    first = entries[0].header_offset
    end = min(
        int(item["size"]), entries[-1].header_offset + entries[-1].file_size + 2048
    )
    if end - first > 96 * 1024**2:
        raise Stop("range too large")
    data = bytearray()
    for start in range(first, end, 8 * 1024**2):
        data.extend(download(client, item, start, min(end, start + 8 * 1024**2)))
    # The ZipFile reader checks the header, length and CRC of each selected frame.
    r = reader.z.fp
    r.start, r.end, r.buf = first, end, data
    return {name: reader.z.read(name) for name in files}


def run(root, folder, access):
    lock = (root / ".clip.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def connect():
        c = requests.Session()
        c.headers.update({"Authorization": "Bearer " + access})
        return c

    with connect() as session:
        directory = listing(session, folder)["sessions"]
        if directory["mimeType"] != FOLDER:
            raise Stop("expected sessions")
        archives = listing(session, directory["id"])
    serials = sorted(
        p.stem.split("_")[-1] for p in (root / "calibration").glob("d405_world_*.json")
    )
    if len(serials) != 4:
        raise Stop("missing calibration")
    status = []
    for name, center in [
        ("B_A1_r2-right", 1567),
        ("B_A1_gap-center", 1634),
        ("B_A1_r4c3-single", 1604),
        ("B_B3_offset", 1753),
        ("B_D3_offset", 1599),
    ]:
        if CANCEL.is_set():
            return 41
        item = archives[name + ".zip"]
        with connect() as client:
            reader = Archived(client, item, name)
            archive_index = reader.z.namelist()

        def camera(
            arg, name=name, center=center, item=item, archive_index=archive_index
        ):
            serial, kind = arg
            key = f"video/{name}__{serial}__{kind}.zip"
            dest = root / key
            if dest.exists():
                emit("ready", name=key, bytes=dest.stat().st_size)
                return True
            cam = f"{name}/d405_{serial}/"
            ext = "jpg" if kind == "color" else "png"
            indices = set(archive_index)
            files = [
                cam + f"{kind}/{i:09d}.{ext}"
                for i in range(center - 30, center + 83)
                if cam + f"{kind}/{i:09d}.{ext}" in indices
            ]
            for attempt in range(3):
                if CANCEL.is_set():
                    return False
                try:
                    with connect() as client:
                        current = Archived(client, item, name)
                        selected = region(current, client, item, files)
                        for extra in ("frames.csv", "d455.json"):
                            selected[cam + extra] = current.z.read(cam + extra)
                        pack(root, key, selected)
                    return True
                except (OSError, KeyError, Stop, ValueError, zipfile.BadZipFile) as e:
                    if attempt == 2:
                        emit(
                            "error",
                            name=key,
                            reason=str(e) if isinstance(e, Stop) else type(e).__name__,
                        )
            return False

        with ThreadPoolExecutor(4) as pool:
            status.extend(
                pool.map(camera, [(c, k) for k in ["color", "depth"] for c in serials])
            )
    return 41 if CANCEL.is_set() else (0 if all(status) else 42)


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        sys.exit(
            run(Path(sys.argv[1]).resolve(), sys.argv[2], sys.stdin.readline().strip())
        )
    except Exception as e:  # noqa: BLE001 - never leak URLs or request details
        emit("error", reason=str(e) if isinstance(e, Stop) else type(e).__name__)
        sys.exit(41 if CANCEL.is_set() else 1)
