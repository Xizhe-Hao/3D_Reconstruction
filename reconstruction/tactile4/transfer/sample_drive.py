"""Priority access to tactile traces and selected depth frames without full archives."""

import csv
import hashlib
import io
import re
import sys
import os
import fcntl
import resource
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import requests
from drive_fetch import API, FOLDER, Stop, CANCEL, emit, listing, request

META = ["sensor_raw.csv", "session.json", "force_alignment/force_labels.csv"]
CAM_META = ["frames.csv", "d455.json"]
MIB = 1024**2


def download(client, item, start, end):
    size = int(item["size"])
    if (
        item["mimeType"].startswith("application/vnd.google-apps.")
        or not item.get("capabilities", {}).get("canDownload")
        or not re.fullmatch("[a-zA-Z0-9_-]+", item["id"])
        or not 0 <= start < end <= size
        or end - start > 12 * MIB
    ):
        raise Stop("invalid file range")
    with request(
        client,
        API + "/" + item["id"],
        dict(alt="media", supportsAllDrives="true"),
        headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
        stream=True,
    ) as r:
        if r.status_code == 206:
            if r.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{size}":
                raise Stop("range mismatch")
        elif start or end != size:
            raise Stop("ignored range")
        body = r.raw.read(end - start + 1)
        if len(body) != end - start:
            raise Stop("short body")
        return body


class Ranges(io.RawIOBase):
    """Read the central directory once and coalesce ZIP local headers + data."""

    def __init__(self, client, item):
        self.client, self.item = client, item
        self.size = int(item["size"])
        self.pos = 0
        self.start = self.size
        self.end = self.size
        self.buf = b""
        self.tail = max(0, self.size - 4 * MIB)
        self.footer = download(client, item, self.tail, self.size)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, self.size][whence] + offset
        if self.pos < 0:
            raise ValueError("bad seek")
        return self.pos

    def read(self, n=-1):
        start = self.pos
        end = min(self.size, self.size if n < 0 else start + n)
        if end <= start:
            return b""
        if start >= self.tail:
            data = self.footer[start - self.tail : end - self.tail]
        else:
            if not self.start <= start < end <= self.end:
                self.start, self.end = (
                    start,
                    min(self.size, max(start + 768 * 1024, end)),
                )
                self.buf = download(self.client, self.item, self.start, self.end)
            data = self.buf[start - self.start : end - self.start]
        self.pos = end
        return data


class Archived:
    def __init__(self, client, item, session):
        self.prefix = session + "/"
        self.z = zipfile.ZipFile(Ranges(client, item))

    def names(self, path):
        pre = self.prefix + path + "/"
        return {p[len(pre) :] for p in self.z.namelist() if p.startswith(pre)}

    def read(self, path):
        entry = self.z.getinfo(self.prefix + path)
        if entry.file_size > 10 * MIB or entry.compress_type != zipfile.ZIP_STORED:
            raise Stop("unexpected member")
        return self.z.read(entry)


class Loose:
    def __init__(self, client, item):
        self.client, self.folders = client, {"": item}
        self.cache = {}

    def contents(self, path):
        if path not in self.cache:
            if path:
                base, _, name = path.rpartition("/")
                self.folders[path] = self.contents(base)[name]
            entry = self.folders[path]
            if entry["mimeType"] != FOLDER:
                raise Stop("unexpected folder")
            self.cache[path] = listing(self.client, entry["id"])
        return self.cache[path]

    def names(self, path):
        return set(self.contents(path))

    def read(self, path):
        base, _, name = path.rpartition("/")
        item = self.contents(base)[name]
        b = download(self.client, item, 0, int(item["size"]))
        if hashlib.md5(b).hexdigest() != item["md5Checksum"]:
            raise Stop("md5")
        return b


def key_frames(labels, common):
    rows = list(csv.DictReader(io.StringIO(labels.decode("utf-8-sig"))))
    vals = {
        int(r["frame_index"]): float(r["load_N"]) for r in rows if r["load_N"].strip()
    }
    ordered = sorted(common)
    if len(ordered) < 30:
        raise Stop("too few shared frames")
    rest = [ordered[i] for i in (0, 4, 8)]
    candidates = [k for k in ordered[15:] if vals.get(k, 0) > 1]
    if not candidates:
        raise Stop("no load")
    peak = max(vals[k] for k in candidates)
    active = []
    for level in [1, 0.25, 0.5, 0.75, 0.15, 0.35, 0.6, 0.9]:
        options = [k for k in candidates if all(abs(k - j) > 24 for j in active)]
        if not options:
            break

        def cost(k):
            around = [vals.get(k + t, 0.0) for t in (-3, -1, 0, 1, 3)]
            return abs(median(around) - peak * level) + 0.8 * (
                max(around) - min(around)
            )

        active.append(min(options, key=cost))
    return rest + sorted(active)


def pack(root, key, members):
    dest = root / key
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w") as z:
        for name, buf in sorted(members.items()):
            z.writestr(zipfile.ZipInfo(name), buf)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():
            raise Stop("pack checksum")
    os.replace(tmp, dest)
    emit("ready", name=key, bytes=dest.stat().st_size)


def run(root, parent, access):
    lock = (root / ".samples.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sessions = [r["folder"] for r in csv.DictReader((root / "sessions.csv").open())]
    if not all(re.fullmatch("[A-Za-z0-9_-]+", s) for s in sessions):
        raise Stop("unexpected name")
    cams = sorted(
        x.stem.replace("d405_world_", "d405_")
        for x in (root / "calibration").glob("d405_world_*.json")
    )
    if len(cams) != 4:
        raise Stop("calibration")
    local = threading.local()

    def client():
        if not hasattr(local, "client"):
            local.client = requests.Session()
            local.client.headers.update({"Authorization": "Bearer " + access})
        return local.client

    def sub(items, k):
        if items[k]["mimeType"] != FOLDER:
            raise Stop("wrong subdirectory")
        return listing(client(), items[k]["id"])

    folders = listing(client(), parent)
    packed = sub(sub(folders, root.name), "sessions")
    loose = sub(sub(folders, "share_press_20261215"), "sessions")
    mapping = {
        s: s + ".zip" in packed for s in sessions if s + ".zip" in packed or s in loose
    }
    emit(
        "coverage",
        zipped=sum(mapping.values()),
        loose=len(mapping) - sum(mapping.values()),
        missing=sorted(set(sessions) - mapping.keys()),
    )

    def handle(pair):
        stage, s = pair
        if CANCEL.is_set():
            return False
        key = stage + "/" + s + ".zip"
        if (root / key).is_file():
            emit("ready", name=key, bytes=(root / key).stat().st_size)
            return True
        for attempt in range(3):
            try:
                reader = (
                    Archived(client(), packed[s + ".zip"], s)
                    if mapping[s]
                    else Loose(client(), loose[s])
                )
                if stage == "signals":
                    pack(
                        root, key, {s + "/" + name: reader.read(name) for name in META}
                    )
                else:
                    with zipfile.ZipFile(root / "signals" / (s + ".zip")) as z:
                        members = {name: z.read(name) for name in z.namelist()}
                    common = None
                    for cam in cams:
                        for name in CAM_META:
                            path = cam + "/" + name
                            members[s + "/" + path] = reader.read(path)
                        clock = csv.DictReader(
                            io.StringIO(
                                members[s + "/" + cam + "/frames.csv"].decode(
                                    "utf-8-sig"
                                )
                            )
                        )
                        good = {
                            int(r["capture_sequence_index"])
                            for r in clock
                            if abs(float(r["dt_ms"])) <= 40
                        }
                        common = good if common is None else common & good
                    frames = key_frames(
                        members[s + "/force_alignment/force_labels.csv"], common
                    )
                    for cam in cams:
                        for folder, ext, ids in [
                            ("color", "jpg", frames[:1]),
                            ("depth", "png", frames),
                        ]:
                            for i in ids:
                                path = f"{cam}/{folder}/{i:09d}.{ext}"
                                members[s + "/" + path] = reader.read(path)
                    pack(root, key, members)
                return True
            except Exception as exc:
                if CANCEL.is_set():
                    return False
                if attempt == 2:
                    emit(
                        "error",
                        name=key,
                        reason=str(exc)
                        if isinstance(exc, Stop)
                        else type(exc).__name__,
                    )
                    return False
                time.sleep(1 + attempt)

    order = sorted(
        mapping,
        key=lambda s: (
            s[2:]
            not in [
                "A1_r1-left",
                "A1_r2-right",
                "A1_r3-left",
                "A1_r3-right",
                "A1_gap-center",
                "B1_r3-on-pads",
                "B1_r2-on-pads",
            ],
            s[2:],
            s[0],
        ),
    )
    with ThreadPoolExecutor(10) as pool:
        jobs = [("signals", s) for s in order] + [("samples", s) for s in order]
        result = list(pool.map(handle, jobs))
    if CANCEL.is_set():
        return 41
    return 0 if all(result) and len(mapping) == len(sessions) else 42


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
