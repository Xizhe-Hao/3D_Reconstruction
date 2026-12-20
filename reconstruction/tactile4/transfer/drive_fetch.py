"""Read a single Drive capture package via a short-lived token on stdin."""

import concurrent.futures
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import sys
import threading
import time
import requests

API = "https://www.googleapis.com/drive/v3/files"
SCOPE = "https://www.googleapis.com/auth/drive.readonly"
FOLDER = "application/vnd.google-apps.folder"
CANCEL = threading.Event()
BLOCK = 32 * 1024 * 1024
OUTPUT = threading.Lock()


class Stop(Exception):
    pass


def emit(event, **fields):
    with OUTPUT:
        print(json.dumps(dict(event=event, **fields)), flush=True)


def request(session, url, params, **kwargs):
    for i in range(5):
        if CANCEL.is_set():
            raise Stop("stopped")
        try:
            r = session.get(
                url, params=params, timeout=(15, 100), allow_redirects=False, **kwargs
            )
            if r.status_code in (200, 206):
                return r
            status = r.status_code
            r.close()
            if status == 401:
                CANCEL.set()
                raise Stop("expired")
            if status not in (429, 500, 502, 503, 504):
                raise Stop("HTTP " + str(status))
        except requests.RequestException:
            pass
        time.sleep(2**i)
    raise Stop("network")


def listing(session, folder):
    if not re.fullmatch("[a-zA-Z0-9_-]+", folder):
        raise Stop("bad id")
    params = dict(
        q=f"'{folder}' in parents and trashed=false",
        pageSize=1000,
        supportsAllDrives="true",
        includeItemsFromAllDrives="true",
        fields="nextPageToken,incompleteSearch,files(id,name,mimeType,size,md5Checksum,capabilities(canDownload))",
    )
    rows = {}
    while True:
        with request(session, API, params) as response:
            page = response.json()
        if page.get("incompleteSearch"):
            raise Stop("incomplete list")
        for item in page.get("files", []):
            name = item["name"]
            if name in rows:
                raise Stop("duplicate name")
            rows[name] = item
        if not page.get("nextPageToken"):
            return rows
        params["pageToken"] = page["nextPageToken"]


def selected(session, folder, allowed):
    top = listing(session, folder)
    out = {}

    def add(key, item):
        if not re.fullmatch(
            r"(?:sessions/|calibration/|code/)?[a-zA-Z0-9_-][a-zA-Z0-9_.-]+", key
        ):
            return
        if item["mimeType"].startswith("application/vnd.google-apps."):
            return
        if not re.fullmatch("[a-zA-Z0-9_-]+", item["id"]):
            return
        if item.get("capabilities", {}).get("canDownload") is not True:
            return
        if not re.fullmatch("[a-f0-9]{32}", item.get("md5Checksum", "")):
            return
        if not 0 < int(item["size"]) <= 20 * 1024**3:
            return
        out[key] = item

    for name in ["sessions.csv", "WHERE_IS_WHAT.txt", "README.md"]:
        if name in top:
            add(name, top[name])
    for kind in ["calibration", "code", "sessions"]:
        if top.get(kind, {}).get("mimeType") != FOLDER:
            raise Stop("missing " + kind)
        for name, item in listing(session, top[kind]["id"]).items():
            if kind == "sessions" and name not in allowed:
                continue
            if kind == "calibration" and not re.fullmatch(
                r"d405_world_\d+\.json", name
            ):
                continue
            if kind == "code" and not re.fullmatch(r"[A-Za-z0-9_-]+\.(?:py|md)", name):
                continue
            add(kind + "/" + name, item)
    return out


def digest(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(session, root, key, info):
    target = root / key
    if target.resolve() != target or root not in target.parents:
        raise Stop("invalid path")
    size = int(info["size"])
    expected = info["md5Checksum"]
    if target.exists():
        if target.stat().st_size != size or digest(target) != expected:
            raise Stop("different existing file")
        emit("ready", name=key, bytes=size)
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    part = target.with_name("." + target.name + "." + expected + ".part")
    if part.is_symlink():
        raise Stop("invalid partial")
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        raise Stop("oversized partial")
    emit("begin", name=key, offset=offset, bytes=size)
    last = time.monotonic()
    errors = 0
    with part.open("ab") as f:
        while offset < size:
            end = min(offset + BLOCK, size) - 1
            try:
                with request(
                    session,
                    API + "/" + info["id"],
                    {"alt": "media", "supportsAllDrives": "true"},
                    headers={
                        "Range": f"bytes={offset}-{end}",
                        "Accept-Encoding": "identity",
                    },
                    stream=True,
                ) as r:
                    if r.status_code == 206:
                        if (
                            r.headers.get("Content-Range")
                            != f"bytes {offset}-{end}/{size}"
                        ):
                            raise Stop("range mismatch")
                    elif offset or end + 1 != size:
                        raise Stop("range ignored")
                    for b in r.iter_content(1 << 20):
                        if CANCEL.is_set():
                            raise Stop("stopped")
                        if offset + len(b) > end + 1:
                            raise Stop("out of range")
                        f.write(b)
                        offset += len(b)
                    if offset != end + 1:
                        raise requests.ConnectionError()
                errors = 0
            except requests.RequestException:
                errors += 1
                if errors >= 5:
                    raise Stop("network")
                time.sleep(2**errors)
            f.flush()
            if time.monotonic() - last > 30:
                emit("progress", name=key, offset=offset, bytes=size)
                last = time.monotonic()
        os.fsync(f.fileno())
    if digest(part) != expected:
        part.rename(part.with_suffix(".bad." + str(time.time_ns())))
        raise Stop("Drive checksum failed")
    os.link(part, target)
    part.unlink()
    emit("ready", name=key, bytes=size)


def main(root, folder):
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lock = (root / ".drive.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    token = sys.stdin.readline().strip()
    if not token or len(token) > 8192:
        raise Stop("no token")
    with (root / "sessions.csv").open(encoding="utf-8-sig") as f:
        allowed = {r["folder"] + ".zip" for r in csv.DictReader(f)}

    def make_session():
        client = requests.Session()
        client.headers.update({"Authorization": "Bearer " + token})
        return client

    with make_session() as client:
        files = selected(client, folder, allowed)
        if "sessions.csv" not in files:
            raise Stop("no manifest")
        fetch(client, root, "sessions.csv", files.pop("sessions.csv"))
        found = {k.split("/")[1] for k in files if k.startswith("sessions/")}
        emit(
            "inventory",
            count=len(found),
            missing=sorted(allowed - found),
            bytes=sum(int(x["size"]) for x in files.values()),
        )
        (root / "drive-manifest.json").write_text(
            json.dumps(
                {k: [int(v["size"]), v["md5Checksum"]] for k, v in files.items()},
                indent=2,
            )
        )
        for key in list(files):
            if not key.startswith("sessions/"):
                fetch(client, root, key, files.pop(key))

    def worker(k):
        with make_session() as session:
            try:
                fetch(session, root, k, files[k])
            except Stop as e:
                if str(e) != "stopped":
                    emit("error", name=k, reason=str(e))
                return False
        return True

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        result = list(
            pool.map(worker, sorted(files, key=lambda k: (int(files[k]["size"]), k)))
        )
    if CANCEL.is_set():
        return 41
    if not all(result) or found != allowed:
        return 42
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(Path(sys.argv[1]).resolve(), sys.argv[2]))
    except Exception as e:
        emit("error", reason=str(e) if isinstance(e, Stop) else type(e).__name__)
        sys.exit(41 if CANCEL.is_set() else 1)
