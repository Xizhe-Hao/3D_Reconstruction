"""One verified ZIP at a time. Stage bounded, out-of-order Drive ranges on AFS."""

import csv
import fcntl
import os
import resource
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests
from drive_fetch import API, CANCEL, Stop, digest, emit, fetch, selected

BLOCK = 4 << 20
MAX_WORKERS = 12


class Rate:
    """Try more streams, back off on throttling or a stalled throughput gain."""

    def __init__(self):
        self.workers = 8
        self.start = time.monotonic()
        self.n = 0
        self.previous = None
        self.throttled = threading.Event()

    def add(self, n):
        self.n += n
        t = time.monotonic()
        dt = t - self.start
        if dt < 60 and not self.throttled.is_set():
            return
        speed = self.n / (1 << 20) / max(dt, 0.001)
        before = self.workers
        if self.throttled.is_set():
            self.workers = max(2, self.workers // 2)
            self.previous = None
            self.throttled.clear()
        elif self.previous is None:
            self.previous = (before, speed)
            self.workers = min(MAX_WORKERS, before + 4)
        elif before > self.previous[0] and speed < self.previous[1] * 1.08:
            self.workers = self.previous[0]
        emit(
            "rate",
            workers=before,
            seconds=round(dt, 1),
            MiB_s=round(speed, 3),
            next_workers=self.workers,
        )
        self.start = t
        self.n = 0


def read_range(session, item, start, end, rate):
    size = int(item["size"])
    if not 0 <= start < end <= size or end - start > BLOCK:
        raise Stop("invalid interval")
    for attempt in range(5):
        if CANCEL.is_set():
            raise Stop("stopped")
        delay = 2**attempt
        try:
            with session.get(
                API + "/" + item["id"],
                params={"alt": "media", "supportsAllDrives": "true"},
                headers={
                    "Range": f"bytes={start}-{end - 1}",
                    "Accept-Encoding": "identity",
                },
                stream=True,
                allow_redirects=False,
                timeout=(15, 60),
            ) as r:
                if r.status_code == 401:
                    CANCEL.set()
                    raise Stop("expired")
                if r.status_code == 429:
                    rate.throttled.set()
                    retry = r.headers.get("Retry-After", "")
                    if retry.isdigit():
                        delay = max(delay, min(300, int(retry)))
                elif r.status_code == 206:
                    if (
                        r.headers.get("Content-Range")
                        != f"bytes {start}-{end - 1}/{size}"
                    ):
                        raise Stop("range mismatch")
                    data = bytearray()
                    for piece in r.iter_content(256 << 10):
                        if len(data) + len(piece) > end - start:
                            raise Stop("long range")
                        data.extend(piece)
                    if len(data) == end - start:
                        return data
                elif r.status_code not in (500, 502, 503, 504):
                    raise Stop("HTTP " + str(r.status_code))
        except requests.RequestException:
            pass
        if attempt < 4:
            CANCEL.wait(delay)
    raise Stop("network")


def parallel(root, key, item, get_client, rate):
    target = root / key
    if target.resolve() != target or root not in target.parents:
        raise Stop("invalid target")
    size = int(item["size"])
    md5 = item["md5Checksum"]
    if target.exists():
        if target.stat().st_size != size or digest(target) != md5:
            raise Stop("existing file mismatch")
        emit("ready", name=key, bytes=size)
        return
    target.parent.mkdir(exist_ok=True)
    part = target.with_name("." + target.name + "." + md5 + ".part")
    cache = part.with_suffix(".ranges")
    if part.is_symlink() or cache.is_symlink():
        raise Stop("invalid staging path")
    cache.mkdir(exist_ok=True, mode=0o700)
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        raise Stop("oversized partial")
    emit("begin", name=key, offset=offset, bytes=size, workers=rate.workers)

    def stage(start, end):
        path = cache / str(start)
        if path.is_symlink():
            raise Stop("invalid block")
        if path.exists() and path.stat().st_size == end - start:
            return path, 0
        data = read_range(get_client(), item, start, end, rate)
        temp = path.with_suffix(".tmp")
        if temp.is_symlink():
            raise Stop("invalid staging file")
        with temp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
        return path, len(data)

    last = time.monotonic()
    cursor = offset
    pending = {}
    ready = {}
    with part.open("ab") as out, ThreadPoolExecutor(MAX_WORKERS) as pool:
        while offset < size:
            while (
                cursor < size
                and len(pending) < rate.workers
                and len(ready) < MAX_WORKERS * 3
            ):
                if CANCEL.is_set():
                    raise Stop("stopped")
                end = min((cursor // BLOCK + 1) * BLOCK, size)
                pending[pool.submit(stage, cursor, end)] = (cursor, end)
                cursor = end
            if not pending:
                raise Stop("missing range")
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for task in completed:
                start, end = pending.pop(task)
                path, received = task.result()
                if received:
                    rate.add(received)
                ready[start] = (end, path)
            committed = []
            while offset in ready:
                end, path = ready.pop(offset)
                data = path.read_bytes()
                if len(data) != end - offset:
                    raise Stop("invalid staged length")
                out.write(data)
                committed.append(path)
                offset = end
            if committed:
                out.flush()
                os.fsync(out.fileno())
                for path in committed:
                    path.unlink()
            if time.monotonic() - last >= 30:
                emit(
                    "progress",
                    name=key,
                    offset=offset,
                    bytes=size,
                    workers=rate.workers,
                )
                last = time.monotonic()
    if digest(part) != md5:
        part.rename(part.with_suffix(".bad." + str(time.time_ns())))
        raise Stop("Drive checksum failed")
    os.link(part, target)
    part.unlink()
    emit("ready", name=key, bytes=size)


def order(root, files):
    def priority(k):
        p = root / k
        part = p.with_name("." + p.name + "." + files[k]["md5Checksum"] + ".part")
        remaining = int(files[k]["size"]) - (
            part.stat().st_size if part.exists() else 0
        )
        return (
            not p.exists(),
            p.name not in {"B_A1_r4c3-single.zip", "B_A1_r2-right.zip"},
            not part.exists(),
            remaining,
            k,
        )

    return sorted(files, key=priority)


def main(root, folder, token):
    lock = (root / ".drive.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not token or len(token) > 8192:
        raise Stop("no token")
    with (root / "sessions.csv").open(encoding="utf-8-sig") as f:
        allowed = {r["folder"] + ".zip" for r in csv.DictReader(f)}
    local = threading.local()

    def client():
        if not hasattr(local, "s"):
            local.s = requests.Session()
            local.s.headers.update({"Authorization": "Bearer " + token})
        return local.s

    files = selected(client(), folder, allowed)
    for k in list(files):
        if not k.startswith("sessions/"):
            fetch(client(), root, k, files.pop(k))
    if not files:
        raise Stop("empty inventory")
    emit(
        "inventory",
        count=len(files),
        missing=sorted(allowed - {Path(k).name for k in files}),
        bytes=sum(int(i["size"]) for i in files.values()),
    )
    rate = Rate()
    for k in order(root, files):
        if CANCEL.is_set():
            return 41
        parallel(root, k, files[k], client, rate)
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        sys.exit(
            main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.stdin.readline().strip())
        )
    except Exception as e:  # noqa: BLE001 - suppress request details and headers
        emit("error", reason=str(e) if isinstance(e, Stop) else type(e).__name__)
        sys.exit(41 if CANCEL.is_set() else 1)
