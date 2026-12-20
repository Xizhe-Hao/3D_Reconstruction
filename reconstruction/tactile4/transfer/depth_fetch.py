"""Depth-only campaign worker. Only fetch the ZIP index, depth members or loose PNGs."""

import binascii
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import resource
import struct
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from drive_fetch import CANCEL, FOLDER, Stop, emit, listing
from sample_drive import MIB, Archived, download

PNG = b"\x89PNG\r\n\x1a\n"


def check_binding(port):
    addresses = []
    for file in ("/proc/net/tcp", "/proc/net/tcp6"):
        for line in Path(file).read_text().splitlines()[1:]:
            bits = line.split()
            addr, num = bits[1].split(":")
            if bits[3] == "0A" and int(num, 16) == port:
                addresses.append(addr)
    if addresses != ["0100007F"]:
        raise Stop("non-local tunnel")


def clients(token, port, secret):
    state = threading.local()

    def get(route):
        if not hasattr(state, route):
            session = requests.Session()
            session.headers["Authorization"] = "Bearer " + token
            if route == "mac":
                session.trust_env = False
                session.proxies["https"] = f"http://local:{secret}@127.0.0.1:{port}"
            setattr(state, route, session)
        return getattr(state, route)

    return get


def expected(sample, name, cams):
    paths = []
    with zipfile.ZipFile(sample) as z:
        for c in cams:
            rows = csv.DictReader(
                io.StringIO(z.read(f"{name}/{c}/frames.csv").decode("utf-8-sig"))
            )
            ids = [int(r["capture_sequence_index"]) for r in rows]
            if not ids or len(ids) != len(set(ids)) or min(ids) < 0:
                raise Stop("bad camera index")
            paths.extend(f"{name}/{c}/depth/{i:09d}.png" for i in ids)
    if len(cams) != 4:
        raise Stop("expected four cameras")
    return paths


def batches(z, paths):
    entries = sorted([z.getinfo(f) for f in paths], key=lambda x: x.header_offset)
    all_offsets = {
        e.header_offset: i
        for i, e in enumerate(sorted(z.infolist(), key=lambda q: q.header_offset))
    }
    batch = []
    for e in entries:
        if (
            e.compress_type != 0
            or not 0 < e.file_size < 3 * MIB
            or e.flag_bits & 9
            or "/depth/" not in e.filename
        ):
            raise Stop("unexpected depth member")
        if batch and (
            all_offsets[e.header_offset] != all_offsets[batch[-1].header_offset] + 1
            or e.header_offset + e.file_size - batch[0].header_offset > 4 * MIB
        ):
            yield batch
            batch = []
        batch.append(e)
    if batch:
        yield batch


def unpack(buf, entry, origin):
    pos = entry.header_offset - origin
    h = struct.unpack_from("<IHHHHHIIIHH", buf, pos)
    key = buf[pos + 30 : pos + 30 + h[9]].decode("ascii")
    start = pos + 30 + h[9] + h[10]
    data = buf[start : start + entry.file_size]
    if (
        h[0] != 0x04034B50
        or h[3] != 0
        or key != entry.filename
        or len(data) != entry.file_size
        or not data.startswith(PNG)
        or binascii.crc32(data) != entry.CRC
    ):
        raise Stop("depth member checksum")
    return data


def save(path, data):
    tmp = path.with_suffix(".png.new")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def valid(path, entry):
    if not path.is_file():
        return False
    size = entry.file_size if isinstance(entry, zipfile.ZipInfo) else int(entry["size"])
    if path.stat().st_size != size:
        return False
    raw = path.read_bytes()
    return raw.startswith(PNG) and (
        binascii.crc32(raw) == entry.CRC
        if isinstance(entry, zipfile.ZipInfo)
        else hashlib.md5(raw).hexdigest() == entry["md5Checksum"]
    )


def bounds(batch):
    a, b = batch[0], batch[-1]
    return a.header_offset, b.header_offset + 30 + len(
        b.filename.encode("ascii")
    ) + b.file_size


def fetch_batch(batch, root, source, load):
    start, end = bounds(batch)
    if source and source.stat().st_size >= end:
        with source.open("rb") as f:
            f.seek(start)
            buf = f.read(end - start)
        try:
            data = [unpack(buf, e, start) for e in batch]
        except (Stop, ValueError, struct.error):
            pass
        else:
            for e, d in zip(batch, data):
                save(root / e.filename, d)
            return 0
    buf = load(start, end)
    try:
        data = [unpack(buf, e, start) for e in batch]
    except Stop:
        # ZIP64 local extra fields can shift the last member beyond its nominal end.
        pos = batch[-1].header_offset - start
        extra = struct.unpack_from("<H", buf, pos + 28)[0]
        if not 0 < extra <= 1024:
            raise
        buf += load(end, end + extra)
        data = [unpack(buf, e, start) for e in batch]
    for e, d in zip(batch, data):
        save(root / e.filename, d)
    return len(buf)


def finish(root, name, paths, lookup, out):
    tmp = out.with_suffix(".building")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for k in sorted(paths):
            if not valid(root / k, lookup[k]):
                raise Stop("bad staged depth")
            z.write(root / k, k)
    with zipfile.ZipFile(tmp) as z:
        if set(z.namelist()) != set(paths) or z.testzip():
            raise Stop("invalid export")
    tmp.replace(out)
    emit(
        "ready",
        name="depth/" + name + ".zip",
        bytes=out.stat().st_size,
        frames=len(paths),
    )


def folder(client, obj):
    if obj["mimeType"] != FOLDER:
        raise Stop("bad directory")
    return listing(client, obj["id"])


def benchmark(get, item, batch):
    a, b = bounds(batch)
    b = min(b, a + 2 * MIB)

    def read(route):
        t = time.monotonic()
        data = download(get(route), item, a, b)
        return hashlib.sha256(data).digest(), len(data) / MIB / (time.monotonic() - t)

    with ThreadPoolExecutor(2) as pool:
        results = [pool.submit(read, r) for r in ("afs", "mac")]
        primary = results[0].result()
        try:
            other = results[1].result()
        except (OSError, Stop, ValueError):
            emit("probe_failed", route="mac")
            return False
    if primary[0] != other[0]:
        raise Stop("routes disagree")
    emit(
        "probe",
        bytes=b - a,
        identical=True,
        afs_MiB_s=round(primary[1], 3),
        mac_MiB_s=round(other[1], 3),
    )
    return True


def run(root, parent, get, can_mac):
    lock = (root / ".depth.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    base = root / "loose"
    dest = root / "depth"
    dest.mkdir(exist_ok=True)
    cams = sorted(
        "d405_" + p.stem.split("_")[-1]
        for p in (root / "calibration").glob("d405_world_*.json")
    )
    if len(cams) != 4 or not all(re.fullmatch("d405_[0-9]+", c) for c in cams):
        raise Stop("calibration")
    with (root / "sessions.csv").open(encoding="utf-8-sig") as f:
        names = [r["folder"] for r in csv.DictReader(f)]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names):
        raise Stop("name")
    c = get("afs")
    top = listing(c, parent)
    packed = folder(c, folder(c, top[root.name])["sessions"])
    loose = folder(c, folder(c, top["share_press_20261215"])["sessions"])
    pending = [
        n
        for n in names
        if not (dest / (n + ".zip")).exists()
        and not (root / "sessions" / (n + ".zip")).exists()
    ]
    archives = sorted(
        [n for n in pending if n + ".zip" in packed],
        key=lambda n: (n not in ("B_B2_r3-on-pads", "B_A1_r3-right"), n),
    )
    individual = sorted(set(pending) - set(archives))
    emit("inventory", archive=len(archives), loose=len(individual))
    if not pending:
        return 0
    if archives and can_mac:
        name = archives[0]
        item = packed[name + ".zip"]
        paths = expected(root / "samples" / (name + ".zip"), name, cams)
        reader = Archived(c, item, name)
        probe = list(batches(reader.z, paths))[-4]
        can_mac = benchmark(get, item, probe)

    def handle(name, archive):
        paths = expected(root / "samples" / (name + ".zip"), name, cams)
        for cam in cams:
            (base / name / cam / "depth").mkdir(parents=True, exist_ok=True)
        if archive:
            item = packed[name + ".zip"]
            z = Archived(get("afs"), item, name).z
            lookup = {k: z.getinfo(k) for k in paths}
            part = (
                root
                / "sessions"
                / ("." + name + ".zip." + item["md5Checksum"] + ".part")
            )
            source = part if part.is_file() else None
        else:
            session = folder(get("afs"), loose[name])
            lookup = {}

            def camera(cam):
                current = folder(get("afs"), session[cam])
                return {
                    f"{name}/{cam}/depth/{n}": obj
                    for n, obj in folder(get("afs"), current["depth"]).items()
                    if re.fullmatch(r"\d{9}\.png", n)
                }

            with ThreadPoolExecutor(4) as pool:
                for files in pool.map(camera, cams):
                    lookup.update(files)
            if set(lookup) != set(paths):
                raise Stop("loose camera index mismatch")
        remaining = [p for p in paths if not valid(base / p, lookup[p])]
        work = list(batches(z, remaining)) if archive else [[p] for p in remaining]
        emit(
            "begin",
            name=name,
            frames=len(paths),
            existing=len(paths) - len(remaining),
            archive=archive,
        )
        counter = {"mac": 0, "afs": 0}
        done = len(paths) - len(remaining)

        def pull(batch):
            if CANCEL.is_set():
                raise Stop("expired")
            for attempt in range(4):
                route = (
                    "mac"
                    if can_mac
                    and (
                        threading.current_thread().name.startswith("mac")
                        != bool(attempt % 2)
                    )
                    else "afs"
                )
                try:
                    client = get(route)
                    if archive:
                        size = fetch_batch(
                            batch,
                            base,
                            source,
                            lambda a, b, c=client: download(c, item, a, b),
                        )
                    else:
                        path = batch[0]
                        obj = lookup[path]
                        raw = download(client, obj, 0, int(obj["size"]))
                        if (
                            not raw.startswith(PNG)
                            or hashlib.md5(raw).hexdigest() != obj["md5Checksum"]
                        ):
                            raise Stop("bad loose PNG")
                        save(base / path, raw)
                        size = len(raw)
                    return route, size, len(batch)
                except Exception:
                    if CANCEL.is_set() or attempt == 3:
                        raise
                    CANCEL.wait(2**attempt)
            raise Stop("download failed")

        import queue

        q = queue.Queue()
        for batch in work:
            q.put(batch)
        abort = threading.Event()
        progress = threading.Lock()
        started = last = time.monotonic()

        def worker():
            nonlocal done, last
            while not abort.is_set() and not CANCEL.is_set():
                try:
                    batch = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    route, size, n = pull(batch)
                except BaseException:
                    abort.set()
                    raise
                with progress:
                    counter[route] += size
                    done += n
                    t = time.monotonic()
                    if t - last >= 30 or done == len(paths):
                        emit(
                            "progress",
                            name=name,
                            frames=done,
                            total=len(paths),
                            seconds=round(t - started, 1),
                            **counter,
                        )
                        last = t

        with (
            ThreadPoolExecutor(8, thread_name_prefix="afs") as a,
            ThreadPoolExecutor(6, thread_name_prefix="mac") as m,
        ):
            futures = [a.submit(worker) for _ in range(8 if archive else 4)]
            if can_mac:
                futures.extend(m.submit(worker) for _ in range(4 if archive else 6))
            for fut in as_completed(futures):
                fut.result()
        if CANCEL.is_set():
            raise Stop("expired")
        finish(base, name, paths, lookup, dest / (name + ".zip"))

    def group(items, archive):
        for n in items:
            if CANCEL.is_set():
                return
            try:
                handle(n, archive)
            except Exception as e:
                emit(
                    "failed",
                    name=n,
                    reason=str(e) if isinstance(e, Stop) else type(e).__name__,
                )
                CANCEL.set()
                raise

    with ThreadPoolExecutor(2) as pool:
        jobs = [
            pool.submit(group, archives, True),
            pool.submit(group, individual, False),
        ]
        for f in as_completed(jobs):
            f.result()
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        token, port, secret = json.loads(sys.stdin.readline())
        if port:
            check_binding(port)
        sys.exit(
            run(
                Path(sys.argv[1]).resolve(),
                sys.argv[2],
                clients(token, port, secret),
                bool(port),
            )
        )
    except Exception as exc:  # noqa: BLE001 - keep credentials private
        emit("error", reason=str(exc) if isinstance(exc, Stop) else type(exc).__name__)
        sys.exit(
            41 if isinstance(exc, Stop) and str(exc) in ("expired", "stopped") else 42
        )
