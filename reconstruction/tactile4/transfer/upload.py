"""Local staging directory to a private SSH directory. No Google credentials needed."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
import zipfile

# Never publish a partial or replace an existing archive.
RECEIVE = """
import fcntl, hashlib, os, pathlib, sys
os.umask(0o077)
root, key, wanted, length = sys.argv[1:]
target = pathlib.Path(root) / key
target.parent.mkdir(parents=True, exist_ok=True)
pending = target.with_name('.' + target.name + '.' + wanted + '.part')
lock = open(pathlib.Path(root) / '.upload.lock', 'a')
fcntl.flock(lock, fcntl.LOCK_EX)
def digest(p):
    d = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024**2), b''):
            d.update(chunk)
    return d.hexdigest()
if target.exists():
    if target.is_symlink() or target.stat().st_size != int(length) or digest(target) != wanted:
        sys.exit('Existing file differs, refusing overwrite: ' + key)
    print('OK ' + wanted, flush=True)
    sys.exit(0)
offset = pending.stat().st_size if pending.exists() else 0
if offset > int(length): sys.exit('Partial file too large')
print('OFFSET ' + str(offset), flush=True)
with pending.open('ab') as f:
    while True:
        data = sys.stdin.buffer.read(4*1024**2)
        if not data: break
        f.write(data)
    f.flush()
    os.fsync(f.fileno())
if pending.stat().st_size != int(length): sys.exit('Incomplete upload')
if digest(pending) != wanted:
    pending.rename(pending.with_suffix('.bad.'+str(os.getpid())))
    sys.exit('SHA-256 mismatch')
os.link(pending, target)
if not os.path.samefile(pending, target) or target.stat().st_size != int(length):
    sys.exit('Final file verification failed')
pending.unlink()
print('OK ' + wanted, flush=True)
"""


def identify(path, allowed):
    if path.is_symlink() or not path.is_file():
        return None
    name = path.name
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        return None
    if name in ("sessions.csv", "README.md", "WHERE_IS_WHAT.txt"):
        return name
    if re.fullmatch(r"d405_world_\d+\.json", name):
        return "calibration/" + name
    if name in allowed:
        return "sessions/" + name
    if re.fullmatch(
        r"(?:calibration|code|sessions|press_20261214_four_d405_zips|drive-download)(?:-\d{8}T\d{6}Z?(-\d+){1,2})?\.zip",
        name,
    ):
        return "bundles/" + name
    return None


def sha(path):
    d = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            d.update(chunk)
    return d.hexdigest()


def transfer(src, key, host, remote):
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            if not z.namelist():
                raise ValueError("空 ZIP")
    total = src.stat().st_size
    expected = sha(src)
    args = ["python3", "-c", RECEIVE, remote, key, expected, str(total)]
    cmd = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=20",
        "-o",
        "ServerAliveCountMax=3",
        host,
        shlex.join(args),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        reply = p.stdout.readline().decode().strip()
        if reply.startswith("OFFSET "):
            offset = int(reply.split()[1])
            if not 0 <= offset <= total:
                raise ValueError("Unexpected remote offset")
            print(
                f"{key}  从 {offset / 1e9:.3f} / {total / 1e9:.3f} GB 开始", flush=True
            )
            last = time.monotonic()
            with src.open("rb") as stream:
                stream.seek(offset)
                for block in iter(lambda: stream.read(1024**2), b""):
                    p.stdin.write(block)
                    if time.monotonic() - last > 10:
                        print(f"{key}  {stream.tell() / total:.1%}", flush=True)
                        last = time.monotonic()
            p.stdin.close()
            reply = p.stdout.readline().decode().strip()
        if p.wait() or reply != "OK " + expected:
            raise OSError("远端未通过校验")
    return expected


def fingerprint(path):
    s = path.lstat()
    return s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_dev, s.st_ino


def upload_one(path, key, host, remote, stamp, cleanup):
    remove = (
        cleanup and path.suffix == ".zip" and key.startswith(("sessions/", "bundles/"))
    )
    if remove:
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP CRC 错误，保留原件")
    digest = transfer(path, key, host, remote)
    if path.is_symlink() or fingerprint(path) != stamp:
        raise OSError("上传时文件被修改，保留原件")
    with (path.parent / "已校验.jsonl").open("a") as log:
        log.write(
            json.dumps(
                dict(file=key, size=stamp[0], sha256=digest, verified=time.time())
            )
            + "\n"
        )
        log.flush()
        os.fsync(log.fileno())
    if remove:
        if fingerprint(path) != stamp:
            raise OSError("本地文件已变更")
        path.unlink()
        print("vePFS 已校验，已删除本地 ZIP", key, stamp[0], "字节", flush=True)
    else:
        print("SHA-256 一致，已存至 vePFS", key, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("host")
    p.add_argument("remote")
    p.add_argument("--once", action="store_true")
    p.add_argument("--remove-verified-zips", action="store_true")
    a = p.parse_args()
    if a.remove_verified_zips:
        print("已开启 ZIP 校验后删除，其他文件保留。", flush=True)
    root = a.folder.resolve()
    os.umask(0o077)
    lock = (root / ".watch.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("中转程序已在运行。")
    allowed = set()
    with (root / "sessions.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            allowed.add(row["folder"] + ".zip")
    print(
        "正在监看",
        root,
        "共",
        len(allowed),
        "个清单文件名。按 Control+C 停止。",
        flush=True,
    )
    done, noticed = {}, set()
    while True:
        for path in sorted(root.iterdir()):
            key = identify(path, allowed)
            if not key:
                if path.suffix in (".zip", ".json") and path.name not in noticed:
                    print("文件名未匹配，已跳过", path.name, flush=True)
                    noticed.add(path.name)
                continue
            try:
                stamp = fingerprint(path)
                if done.get(key) == stamp:
                    continue
                upload_one(path, key, a.host, a.remote, stamp, a.remove_verified_zips)
                done[key] = stamp
            except (OSError, zipfile.BadZipFile, ValueError) as e:
                print("稍后重试", key, e, flush=True)
                if a.once:
                    raise
        if a.once:
            return
        time.sleep(12)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止，未校验文件保留。")
