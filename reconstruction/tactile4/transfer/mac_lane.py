"""System Python bridge. Never receive a refresh token or a client configuration."""

import concurrent.futures
import fcntl
import importlib
import json
import os
import resource
import shlex
import subprocess
import sys
import time
from pathlib import Path


def run(name):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    os.chdir(Path(__file__).resolve().parent)
    if name not in ("afs", "loose", "video", "sample"):
        raise ValueError()
    token = sys.stdin.readline().strip()
    if not token.startswith("ya29.") or len(token) > 8192:
        raise ValueError()
    module = importlib.import_module(name + "_job")
    lock = open("." + name + "-run.lock", "a")  # noqa: SIM115 - retain exclusive lock for process lifetime
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        # The legacy launcher retains its local lock at the empty token prompt.
        # The remote worker also obtains its own exclusive lock before any write.
        remote = {
            "afs": ".drive.lock",
            "sample": ".samples.lock",
            "loose": ".loose.lock",
            "video": ".clip.lock",
        }[name]
        print(name, "正在确认旧下载任务已释放远端锁。", flush=True)
        start = time.monotonic()
        while True:
            probe = shlex.join(
                ["flock", "-n", module.relay.SOURCE + "/" + remote, "true"]
            )
            code = subprocess.run(
                [
                    "ssh",
                    "-T",
                    "-oBatchMode=yes",
                    "-oStrictHostKeyChecking=yes",
                    "-oConnectTimeout=10",
                    "rsi-5090",
                    probe,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=24,
            ).returncode
            if code == 0:
                break
            if code != 1:
                return 42
            time.sleep(30)
        if time.monotonic() - start > 240:
            return 41
    if Path(".depth-mode").is_file():
        if name != "loose":
            return 0
        from depth_job import start_depth

        return start_depth(name, token)
    done = {
        json.loads(line)["name"]
        for line in Path("receipts.jsonl").read_text().splitlines()
        if line.strip()
    }
    target = {"sample": ("samples/", 62), "video": ("video/", 40)}
    if name in target:
        prefix, total = target[name]
        if sum(k.startswith(prefix) for k in done) >= total:
            return 0
    elif sum(k.startswith("sessions/") for k in done) >= 62:
        return 0
    jobs = {}
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        rc = module.transfer(token, pool, done, jobs)
        if rc == 0 and not all(job.result() for job in jobs.values()):
            return 42
    return rc


if __name__ == "__main__":
    try:
        sys.exit(run(sys.argv[1]))
    except Exception as exc:  # noqa: BLE001 - redact remote errors
        print("本轮结束，保留断点。错误类型", type(exc).__name__)
        sys.exit(1)
