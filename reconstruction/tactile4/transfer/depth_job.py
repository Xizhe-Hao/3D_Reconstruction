"""Mac companion for the existing memory-only credential broker."""

import json
import secrets
import shlex
import subprocess
import time
from pathlib import Path

from mac_route import route

PINS = {
    "drive_fetch.py": "cc3e73bd02c0ad8fb7245b3d2467499efcbba8b74a57faaf424f197533ad5fd3",
    "sample_drive.py": "06041b25edd37f6a6d914f9ec550401783828123100a56c2a7ffcdf417d60244",
    "depth_fetch.py": "7d5ff58f98749579863fa10dd55ddc02549c8323004c51f07959bce9fa5c3af2",
}


def log(event):
    line = time.strftime("%F %T") + " " + json.dumps(event)
    with Path("depth-progress.log").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def start_depth(name, token):
    # A single authenticated worker coordinates both origins under one dataset lock.
    if name == "afs":
        return 0
    if name != "loose":
        raise ValueError()
    import loose_job

    checks = "; ".join(
        f'echo "{v}  {k}" | sha256sum -c - >/dev/null' for k, v in PINS.items()
    )
    cmd = (
        "set -e; umask 077; ulimit -c 0; cd /mnt/afs/linrui/sensor1220; "
        + checks
        + "; source /mnt/afs_engine/linrui/env.sh >/dev/null 2>&1 </dev/null; "
        + shlex.join(
            [
                "/usr/bin/python3",
                "-EsB",
                "depth_fetch.py",
                loose_job.relay.SOURCE,
                loose_job.ROOT,
            ]
        )
    )
    with route() as (local, secret):
        port = secrets.randbelow(22000) + 36000
        for use in (True, False):
            options = ["-R", f"127.0.0.1:{port}:127.0.0.1:{local}"] if use else []
            args = [
                "ssh",
                "-T",
                "-oBatchMode=yes",
                "-oStrictHostKeyChecking=yes",
                "-oConnectTimeout=10",
                "-oExitOnForwardFailure=yes",
                "-oServerAliveInterval=15",
                "-oServerAliveCountMax=3",
                *options,
                "rsi-5090",
                cmd,
            ]
            with subprocess.Popen(
                args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            ) as proc:
                proc.stdin.write(
                    (
                        json.dumps([token, port if use else 0, secret if use else ""])
                        + "\n"
                    ).encode()
                )
                proc.stdin.close()
                received = False
                for line in proc.stdout:
                    obj = json.loads(line)
                    log(obj)
                    received = True
                rc = proc.wait()
                if received or rc != 255:
                    return rc
                log({"event": "tunnel_unavailable"})
    return 42
