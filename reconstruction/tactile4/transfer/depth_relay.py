"""Keep verified depth delivery independent of Google access token lifetime."""

import argparse
import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path


def pending(ready, receipts, allowed):
    return sorted(set(ready).intersection(allowed).difference(receipts))


def manifests(path):
    names = set()
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                names.add(json.loads(line)["name"])
    return names


def deliver(relay, name, failures):
    if not Path(".receiver-hostname").is_file():
        return relay.relay(name)
    from fast_relay import transfer

    source = "rsi-5090" if failures % 3 == 2 else "a800-1"
    return transfer(relay, name, source)


def main(folder):
    os.umask(0o077)
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    import relay

    failures = 0

    valid = {
        s.replace("sessions/", "depth/")
        for s in relay.ALLOWED
        if s.startswith("sessions/")
    }
    relay.ALLOWED.update(valid)
    with open(".depth-relay.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                done = manifests(Path("receipts.jsonl"))
                complete = sum(
                    s in done or s.replace("depth/", "sessions/") in done for s in valid
                )
                if complete == len(valid):
                    return
                ready = relay.remote(
                    "rsi-5090",
                    "print(json.dumps(['depth/'+p.name for p in (root/'depth').glob('*.zip') if p.is_file() and not p.is_symlink()]))",
                    root=relay.SOURCE,
                    name="depth",
                )
                for k in pending(ready, done, valid):
                    if not re.fullmatch(r"depth/[A-Za-z0-9_-]+\.zip", k):
                        raise ValueError()
                    print(time.strftime("%F %T"), "relay", k, flush=True)
                    deliver(relay, k, failures)
                    failures = 0
                    print(time.strftime("%F %T"), "verified", k, flush=True)
                if not ready or not pending(ready, done, valid):
                    with open(".oauth-run.lock", "r") as broker:
                        try:
                            fcntl.flock(broker, fcntl.LOCK_SH | fcntl.LOCK_NB)
                        except BlockingIOError:
                            pass
                        else:
                            return
            except Exception as exc:  # noqa: BLE001 - exclude signed request data
                failures += 1
                print(time.strftime("%F %T"), "retry", type(exc).__name__, flush=True)
            time.sleep(45)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    main(p.parse_args().folder.resolve())
