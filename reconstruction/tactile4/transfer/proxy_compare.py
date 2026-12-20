"""Private, temporary Mihomo listeners. No changes to the active Clash profile."""

import concurrent.futures as cf
import contextlib
import hashlib
import json
import os
import random
import socket
import subprocess
import tempfile
import time
from pathlib import Path

DIR = (
    Path.home()
    / "Library/Application Support/io.github.clash-verge-rev.clash-verge-rev"
)
CORE = "/Applications/Clash Verge.app/Contents/MacOS/verge-mihomo"
URL = "https://www.googleapis.com/download/storage/v1/b/chrome-for-testing-public/o/131.0.6778.204%2Fmac-arm64%2Fchromedriver-mac-arm64.zip?alt=media"
RUBY = """
def read_file(p)
 YAML.safe_load(File.read(p),aliases: true)
end
profiles=read_file('profiles.yaml')['items']
cg=profiles.find{|i|i['name']==ARGV[0]}
a=read_file('clash-verge.yaml')['proxies']
b=read_file(File.join('profiles',File.basename(cg['file'])))['proxies'] if cg
puts JSON.generate([a,b || []])
"""


def nodes(profile=""):
    p = subprocess.run(
        ["/usr/bin/ruby", "-ryaml", "-rjson", "-e", RUBY, profile],
        cwd=DIR,
        capture_output=True,
        check=True,
    )
    current, other = json.loads(p.stdout)
    out = {}
    for prefix, items in [("main", current), ("cg", other)]:
        for node in items:
            name = node["name"]
            if any(
                k in name
                for k in ["流量", "重置", "到期", "官網", "官网", "http:", "https:"]
            ):
                continue
            out[prefix + "/" + name] = node
    return out


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def isolated(choices):
    ports = {}
    listeners = []
    groups = []
    aliases = {n: "n" + str(i) for i, n in enumerate(choices)}
    for i, (name, entry) in enumerate(choices.items()):
        port = free_port()
        while port in ports.values():
            port = free_port()
        ports[name] = port
        local = "n" + str(i)
        groups.append(dict(entry, name=local))
        if entry.get("dialer-proxy"):
            groups[-1]["dialer-proxy"] = aliases[
                name.split("/", 1)[0] + "/" + entry["dialer-proxy"]
            ]
        listeners.append(
            {
                "name": "l" + str(i),
                "type": "http",
                "listen": "127.0.0.1",
                "port": port,
                "proxy": local,
            }
        )
    config = {
        "mode": "rule",
        "allow-lan": False,
        "ipv6": False,
        "log-level": "silent",
        "listeners": listeners,
        "proxies": groups,
        "rules": ["MATCH,REJECT"],
        "profile": {"store-selected": False},
        "tun": {"enable": False},
    }
    with tempfile.TemporaryDirectory(prefix="tactile-route-") as tmp:
        p = subprocess.Popen(
            [CORE, "-d", tmp, "-f", "/dev/stdin"],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            p.stdin.write(json.dumps(config).encode())
            p.stdin.close()
            for _ in range(50):
                if p.poll() is not None:
                    raise RuntimeError("listener startup failed")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("listener startup timeout")
            yield ports
        finally:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(4)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def trial(pair, start, length, count):
    import requests

    name, port = pair
    proxy = {"https": f"http://127.0.0.1:{port}"}
    with requests.Session() as s:
        s.trust_env = False
        result = []
        for j in range(count):
            lo = start + j * length
            hi = lo + length - 1
            t = time.monotonic()
            try:
                with s.get(
                    URL,
                    proxies=proxy,
                    timeout=(5, 8),
                    allow_redirects=False,
                    stream=True,
                    headers={
                        "Range": f"bytes={lo}-{hi}",
                        "Accept-Encoding": "identity",
                    },
                ) as r:
                    if r.status_code != 206 or not r.headers.get(
                        "Content-Range", ""
                    ).startswith(f"bytes {lo}-{hi}/"):
                        raise ValueError("bad range")
                    first = time.monotonic() - t
                    buf = r.raw.read(length + 1)
                    if len(buf) != length:
                        raise ValueError("length mismatch")
                    dt = time.monotonic() - t
                    result.append(
                        [
                            round(dt, 3),
                            round(first, 3),
                            round(length / (1 << 20) / dt, 3),
                            hashlib.sha256(buf).hexdigest()[:20],
                        ]
                    )
            except Exception as e:  # noqa: BLE001 - redact proxy errors
                result.append([type(e).__name__])
                break
    return name, result


def bench():
    os.umask(0o077)
    with isolated(nodes(os.getenv("SECOND_PROFILE", ""))) as ports:
        ports["active"] = 7897
        print("isolated listeners", len(ports) - 1, flush=True)

        def run(tag, keys, start, length, count, workers):
            random.Random(22).shuffle(keys)
            output = {}
            with cf.ThreadPoolExecutor(workers) as pool:
                for fut in cf.as_completed(
                    [
                        pool.submit(trial, (k, ports[k]), start, length, count)
                        for k in keys
                    ]
                ):
                    n, res = fut.result()
                    output[n] = res
                    print(tag, n, [x[:3] for x in res], flush=True)
            Path(tag + ".json").write_text(json.dumps(output))
            return output

        a = run("screen", list(ports), 0, 512 << 10, 1, 4)
        good = sorted(
            [n for n, v in a.items() if len(v[0]) == 4], key=lambda k: a[k][0][0]
        )
        if not good:
            return
        names = list(
            dict.fromkeys(
                good[:9] + [k for k in good if k.startswith("main/")][:3] + ["active"]
            )
        )
        b = run("warm", names, 1 << 20, 2 << 20, 2, 2)
        good = sorted(
            [n for n, v in b.items() if len(v) == 2 and len(v[1]) == 4],
            key=lambda k: b[k][1][0],
        )
        names = list(
            dict.fromkeys(
                good[:5] + [k for k in good if k.startswith("main/")][:1] + ["active"]
            )
        )
        run("final", names, 5 << 20, 2 << 20, 2, 1)


if __name__ == "__main__":
    bench()
