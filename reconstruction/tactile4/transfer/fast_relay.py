"""Concurrent AFS uploads. Use the existing private Mac signer and verified receiver."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Probe the same immutable object keys on retries, including after a lost PUT response.
HEAD = """
assert socket.gethostname()==a['receiver']
assert ipaddress.ip_address(socket.gethostbyname(a['host'])) in ipaddress.ip_network('100.64.0.0/10')
out=[]
for part in a['parts']:
    c=http.client.HTTPSConnection(a['host'],timeout=15)
    try:
        c.request('HEAD','/'+part['key'],headers=part['headers'])
        r=c.getresponse()
        if r.status==200 and int(r.getheader('Content-Length'))==part['size']: out.append(True)
        elif r.status==404: out.append(False)
        else: raise RuntimeError('unexpected remote object')
    finally: c.close()
print(json.dumps(out))
"""


def pieces(api, name, size, digest, parts):
    if not (
        0 < size <= 20 * 1024**3
        and re.fullmatch("[0-9a-f]{64}", digest)
        and len(parts) == (size + api.CHUNK - 1) // api.CHUNK
    ):
        raise ValueError("invalid manifest")
    out = []
    for j, (n, h) in enumerate(parts):
        offset = j * api.CHUNK
        if not re.fullmatch("[0-9a-f]{64}", h) or n != min(api.CHUNK, size - offset):
            raise ValueError("invalid chunk")
        key = (
            api.BASE + name
            if len(parts) == 1
            else f"{api.BASE}parts/{name}/{digest}/{j:05d}-{h}"
        )
        out.append({"size": n, "digest": h, "key": key, "offset": offset})
    return out


def transfer(api, name, source="a800-1", workers=3):
    if name not in api.ALLOWED or not re.fullmatch(r"depth/[A-Za-z0-9_-]+\.zip", name):
        raise ValueError("outside dataset")
    if source not in ("a800-1", "rsi-5090") or workers not in (1, 2, 3, 4):
        raise ValueError("invalid route")
    start = time.monotonic()
    size, digest, parts = api.remote(
        source, api.INFO, root=api.SOURCE, name=name, chunk=api.CHUNK
    )
    chunks = pieces(api, name, size, digest, parts)
    receiver = Path(".receiver-hostname").read_text().strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", receiver):
        raise ValueError("missing receiver pin")
    credentials = api.signer.credentials()

    def signed(item, method):
        put = method == "PUT"
        headers = api.tos_sync.sign(
            method,
            api.PUBLIC if put else api.INTERNAL,
            "/" + item["key"],
            {},
            item["digest"] if put else api.EMPTY,
            credentials,
            {"x-tos-forbid-overwrite": "true"} if put else None,
        )
        return dict(item, headers=headers)

    def send(piece):
        return api.remote(
            source,
            api.SEND,
            root=api.SOURCE,
            name=name,
            parts=[signed(piece, "PUT")],
            host=api.PUBLIC,
        )[0]

    with ThreadPoolExecutor(workers) as pool:
        for i in range(0, len(chunks), workers):
            group = chunks[i : i + workers]
            found = api.remote(
                "engine3",
                HEAD,
                receiver=receiver,
                root=api.DEST,
                name=name,
                host=api.INTERNAL,
                parts=[signed(p, "HEAD") for p in group],
            )
            if len(found) != len(group) or any(type(x) is not bool for x in found):
                raise RuntimeError("invalid inventory")
            todo = [p for p, exists in zip(group, found) if not exists]
            tick = time.monotonic()
            put = list(pool.map(send, todo))
            rate = (
                sum(p["size"] for p in todo)
                / max(time.monotonic() - tick, 1e-6)
                / 2**20
            )
            got = api.remote(
                "engine3",
                api.FETCH,
                root=api.DEST,
                name=name,
                size=size,
                digest=digest,
                parts=[signed(p, "GET") for p in group],
                host=api.INTERNAL,
            )
            print(
                name,
                source,
                "PUT",
                put,
                "MiB/s",
                round(rate, 2),
                "verified bytes",
                got,
                "/",
                size,
                flush=True,
            )
    if got != size:
        raise RuntimeError("incomplete")
    with open("receipts.jsonl", "a") as f:
        f.write(
            json.dumps(
                {
                    "name": name,
                    "size": size,
                    "sha256": digest,
                    "parts": parts,
                    "verified": time.time(),
                }
            )
            + "\n"
        )
    print(
        "VERIFIED",
        name,
        size,
        "elapsed",
        round(time.monotonic() - start, 2),
        flush=True,
    )
