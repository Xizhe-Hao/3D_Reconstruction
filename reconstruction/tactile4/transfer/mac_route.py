"""Short-lived CONNECT relay for the dataset only. Never terminate Google TLS."""

import base64
import hmac
import secrets
import select
import socket
import socketserver
import threading
from contextlib import contextmanager

HOST = "www.googleapis.com:443"
UPSTREAM = ("127.0.0.1", 7897)


def header(sock):
    data = bytearray()
    while len(data) < 8192:
        part = sock.recv(8192 - len(data))
        if not part:
            break
        data.extend(part)
        if b"\r\n\r\n" in data:
            break
    if not data.endswith(b"\r\n\r\n"):
        raise ValueError("invalid header")
    return bytes(data).split(b"\r\n")


def approved(lines, secret):
    if lines[0] not in [f"CONNECT {HOST} HTTP/1.{j}".encode() for j in (0, 1)]:
        return False
    auth = [
        v.partition(b":")[2].strip()
        for v in lines[1:]
        if v.partition(b":")[0].lower() == b"proxy-authorization"
    ]
    expected = b"Basic " + base64.b64encode(("local:" + secret).encode())
    return len(auth) == 1 and hmac.compare_digest(auth[0], expected)


class GoogleOnly(socketserver.BaseRequestHandler):
    def handle(self):
        client = self.request
        client.settimeout(10)
        try:
            if not approved(header(client), self.server.secret):
                client.sendall(b"HTTP/1.1 403 Forbidden\r\n\r\n")
                return
            with socket.create_connection(UPSTREAM, timeout=12) as proxy:
                proxy.sendall(
                    f"CONNECT {HOST} HTTP/1.1\r\nHost: {HOST}\r\n\r\n".encode()
                )
                if header(proxy)[0].split()[1:2] != [b"200"]:
                    return
                client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                proxy.settimeout(75)
                client.settimeout(75)
                while True:
                    readable = select.select([client, proxy], [], [], 100)[0]
                    if not readable:
                        return
                    for src in readable:
                        data = src.recv(256 * 1024)
                        if not data:
                            return
                        (proxy if src is client else client).sendall(data)
        except (ValueError, OSError):
            return


class LocalOnly(socketserver.ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 48


@contextmanager
def route():
    with LocalOnly(("127.0.0.1", 0), GoogleOnly) as server:
        server.secret = secrets.token_hex(32)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield server.server_address[1], server.secret
        finally:
            server.shutdown()
            worker.join()
