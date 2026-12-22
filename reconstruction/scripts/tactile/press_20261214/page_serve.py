"""Serve the replay page from this folder on loopback and open it in the browser. Python 3.9+, no dependencies.

  python3 serve.py [--port 8765] [--no-open]
"""
import argparse, webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(SimpleHTTPRequestHandler):
    def list_directory(self, path):
        self.send_error(404)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(root)))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"serving {root}\n{url}\nCtrl+C to stop")
    if not args.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
