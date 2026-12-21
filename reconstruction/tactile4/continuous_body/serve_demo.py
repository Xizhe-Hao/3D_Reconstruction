"""Serve only the bundled dashboard on loopback. Requires Python 3.9+."""

import argparse
import re
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar


class DemoHandler(SimpleHTTPRequestHandler):
    extensions_map: ClassVar = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript",
        ".mp4": "video/mp4",
    }

    def list_directory(self, path):
        self.send_error(404)

    def send_head(self):
        self.remaining = None
        path = Path(self.translate_path(self.path))
        header = self.headers.get("Range", "")
        if not header or path.suffix != ".mp4" or not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
        if not m or not any(m.groups()):
            return super().send_head()
        start, end = m.groups()
        lo = int(start) if start else max(0, size - int(end))
        hi = min(size - 1, int(end)) if start and end else size - 1
        if hi < lo:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        fp = path.open("rb")
        fp.seek(lo)
        self.remaining = hi - lo + 1
        self.send_response(206)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Range", f"bytes {lo}-{hi}/{size}")
        self.send_header("Content-Length", str(self.remaining))
        self.end_headers()
        return fp

    def copyfile(self, source, outputfile):
        try:
            if self.remaining is None:
                return super().copyfile(source, outputfile)
            while self.remaining:
                data = source.read(min(65536, self.remaining))
                if not data:
                    break
                outputfile.write(data)
                self.remaining -= len(data)
        except (ConnectionResetError, BrokenPipeError):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent / "site"
    if not (root / "cases.json").is_file():
        parser.error(
            "Download and extract Foam-Web-03.zip, which includes site/cases.json."
        )
    with ThreadingHTTPServer(
        ("127.0.0.1", args.port), partial(DemoHandler, directory=str(root))
    ) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
