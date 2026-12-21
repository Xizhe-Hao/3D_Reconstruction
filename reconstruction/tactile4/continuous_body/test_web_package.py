import tempfile
import threading
import unittest
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

from package_web import files
from serve_demo import DemoHandler


class Demo(unittest.TestCase):
    def test_video_seek(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "clip.mp4").write_bytes(b"0123456789")
            with ThreadingHTTPServer(
                ("127.0.0.1", 0), partial(DemoHandler, directory=tmp)
            ) as server:
                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                try:
                    for r, status, body in [
                        ("bytes=1-4", 206, b"1234"),
                        ("bytes=6-", 206, b"6789"),
                        ("bytes=-2", 206, b"89"),
                        ("bytes=20-", 416, b""),
                    ]:
                        c = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                        c.request("GET", "/clip.mp4", headers={"Range": r})
                        response = c.getresponse()
                        self.assertEqual(response.status, status)
                        self.assertEqual(response.read(), body)
                        c.close()
                finally:
                    server.shutdown()
                    t.join(3)

    def test_unknown_clip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cases.json").write_text("{}")
            (root / "data.json").write_text('{"clips":[{"name":"private"}]}')
            with self.assertRaisesRegex(ValueError, "Unknown test clip"):
                files(root)
