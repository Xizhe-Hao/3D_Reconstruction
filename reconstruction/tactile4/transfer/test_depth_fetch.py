import base64
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from depth_fetch import PNG, Stop, batches, bounds, expected, fetch_batch, unpack
from depth_relay import pending
from mac_route import approved
from status import depth_summary


class Depth(unittest.TestCase):
    def test_camera_gaps_preserved(self):
        cameras = list("abcd")
        with tempfile.TemporaryDirectory() as base:
            sample = Path(base) / "s.zip"
            with zipfile.ZipFile(sample, "w") as z:
                for cam in cameras:
                    z.writestr(
                        f"s/{cam}/frames.csv",
                        "capture_sequence_index\n0\n" + ("3\n" if cam != "b" else ""),
                    )
            names = expected(sample, "s", cameras)
            self.assertEqual(len(names), 7)
            self.assertNotIn("s/b/depth/000000003.png", names)
            self.assertTrue(all("/depth/" in n for n in names))

    def test_range_excludes_rgb_and_uses_checked_prefix(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for i in range(2):
                z.writestr(f"s/c/depth/{i}.png", PNG + b"frame")
                z.writestr(f"s/c/color/{i}.jpg", b"not-needed")
        raw = buf.getvalue()
        with zipfile.ZipFile(buf) as z, tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "s/c/depth").mkdir(parents=True)
            parts = list(batches(z, [k for k in z.namelist() if k.endswith(".png")]))
            self.assertEqual(len(parts), 2)
            for part in parts:
                a, b = bounds(part)
                self.assertNotIn(b"not-needed", raw[a:b])
                self.assertEqual(unpack(raw[a:b], part[0], a), PNG + b"frame")
                with self.assertRaises(Stop):
                    unpack(raw[a : b - 1] + b"X", part[0], a)
            prefix = root / "prefix"
            prefix.write_bytes(raw[: bounds(parts[0])[1]])
            self.assertEqual(fetch_batch(parts[0], root, prefix, None), 0)
            self.assertGreater(
                fetch_batch(parts[1], root, prefix, lambda a, b: raw[a:b]), 0
            )
            self.assertFalse((root / "s/c/color").exists())

    def test_relay_acl(self):
        auth = b"Proxy-Authorization: Basic " + base64.b64encode(b"local:example")
        good = b"CONNECT www.googleapis.com:443 HTTP/1.1"
        self.assertTrue(approved([good, auth], "example"))
        self.assertFalse(approved([good, auth], "wrong"))
        self.assertFalse(approved([good, auth, auth], "example"))
        self.assertFalse(approved([b"CONNECT localhost:80 HTTP/1.1", auth], "example"))
        self.assertFalse(
            approved(
                [b"CONNECT www.googleapis.com.other:443 HTTP/1.1", auth], "example"
            )
        )

    def test_counts_and_delivery_are_distinct(self):
        events = [
            "2026-12-20 16:50:10 "
            + json.dumps({"event": "progress", "name": "b", "frames": 4})
        ]
        result = depth_summary(
            {"a": 8, "b": 9, "c": 10}, {"a.zip": 1}, ["c"], {"sessions/a.zip"}, events
        )
        self.assertEqual(
            result, {"frames": 22, "expected": 27, "packed": 2, "received": 1}
        )
        self.assertEqual(pending(["a", "b", "c"], {"a"}, {"a", "b"}), ["b"])
