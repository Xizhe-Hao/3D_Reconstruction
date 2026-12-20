import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import parallel_drive as dl
from test_drive_fetch import Response


class Ranges(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.key = "sessions/B_A1_r2-right.zip"
        self.dest = self.root / self.key
        self.dest.parent.mkdir()
        self.data = bytes(range(37))
        self.md5 = hashlib.md5(self.data).hexdigest()
        self.part = self.dest.with_name("." + self.dest.name + "." + self.md5 + ".part")
        self.info = {
            "size": str(len(self.data)),
            "md5Checksum": self.md5,
            "id": "example",
        }
        self.addCleanup(dl.CANCEL.clear)
        for p in (patch.object(dl, "BLOCK", 4), patch.object(dl, "emit")):
            p.start()
            self.addCleanup(p.stop)

    def fetch(self, get):
        with patch.object(dl, "read_range", side_effect=get):
            dl.parallel(self.root, self.key, self.info, lambda: None, dl.Rate())

    def test_out_of_order_resume(self):
        self.part.write_bytes(self.data[:3])
        second = threading.Event()
        seen = []

        def get(_, item, a, b, rate):
            seen.append((a, b))
            if a == 3:
                self.assertTrue(second.wait(3))
            if a == 4:
                second.set()
            return self.data[a:b]

        self.fetch(get)
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(
            sorted(seen), [(3, 4)] + [(a, min(a + 4, 37)) for a in range(4, 37, 4)]
        )
        self.assertFalse(self.part.exists())

    def test_saved_later_blocks_survive_interruption(self):
        self.part.write_bytes(self.data[:4])
        ok = threading.Event()

        def fail(_, item, a, b, rate):
            if a == 4:
                self.assertTrue(ok.wait(3))
                raise dl.Stop("expired")
            if a == 8:
                ok.set()
            return self.data[a:b]

        with self.assertRaises(dl.Stop):
            self.fetch(fail)
        self.assertEqual(self.part.read_bytes(), self.data[:4])

        def resume(_, item, a, b, rate):
            self.assertNotEqual(a, 8)
            return self.data[a:b]

        self.fetch(resume)
        self.assertEqual(self.dest.read_bytes(), self.data)

    def test_md5_gate(self):
        with self.assertRaisesRegex(dl.Stop, "checksum"):
            self.fetch(lambda c, i, a, b, r: b"x" * (b - a))
        self.assertFalse(self.dest.exists())

    def test_range_metadata_and_expiry(self):
        client = Mock()
        for code in (200, 206, 401):
            client.get.return_value = Response(code, b"abc", "bytes 4-6/37")
            with self.assertRaises(dl.Stop):
                dl.read_range(client, self.info, 0, 3, dl.Rate())
        self.assertTrue(dl.CANCEL.is_set())

    def test_retry_and_throttle(self):
        client = Mock()
        client.get.side_effect = [Response(429), Response(206, b"abc", "bytes 0-2/37")]
        rate = dl.Rate()
        with patch.object(dl.CANCEL, "wait"):
            self.assertEqual(dl.read_range(client, self.info, 0, 3, rate), b"abc")
        rate.add(3)
        self.assertEqual(rate.workers, 4)

    def test_compare_windows(self):
        with patch.object(dl.time, "monotonic", side_effect=[0, 60, 120]):
            rate = dl.Rate()
            rate.add(100 << 20)
            self.assertEqual(rate.workers, 12)
            rate.add(101 << 20)
            self.assertEqual(rate.workers, 8)
