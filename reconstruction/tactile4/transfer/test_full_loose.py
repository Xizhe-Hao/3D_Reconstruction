import tempfile
import unittest
import zipfile
from pathlib import Path

from full_loose import Stop, checked_pack, digest


class VerifyLoose(unittest.TestCase):
    def test_no_partial_or_wrong_data(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d).resolve() / "S"
            target = folder.parent / "S.zip"
            items = {}
            for k, b in [
                ("cam/frames.csv", b"capture_sequence_index\n42\n"),
                ("cam/color/000000042.jpg", b"jpg"),
                ("cam/depth/000000042.png", b"png"),
            ]:
                path = folder / k
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b)
                items[k] = {"md5Checksum": digest(path)}
            with self.assertRaises(Stop):
                checked_pack(folder, dict(list(items.items())[:-1]), target, ["cam"])
            self.assertFalse(target.exists())
            path.write_bytes(b"corrupt")
            with self.assertRaises(Stop):
                checked_pack(folder, items, target, ["cam"])
            self.assertFalse(target.exists())
            path.write_bytes(b"png")
            checked_pack(folder, items, target, ["cam"])
            with zipfile.ZipFile(target) as z:
                self.assertEqual(len(z.infolist()), 3)
                self.assertEqual(z.read("S/cam/depth/000000042.png"), b"png")
