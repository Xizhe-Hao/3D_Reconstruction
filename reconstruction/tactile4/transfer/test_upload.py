import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path

from upload import RECEIVE, identify, sha, fingerprint, upload_one


class TestUpload(unittest.TestCase):
    def test_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, expected in [
                ("A_B1_offset.zip", "sessions/A_B1_offset.zip"),
                ("A_B1_offset.zip.crdownload", None),
                ("unrelated.zip", None),
                (
                    "calibration-20261220T130500Z-1-001.zip",
                    "bundles/calibration-20261220T130500Z-1-001.zip",
                ),
                ("d405_world_333.json", "calibration/d405_world_333.json"),
            ]:
                path = Path(tmp) / name
                path.touch()
                self.assertEqual(identify(path, {"A_B1_offset.zip"}), expected)

    def test_cleanup_requires_unchanged_verified_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "A.zip"
            key = "sessions/A.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("payload", "data")
            with (
                patch("upload.transfer", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                upload_one(path, key, "host", "dir", fingerprint(path), True)
            self.assertTrue(path.exists())
            before = fingerprint(path)

            def replace(*args):
                path.unlink()
                with zipfile.ZipFile(path, "w") as z:
                    z.writestr("payload", "new")
                return "aaa"

            with (
                patch("upload.transfer", side_effect=replace),
                self.assertRaises(OSError),
            ):
                upload_one(path, key, "host", "dir", before, True)
            self.assertTrue(path.exists())
            with patch("upload.transfer", return_value=sha(path)):
                upload_one(path, key, "host", "dir", fingerprint(path), False)
                self.assertTrue(path.exists())
                upload_one(path, key, "host", "dir", fingerprint(path), True)
                self.assertFalse(path.exists())
                meta = Path(tmp) / "sessions.csv"
                meta.write_text("manifest")
                upload_one(meta, meta.name, "host", "dir", fingerprint(meta), True)
                self.assertTrue(meta.exists())

    def test_corruption_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "A.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("p", "text")
            path.write_bytes(path.read_bytes().replace(b"text", b"bad!"))
            with patch("upload.transfer") as send, self.assertRaises(ValueError):
                upload_one(
                    path, "sessions/A.zip", "host", "dir", fingerprint(path), True
                )
            send.assert_not_called()
            self.assertTrue(path.exists())

    def test_interrupted_resume_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.write_bytes(b"123456")
            dest = Path(tmp) / "dst"

            def run(data):
                return subprocess.run(
                    [sys.executable, "-c", RECEIVE, tmp, "dst", sha(src), "6"],
                    input=data,
                    capture_output=True,
                )

            self.assertNotEqual(run(b"123").returncode, 0)
            self.assertFalse(dest.exists())
            self.assertIn(b"OFFSET 3", run(b"456").stdout)
            self.assertEqual(dest.read_bytes(), src.read_bytes())
            self.assertEqual(run(b"").returncode, 0)
            src.write_bytes(b"abcdef")
            self.assertNotEqual(run(b"abcdef").returncode, 0)
            self.assertEqual(dest.read_bytes(), b"123456")


if __name__ == "__main__":
    unittest.main()
