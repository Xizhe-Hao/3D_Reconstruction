import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from upload import RECEIVE, identify, sha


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
