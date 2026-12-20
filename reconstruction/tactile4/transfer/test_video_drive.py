import io
import unittest
import zipfile
from unittest.mock import patch

from partial_clip import select
from sample_drive import Archived
from video_drive import region


def fixture():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("session/a", b"alpha")
        z.writestr("session/b", b"bravo")
    return buf.getvalue()


class Clip(unittest.TestCase):
    def test_growth_crc(self):
        data = fixture()
        wanted = {"session/b"}
        self.assertEqual(select(io.BytesIO(data), wanted), {"session/b": b"bravo"})
        with self.assertRaises(EOFError):
            select(io.BytesIO(data[: data.index(b"bravo") + 1]), wanted)
        with self.assertRaises(ValueError):
            select(io.BytesIO(data.replace(b"bravo", b"broke")), wanted)

    def test_camera_range(self):
        data = fixture()
        item = {"size": len(data)}

        def read(c, i, a, b):
            return data[a:b]

        with (
            patch("sample_drive.download", side_effect=read),
            patch("video_drive.download", side_effect=read),
        ):
            reader = Archived(None, item, "session")
            self.assertEqual(
                region(reader, None, item, ["session/b"]), {"session/b": b"bravo"}
            )


class Progress(unittest.TestCase):
    def test_partial_duplicate_and_excluded_subset(self):
        from status import progress

        inv = {"count": 1, "missing": ["b.zip"], "bytes": 320}
        rows = [{"folder": n, "tactile_frames": 20} for n in "ab"]
        result = progress(
            inv,
            rows,
            {".a.zip.abc.part": 27, "a.zip": 320, "unknown.zip": 50},
            {"samples/a.zip", "signals/a.zip", "signals/b.zip"},
        )
        self.assertEqual(
            (
                result["bytes"],
                result["estimate"],
                result["complete"],
                result["signals"],
                result["samples"],
            ),
            (320, 640, 0, 2, 1),
        )
