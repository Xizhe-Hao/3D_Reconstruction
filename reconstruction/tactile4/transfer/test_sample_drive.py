import unittest
from unittest.mock import patch
import io, zipfile
from sample_drive import Archived, key_frames


class Samples(unittest.TestCase):
    def test_selected_zip_only(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("name/start", b"hello")
            z.writestr("name/large", b"x" * (6 << 20))
            z.writestr("name/last", b"end")
        data = buf.getvalue()
        with patch(
            "sample_drive.download", side_effect=lambda c, i, a, b: data[a:b]
        ) as get:
            reader = Archived(None, {"size": len(data)}, "name")
            self.assertEqual(reader.read("start"), b"hello")
            self.assertEqual(reader.read("last"), b"end")
            self.assertEqual(get.call_count, 2)

    def test_frame_intersection(self):
        labels = "frame_index,load_N\n" + "".join(
            f"{i},{i % 60}\n" for i in range(1000)
        )
        ids = key_frames(labels.encode(), set(range(1000)) - {0, 59})
        self.assertEqual(ids[:3], [1, 5, 9])
        self.assertEqual(len(ids), 11)
        self.assertNotIn(59, ids)
