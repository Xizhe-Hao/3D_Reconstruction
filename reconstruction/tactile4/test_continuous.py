import io
import unittest
import zipfile

import numpy as np

from continuous import aligned_ids, clip_mask


class TestClips(unittest.TestCase):
    def test_join_excludes_bad_offsets_and_missing_images(self):
        with zipfile.ZipFile(io.BytesIO(), "w") as z:
            z.writestr(
                "cam/frames.csv", "capture_sequence_index,dt_ms\n3,40\n5,-41\n8,0\n"
            )
            for i in [3, 5]:
                z.writestr(f"cam/depth/{i:09d}.png", b"x")
            self.assertEqual(aligned_ids(z, "cam/"), {3})

    def test_occluded_and_single_view_removed(self):
        a = np.full((4, 2025), 2.5, dtype="f")
        a[1:, 0] = np.nan
        mask = np.zeros(2025, bool)
        mask[1] = True
        result = clip_mask(a, mask)
        self.assertEqual(result[:3].tolist(), [-32768, -32768, 250])
        self.assertIsNone(clip_mask(a, np.ones_like(mask)))


class TestReceiptRefresh(unittest.TestCase):
    def test_unique_verified_clips(self):
        import tempfile
        from pathlib import Path

        from refresh_clips import counts

        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "receipts.jsonl"
            log.write_text(
                '{"name":"samples/a.zip"}\n{"name":"video/c.zip"}\n{"name":"video/c.zip"}\n{"name":"video/x.part"}\n'
            )
            self.assertEqual(counts(log), (1, 1))

    def test_lock_lifetime(self):
        import fcntl
        import tempfile
        from pathlib import Path

        from refresh_clips import active
        from transfer.status import renewing

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "lock"
            self.assertFalse(renewing(path))
            with path.open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                self.assertTrue(active(path))
                self.assertTrue(renewing(path))
            self.assertFalse(active(path))
            self.assertFalse(renewing(path))


class TestTiles(unittest.TestCase):
    def test_depth_preview_masks_missing_pixels(self):
        from clip_tiles import preview

        img = np.zeros((216, 384), np.uint16)
        img[0, 1] = 1500
        result = preview(img)
        self.assertEqual(result[0, 0].tolist(), [0, 0, 0])
        self.assertTrue(result[0, 1].any())
        with self.assertRaises(ValueError):
            preview(img.astype("uint8"))
