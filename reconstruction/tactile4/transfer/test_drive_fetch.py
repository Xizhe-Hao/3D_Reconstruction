import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import drive_fetch as d


class Response:
    def __init__(self, status, data=b"", region=""):
        self.status_code = status
        self.headers = {"Content-Range": region}
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        pass

    def iter_content(self, size):
        yield self.data


class DriveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.key = "sessions/A_01.zip"
        self.path = self.root / self.key
        self.path.parent.mkdir()
        self.md5 = hashlib.md5(b"abcdefgh").hexdigest()
        self.part = self.path.with_name(".A_01.zip." + self.md5 + ".part")
        self.info = {"id": "abc", "size": "8", "md5Checksum": self.md5}
        self.addCleanup(d.CANCEL.clear)

    def test_resume_partial_file(self):
        self.part.write_bytes(b"abc")
        with patch.object(
            d, "request", return_value=Response(206, b"defgh", "bytes 3-7/8")
        ) as get:
            d.fetch(None, self.root, self.key, self.info)
            self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=3-7")
        self.assertEqual(self.path.read_bytes(), b"abcdefgh")
        self.assertFalse(self.part.exists())

    def test_bad_range_cannot_overwrite_partial(self):
        self.part.write_bytes(b"abc")
        for response in [
            Response(206, b"efgh", "bytes 4-7/8"),
            Response(200, b"abcdefgh"),
        ]:
            with (
                patch.object(d, "request", return_value=response),
                self.assertRaises(d.Stop),
            ):
                d.fetch(None, self.root, self.key, self.info)
            self.assertEqual(self.part.read_bytes(), b"abc")
            self.assertFalse(self.path.exists())

    def test_digest_required(self):
        with (
            patch.object(d, "request", return_value=Response(200, b"abcdefgX")),
            self.assertRaises(d.Stop),
        ):
            d.fetch(None, self.root, self.key, self.info)
        self.assertFalse(self.path.exists())

    def test_expired(self):
        class Expired:
            def get(self, *a, **kw):
                return Response(401)

        with self.assertRaisesRegex(d.Stop, "expired"):
            d.fetch(Expired(), self.root, self.key, self.info)
        self.assertTrue(d.CANCEL.is_set())
        self.assertFalse(self.path.exists())

    def test_allowlist_and_no_shortcuts(self):
        top = {
            k: {"mimeType": d.FOLDER, "id": k}
            for k in ("sessions", "code", "calibration")
        }
        good = dict(
            self.info, mimeType="application/zip", capabilities={"canDownload": True}
        )
        entries = {
            "A_01.zip": good,
            "other.zip": good,
            "A_02.zip": dict(good, mimeType="application/vnd.google-apps.shortcut"),
        }
        with patch.object(d, "listing", side_effect=[top, {}, {}, entries]):
            files = d.selected(None, "folder", {"A_01.zip", "A_02.zip"})
        self.assertEqual(list(files), [self.key])
