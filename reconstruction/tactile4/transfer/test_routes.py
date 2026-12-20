import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

from fast_relay import HEAD, pieces, transfer


class Routes(unittest.TestCase):
    def setUp(self):
        self.name = "depth/sample.zip"
        self.api = Mock(
            ALLOWED={self.name},
            CHUNK=4,
            BASE="data/",
            INFO="info",
            SEND="send",
            FETCH="fetch",
        )
        self.parts = [[4, "a" * 64], [4, "b" * 64], [1, "c" * 64]]
        self.info = (9, "d" * 64, self.parts)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        Path(".receiver-hostname").write_text("receiver-test")

    def test_reject_invalid_source_or_parts(self):
        with self.assertRaises(ValueError):
            transfer(self.api, "depth/../sample.zip")
        with self.assertRaises(ValueError):
            transfer(self.api, self.name, "any")
        with self.assertRaises(ValueError):
            pieces(self.api, self.name, 9, "d" * 64, list(reversed(self.parts)))
        self.api.remote.assert_not_called()

    def test_skips_existing_and_preserves_order(self):
        self.api.remote.side_effect = [self.info, [True, False, True], [200], 9]
        with redirect_stdout(StringIO()):
            transfer(self.api, self.name)
        info, head, put, fetch = self.api.remote.call_args_list
        self.assertEqual(info.args, ("a800-1", "info"))
        self.assertEqual(head.args, ("engine3", HEAD))
        self.assertEqual(head.kwargs["receiver"], "receiver-test")
        self.assertEqual(put.args, ("a800-1", "send"))
        self.assertEqual(put.kwargs["parts"][0]["offset"], 4)
        self.assertEqual(fetch.args, ("engine3", "fetch"))
        self.assertEqual([p["offset"] for p in fetch.kwargs["parts"]], [0, 4, 8])
        self.assertEqual(
            json.loads(Path("receipts.jsonl").read_text())["sha256"], self.info[1]
        )

    def test_retry_and_legacy_install(self):
        from unittest.mock import patch

        from depth_relay import deliver

        with patch("fast_relay.transfer") as send:
            deliver(self.api, self.name, 2)
            send.assert_called_once_with(self.api, self.name, "rsi-5090")
            Path(".receiver-hostname").unlink()
            deliver(self.api, self.name, 0)
            self.api.relay.assert_called_once_with(self.name)

    def test_bad_inventory_no_upload(self):
        self.api.remote.side_effect = [self.info, [1, None, False]]
        with self.assertRaises(RuntimeError):
            transfer(self.api, self.name)
        self.assertEqual(self.api.remote.call_count, 2)
        self.assertFalse(Path("receipts.jsonl").exists())

    def test_incomplete_no_receipt(self):
        self.api.remote.side_effect = [self.info, [True, True, True], 8]
        with redirect_stdout(StringIO()), self.assertRaises(RuntimeError):
            transfer(self.api, self.name)
        self.assertFalse(Path("receipts.jsonl").exists())


class Proxy(unittest.TestCase):
    def test_private_route_and_fallback(self):
        from contextlib import ExitStack, nullcontext
        from unittest.mock import patch

        from mac_route import UPSTREAM, select_upstream

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            path = Path(tmp) / "node"
            self.assertEqual(select_upstream(stack, path), UPSTREAM)
            path.write_text("main/one")
            with (
                patch(
                    "proxy_compare.nodes", return_value={"main/one": {"name": "one"}}
                ),
                patch(
                    "proxy_compare.isolated",
                    return_value=nullcontext({"main/one": 4321}),
                ) as setup,
            ):
                self.assertEqual(select_upstream(stack, path), ("127.0.0.1", 4321))
                setup.assert_called_once_with({"main/one": {"name": "one"}})
                path.write_text("main/missing")
                self.assertEqual(select_upstream(stack, path), UPSTREAM)
