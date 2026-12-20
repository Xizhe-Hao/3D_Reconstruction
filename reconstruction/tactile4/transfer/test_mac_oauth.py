import importlib.util
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

if importlib.util.find_spec("google_auth_oauthlib"):
    import mac_oauth as m


@unittest.skipUnless(
    importlib.util.find_spec("google_auth_oauthlib"), "Mac OAuth environment required"
)
class TestMac(unittest.TestCase):
    def setUp(self):
        self.credentials = Mock(token="test-short", refresh_token="private")
        self.broker = m.Broker(self.credentials, "test", "own")
        self.addCleanup(m.STOP.clear)

    def test_auth_options(self):
        with patch.object(m.InstalledAppFlow, "from_client_config") as create:
            m.authorize({}, "test")
            args = create.return_value.run_local_server.call_args.kwargs
            self.assertEqual(args["host"], "127.0.0.1")
            self.assertEqual(args["port"], 0)
            self.assertEqual(args["access_type"], "offline")
            self.assertIsNone(args["authorization_prompt_message"])
            self.assertTrue(create.call_args.kwargs["autogenerate_code_verifier"])
            self.assertEqual(create.call_args.kwargs["scopes"], [m.SCOPE])
            browser = m.webbrowser.get(args["browser"])
            self.assertEqual(browser.args, ["-a", "Google Chrome", "%s"])

    def test_simultaneous_expiry(self):
        with patch.object(m, "validate", return_value=3500):
            self.assertEqual(self.broker.lease(), ("test-short", 1))
            with ThreadPoolExecutor(4) as pool:
                leases = list(pool.map(self.broker.lease, [1] * 4))
            self.assertEqual(leases, [("test-short", 2)] * 4)
            self.credentials.refresh.assert_called_once()

    def test_lanes_only_receive_access(self):
        with (
            patch.object(m, "validate", return_value=3500),
            patch.object(m, "dispatch", side_effect=[41, 0]) as dispatch,
        ):
            m.run_lane("sample", self.broker)
            self.assertEqual(
                [c.args for c in dispatch.call_args_list],
                [("sample", "test-short")] * 2,
            )

    def test_reject_no_refresh(self):
        with self.assertRaises(m.InvalidGrant):
            m.Broker(Mock(refresh_token=None), "test", "own")

    def test_reject_wrong_scope_or_account(self):
        with (
            patch.object(m.requests, "post") as post,
            patch.object(m.requests, "get") as get,
        ):
            info = {"scope": "wrong", "aud": "own", "expires_in": 3500}
            r = post.return_value.__enter__.return_value
            r.status_code = 200
            r.json.return_value = info
            with self.assertRaises(m.InvalidGrant):
                m.validate("ya29.test", "test", "own")
            get.assert_not_called()
            info["scope"] = m.SCOPE
            s = get.return_value.__enter__.return_value
            s.status_code = 200
            s.json.return_value = {"user": {"emailAddress": "other"}}
            with self.assertRaises(m.InvalidGrant):
                m.validate("ya29.test", "test", "own")
            with self.assertRaises(m.InvalidGrant):
                m.validate("ya29.test", "other", "different")
            self.assertEqual(m.validate("ya29.test", "other", "own"), 3500)

    def test_desktop_pinned_endpoints(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "app.json"
            data = {
                "client_id": "example.apps.googleusercontent.com",
                "client_secret": "fixture",
                "token_uri": "https://invalid.invalid",
            }
            p.write_text(json.dumps({"web": data}))
            with self.assertRaises(m.InvalidGrant):
                m.desktop_config(p)
            p.write_text(json.dumps({"installed": data}))
            config = m.desktop_config(p)
            self.assertEqual(config["installed"]["token_uri"], m.TOKEN)
            flow = m.InstalledAppFlow.from_client_config(
                config, scopes=[m.SCOPE], autogenerate_code_verifier=True
            )
            flow.redirect_uri = "http://127.0.0.1:1234/"
            url, _ = flow.authorization_url(access_type="offline")
            self.assertIn("code_challenge_method=S256", url)
