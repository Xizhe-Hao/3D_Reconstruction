import ctypes
import io
import json
import unittest
import zipfile
from pathlib import Path

import numpy as np
import torch
from assess import measures
from fit_material import shape
from full_data import qualified
from infer_adc import Ensemble, infer, selected
from rebuild import DEST, ROOT, pointer
from reconstruct import fuse
from train_all import make


class Methods(unittest.TestCase):
    def test_single_ignores_histories(self):
        net = make("single8")
        a = torch.randn(3, 6, 16)
        b = a.clone()
        b[:, 1:] = torch.randn_like(b[:, 1:])
        torch.testing.assert_close(net(a)[0], net(b)[0])

    def test_shared_reflection(self):
        m = make("shared8")
        x = torch.randn(3, 6, 4, 4)
        a, b = m(x)
        p, _q = m(x.flip(3))
        self.assertEqual(b.shape[1], 64)
        torch.testing.assert_close(
            a.view(-1, 45, 45).flip(2), p.view(-1, 45, 45), rtol=1e-4, atol=2e-5
        )

    def test_metrics_mask_and_load(self):
        y = np.array([[1.0, 2.0, np.nan], [0.0, 5.0, 0.0]])
        r = measures(abs(y), y, np.array([0.0, 2.0]))
        self.assertAlmostEqual(r["visible"], 1.6)
        self.assertAlmostEqual(r["dent"], 3.5)
        self.assertAlmostEqual(r["loaded"], 5 / 3)
        self.assertEqual(r["active_dent"], 5.0)

    def test_two_views_required(self):
        q = {"count": 2, "rest": 0.1, "coverage": 0.82, "median_error": 0.5}
        self.assertTrue(qualified(q))
        self.assertFalse(qualified({**q, "count": 1}))
        self.assertFalse(qualified({**q, "rest": None}))

    def test_twin_tip_shape(self):
        phi = shape((0.0, 0.0), "D3", 16).reshape(45, 45)
        self.assertGreater(phi[22, 6], phi[22, 22])
        np.testing.assert_allclose(phi, phi[:, ::-1], atol=1e-7)

    @unittest.skipUnless(Path("fast.so").exists(), "Build libdeflate projection first")
    def test_cpp_fusion(self):
        raw = np.random.default_rng(1).normal(1, 2, (4, 5, 2025)).astype("f")
        raw[:, 1, :] = np.nan
        raw[0, 1, :] = 0.0
        raw[0, 2, 30:] = np.nan
        a = np.empty_like(raw[0])
        b = np.empty_like(a, dtype="u1")
        lib = ctypes.CDLL(str(Path("fast.so").resolve()))
        lib.fuse4.restype = None
        lib.fuse4(pointer(raw), 5, pointer(a), pointer(b))
        for i in range(5):
            arr, src = fuse(raw[:, i])
            ok = (src & (src - 1)) != 0
            np.testing.assert_allclose(a[i], np.where(ok, arr, np.nan), equal_nan=True)
            np.testing.assert_array_equal(b[i], np.where(ok, src, 0))


@unittest.skipUnless(
    Path("site/report.json").exists(), "Requires a completed private export"
)
class Released(unittest.TestCase):
    def test_data_and_splits(self):
        data = json.loads(Path("site/report.json").read_text())
        ss = data["sessions"]
        self.assertEqual(len(ss), 62)
        self.assertEqual(sum(r["images"] for r in ss.values()), 579471)
        splits = {
            k: {tuple(t["xy"]) for t in ss.values() if t["part"] == k}
            for k in ["train", "val", "test"]
        }
        self.assertEqual(
            sum(map(len, splits.values())), len(set.union(*splits.values()))
        )
        self.assertEqual(
            data["models"]["shared8"]["pooled"]["n"],
            sum(r["learn"] for r in ss.values() if r["part"] == "test"),
        )
        for fit in data["fit"].values():
            self.assertTrue(all(ss[n]["part"] == "train" for n in fit["train"]))
        for path in DEST.glob("*.npz"):
            with np.load(path) as f:
                s = f["source"]
                y = f["drop"]
                self.assertTrue(np.array_equal(np.isfinite(y), (s & (s - 1)) != 0))

    def test_standalone_matches_replay(self):
        net = Ensemble(selected()).eval()
        root = Path("site/replay")
        for r in json.loads((root / "data.json").read_text())["clips"]:
            n = r["name"]
            with zipfile.ZipFile(ROOT / "signals" / (n + ".zip")) as f:
                pred = infer(
                    net, io.StringIO(f.read(n + "/sensor_raw.csv").decode("utf-8-sig"))
                )
            ii = np.searchsorted(pred["frame"], r["ids"])
            np.testing.assert_array_equal(pred["frame"][ii], r["ids"])
            data = np.fromfile(root / r["binary"], "<i2").reshape(len(ii), -1)
            np.testing.assert_allclose(
                pred["drop_mm"][ii].reshape(len(ii), -1),
                data[:, :2025] / 100,
                atol=0.0051,
            )


if __name__ == "__main__":
    unittest.main()
