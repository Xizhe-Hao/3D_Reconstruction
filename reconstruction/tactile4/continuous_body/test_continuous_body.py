import json
import unittest
from pathlib import Path

import numpy as np
import torch

from calibrate import branches, interpolate
from evaluate_body import predict, select, whole
from infer_body import reconstruct
from signals_body import counts, meta


class Continuous(unittest.TestCase):
    def test_area_and_missing(self):
        a = np.array([[2.0, np.nan], [3.0, np.nan]])
        b = np.array([[4.0], [6.0]])
        r = whole(np.zeros_like(a), a, b * 0, b * 0, b, b, np.array([True, False]))
        self.assertAlmostEqual(r["height_loaded"], (2 + 4 * 4) / 5)
        self.assertAlmostEqual(r["height"], 4.5)
        self.assertAlmostEqual(r["edge_loaded"], 4.0)

    def test_relaxation_causal(self):
        t = np.arange(5) * 0.6
        r = branches(np.array([0.0, 1.0, 1.0, 1.0, 0.0]), t)
        np.testing.assert_allclose(r[1], 1)
        np.testing.assert_allclose(r[2, 1:], np.exp([-1, -0.1]))
        np.testing.assert_allclose(r[:4], branches(np.r_[0.0, 1.0, 1.0, 1.0], t[:4]))
        self.assertLess(r[4, 1], 0.0)

    def test_knots(self):
        u = np.array([0.0, 0.2, 1.0, 2.0])
        np.testing.assert_allclose(
            interpolate(np.array([1.0, 6.0, 10.0]), u), [1, 2, 6, 10]
        )

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            reconstruct(
                np.zeros((2, 16)), [1, 1], [0, 0], [-65, 75, -94, 88], "B", "A1"
            )


@unittest.skipUnless(Path("run/report.json").is_file(), "private outputs required")
class Release(unittest.TestCase):
    def test_audit(self):
        report = json.loads(Path("run/report.json").read_text())
        self.assertEqual(report["counts"], counts())
        self.assertEqual(report["chosen"], select(report["val"]["metrics"]))
        self.assertEqual(
            set(json.loads(Path("site/cases.json").read_text())),
            set(report["test"]["sessions"]),
        )
        for part, count in zip(("train", "val", "test"), [96454, 11940, 20056]):
            info = report[part]
            self.assertEqual(info["frames"], count)
            for n, r in info["details"].items():
                self.assertEqual(meta()[n]["part"], part)
                self.assertGreater(r["minJ"], 0.05)
                self.assertLess(max(r["qc"]), 0.0001)
                if r["convergence"]:
                    self.assertLess(max(r["convergence"][:2]), 0.03)

    def test_standalone(self):
        torch.set_num_threads(1)
        n = "B_A1_r2-right"
        with (
            np.load("learning/" + n + ".npz") as l,
            np.load("cache/" + n + ".npz") as c,
            np.load("fit/" + n + ".npz") as f,
            np.load("obs/" + n + ".npz") as o,
        ):
            end = int(np.flatnonzero(l["load"] > 8)[0]) + 8
            v = reconstruct(
                500 * np.sinh(l["x"][:end, 0]),
                c["t"][:end],
                o["xy"],
                o["bb"],
                "B",
                "A1",
            )
            method = json.loads(Path("run/selected.json").read_text())["model"]
            a, b = predict(n, c, o, f, method)
            for k, x, tol in [
                ("patch", c["p"], 0.002),
                ("outer", a, 0.01),
                ("edge", b, 0.005),
                ("reaction", f["force"], 0.005),
            ]:
                np.testing.assert_allclose(v[k], x[:end], atol=tol)
