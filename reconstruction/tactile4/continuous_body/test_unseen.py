import json
import unittest
from pathlib import Path

import numpy as np
import torch
from contact_field import meta

from geometry3d import chamfer, scene, summary
from infer_unseen import reconstruct
from localize import TOOLS, evidence


class Unseen(unittest.TestCase):
    def test_euclidean_bidirectional(self):
        a = np.array([[0, 0, 0], [0, 6, 8]])
        self.assertAlmostEqual(chamfer(a, a), 0)
        self.assertAlmostEqual(chamfer(a, a[:1]), 2.5)
        self.assertAlmostEqual(chamfer(a[:1], a[1:]), 10)

    def test_known_has_no_estimated_location(self):
        args = (
            np.array([[3, 4], [6, 8], [80, 12]]),
            np.array([0, 1, 1]),
            np.zeros(2),
            0,
            np.array([True, True, False]),
        )
        self.assertEqual(summary(*args, "known"), {})
        self.assertEqual(summary(*args, "blind")["position"], 7.5)
        self.assertEqual(summary(*args, "blind")["accuracy"], 0.5)
        self.assertNotIn("accuracy", summary(*args, "posed"))

    def test_side_translation(self):
        g = (np.linspace(-60, 60, 5), np.linspace(-80, 80, 5), np.linspace(-60, 0, 5))
        y = np.full((1, 2601), np.nan)
        y[0, 1300] = 0
        disp = np.zeros((1, 5, 5, 5, 3))
        ref = np.zeros(2156)
        ref[24] = -60
        obs = np.full((1, 2156), np.nan)
        obs[0, 24] = 2
        row = scene(g, y, y, ref, obs, disp)
        np.testing.assert_allclose(row[0], [1, 1, 2, 1, 1])
        disp[:, :, :, :, 0] = 2
        self.assertEqual(scene(g, y, y, ref, obs, disp)[0, 0], 0)

    def test_prefix_only(self):
        x = np.random.default_rng(1).normal(size=(170, 1, 16))
        stroke = np.arange(170) / 10
        np.testing.assert_allclose(
            evidence(x, stroke)[:82], evidence(x[:82], stroke[:82]), atol=1e-6
        )

    def test_reject_leaked_xy(self):
        with self.assertRaises(ValueError):
            reconstruct(
                np.zeros((3, 16)), np.arange(3), [-65, 71, -89, 96], "B", xy=[0, 0]
            )

    @unittest.skipUnless(
        Path("run/comparison.json").exists(), "private inference artifacts required"
    )
    def test_matched_evaluation(self):
        rows = json.loads(Path("run/comparison.json").read_text())
        for k in ("train", "val", "test"):
            r = rows[k]
            self.assertEqual(r["blind"]["position"], r["posed"]["position"])
            for m in ("posed", "blind"):
                for q in (
                    "top_points",
                    "side_points",
                    "top_points_loaded",
                    "side_points_loaded",
                ):
                    self.assertEqual(r["known"][q], r[m][q])
        self.assertEqual(
            set(rows["cases"]), {n for n, r in meta().items() if r["part"] == "test"}
        )

    @unittest.skipUnless(
        Path("blind/B_A1_r2-right.npz").exists(), "private inference artifacts required"
    )
    def test_no_labels_match_replay(self):
        torch.set_num_threads(1)
        n = "B_A1_r2-right"
        with (
            np.load("learning/" + n + ".npz") as a,
            np.load("cache/" + n + ".npz") as c,
            np.load("obs/" + n + ".npz") as o,
            np.load("blind/" + n + ".npz") as ref,
        ):
            stop = int(np.where(a["load"] > 8)[0][0]) + 4
            res = reconstruct(
                500 * np.sinh(a["x"][:stop, 0]), c["t"][:stop], o["bb"], "B"
            )
            np.testing.assert_allclose(res["xy"], ref["xy"][:stop], atol=0.005)
            np.testing.assert_array_equal(
                res["tool"], np.asarray(TOOLS)[ref["tip"][:stop]]
            )
            np.testing.assert_allclose(res["patch"], ref["p"][:stop], atol=0.005)
            np.testing.assert_allclose(res["reaction"], ref["force"][:stop], atol=0.005)
