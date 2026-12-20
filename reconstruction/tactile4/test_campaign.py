import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from campaign import Spatial, causal, group, positions
from register import GRID, fit, rotation


class TestCampaign(unittest.TestCase):
    def test_all_materials_same_coordinate(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "README.md"
            p.write_text(
                "| `A1` | A | A1 | gap | 0, 0 | r2 |\n| `B2` | B | B2 | other | 0, 0 | r3 |\n| `pilot` | A | A1 | pilot | -1, 0 | r3 |\n"
            )
            coords = positions(p)
            self.assertEqual(set(coords), {"A1", "B2"})
            self.assertEqual([group(v) for v in coords.values()], ["test", "test"])

    def test_history_is_causal(self):
        rng = np.random.default_rng(17)
        x = rng.normal(0, 100, (80, 16))
        t = np.arange(80) / 6
        t[42:] += 1
        a = causal(x, t)
        np.testing.assert_allclose(a[:30], causal(x[:30], t[:30]))
        np.testing.assert_allclose(a[42:], causal(x[42:], t[42:]), atol=1e-6)

    def test_shared_spatial_symmetries(self):
        x = torch.randn(5, 6, 16)
        fm = Spatial("shared")
        f, s, c, z = fm(x, True)
        y = x.reshape(5, 6, 4, 4).flip(-1).flatten(2)
        f2, s2, c2, z2 = fm(y, True)
        for a, b in [
            (f, f2),
            (s, s2),
            (c * torch.tensor([-1.0, 1.0]), c2),
            (z.view(-1, 45, 45).flip(-1).flatten(1), z2),
        ]:
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        self.assertTrue((z >= 0).all())

    def test_lattice_with_outliers(self):
        rng = np.random.default_rng(17)
        origin = np.array([55, -84])
        rot = rotation(0.21)
        pts = GRID @ rot + origin + rng.normal(0, 0.3, GRID.shape)
        o, r, n, e = fit(np.vstack([pts[2:], [[104, 7], [135, 52]]]))
        self.assertGreaterEqual(n, 14)
        np.testing.assert_allclose(o, origin, atol=0.4)
        np.testing.assert_allclose(r, rot, atol=0.02)

    def test_invalid_pose(self):
        with self.assertRaises(ValueError):
            fit(np.zeros((7, 2)))


class TestDeployment(unittest.TestCase):
    def test_punch_guard(self):
        from mask import footprint

        a = footprint("D3", [0, 0]).reshape(45, 45)
        self.assertFalse(a[22, 22])
        self.assertTrue(a[22, 38])
        self.assertTrue(a[22, 6])
        self.assertTrue(footprint("A1", [0, 0]).reshape(45, 45)[22, 22])

    def test_parameters_reconstruct_field(self):
        x = torch.randn(4, 6, 16)
        for mode in ["field", "frame", "shared", "dense"]:
            m = Spatial(mode)
            true = m(x, True)[-1]
            p = m(x, "parameters")
            if mode == "dense":
                output = torch.nn.functional.interpolate(
                    p.reshape(-1, 1, 15, 15),
                    size=(45, 45),
                    mode="bilinear",
                    align_corners=True,
                ).flatten(1)
            else:
                from model import GRID

                delta = (GRID[None, None] - p[:, :, None, :2]) / p[:, :, None, 2:4]
                output = ((-0.5 * delta.square().sum(-1)).exp() * p[:, :, 4, None]).sum(
                    1
                )
            torch.testing.assert_close(output, true, atol=1e-5, rtol=1e-5)


class Holdouts(unittest.TestCase):
    def test_split_does_not_mix_held_out_families(self):
        from generalization import regroup

        names = [
            "A_A1_center",
            "B_A1_center",
            "A_A3_offset",
            "A_C1_offset",
            "B_D3_other",
        ]
        examples = [(k, np.array([[0, 0]]), {}) for k in names]
        g = regroup({"train": examples}, "tip")
        self.assertEqual([a[0] for a in g["test"]], names[3:])
        self.assertEqual([a[0] for a in g["val"]], names[2:3])
        for material in ["A", "B"]:
            g = regroup({"train": examples}, material)
            self.assertTrue(all(a[0][0] == material for a in g["test"]))
            self.assertTrue(all(a[0][0] != material for a in g["train"] + g["val"]))


if __name__ == "__main__":
    unittest.main()
