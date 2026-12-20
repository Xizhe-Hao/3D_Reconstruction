import unittest
from pathlib import Path

import numpy as np
import torch

from body_data import combine
from body_fit import grid, observe, simulate
from body_train import body_loss


class BodyTests(unittest.TestCase):
    def test_explicit_surface_checkpoint(self):
        from tempfile import TemporaryDirectory

        from infer_surface import load_checkpoint
        from learn import Surface

        model = Surface(8)
        with TemporaryDirectory() as tmp:
            f = Path(tmp) / "whole.pt"
            torch.save({"n": 8, "state": model.state_dict()}, f)
            recovered = load_checkpoint(f)
            x = torch.rand(1, 6, 16)
            torch.testing.assert_close(model(x)[0], recovered(x)[0])

    def test_bad_camera_rejection(self):
        a = np.array(
            [
                [1.0, np.nan, 2.0],
                [1.2, np.nan, 4.0],
                [10.0, np.nan, 12.0],
                [1.0, 3.0, 30.0],
            ]
        )
        v = combine(a, 2, 1.5)
        self.assertAlmostEqual(v[0], 1.0)
        self.assertTrue(np.isnan(v[1:]).all())

    def test_edge_loss_reaches_surface(self):
        x = torch.zeros(1, 2025, requires_grad=True)
        m = torch.zeros(1, 81)
        inv = torch.ones(1, 81, 1) / 81
        pred = torch.zeros(1, 30)
        jac = torch.ones(1, 1, 30)
        gt = torch.full_like(pred, torch.nan)
        gt[:, 1] = 1
        loss = body_loss(x, m, inv, pred, jac, gt)
        loss.backward()
        self.assertLess(float(x.grad.sum()), 0)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_inward_sign(self):
        g = grid([-66, 66, -88, 88], 60)
        x, y, z = g
        u = np.zeros((1, len(z), len(y), len(x), 3))
        u[:, :, :, 0, 0] = 1
        u[:, :, :, -1, 0] = -1
        u[:, :, 0, :, 1] = 1
        u[:, :, -1, :, 1] = -1
        a, b = observe(g, u)
        np.testing.assert_allclose(b, 1)
        np.testing.assert_allclose(a, 0)

    @unittest.skipUnless(Path("run/full.so").exists(), "compile full_mpm.cpp")
    def test_coupling(self):
        g = grid([-66, 66, -88, 88], 60)
        x, y, _z = g
        small = np.zeros((2, len(y), len(x)))
        u, R, _ = simulate(*g, small, 0, 10)
        np.testing.assert_allclose(u, 0, atol=1e-10)
        np.testing.assert_allclose(R, 0, atol=1e-10)
        u, R, J = simulate(*g, small, 0, 10, loads=np.array([0.0, 110.0]))
        self.assertGreater(R[1], 0.0)
        self.assertLess(u[1, -1, len(y) // 2, len(x) // 2, 2], 0)
        self.assertGreater(J, 0.5)
        np.testing.assert_allclose(u[:, 0], 0)
        self.assertGreater(abs(u[1, -1, :, :, 0]).max(), 0.0001)
