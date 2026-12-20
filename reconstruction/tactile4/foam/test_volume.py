import unittest
from pathlib import Path

import numpy as np

from expand import axis, solve


class Mechanics(unittest.TestCase):
    def test_patch_interior(self):
        x = axis(-64, 76)
        self.assertTrue(np.all(np.diff(x) > 0))
        np.testing.assert_allclose(x[abs(x) <= 44], np.linspace(-44, 44, 9))

    @unittest.skipUnless(
        Path("run/tlmpm.so").exists(), "build the reference-grid solver first"
    )
    def test_kinematics(self):
        x = axis(-66, 66)
        z = np.linspace(-60, 0, 7)
        grid = np.meshgrid(x, x)
        boundary = np.maximum(abs(grid[0]), abs(grid[1])) <= 44
        d = np.zeros((4, len(x), len(x)))
        d[1:] = 6
        u, j = solve(x, x, z, d)
        self.assertTrue(0.5 < j < 1.0)
        np.testing.assert_allclose(u[0], 0, atol=1e-10)
        np.testing.assert_allclose(u[:, 0], 0)
        np.testing.assert_allclose(u[-1, -1, :, :, 2][boundary], -6)
        self.assertLess(u[-1, -1, len(x) // 2, -2, 2], -0.1)
        self.assertGreater(np.max(u[-1, :, :, -1, 0]), 0.01)
        np.testing.assert_allclose(u[:, :, :, ::-1, 0], -u[:, :, :, :, 0], atol=1e-6)
        with self.assertRaises(ValueError):
            solve(x, x, z, d, nu=0.5)
