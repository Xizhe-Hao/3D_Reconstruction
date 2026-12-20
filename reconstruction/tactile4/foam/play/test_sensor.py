import unittest

import numpy as np
import torch
from train_sensor import KNOTS, TIPS, Transducer, calibrated_curve, features


class Sensor(unittest.TestCase):
    def test_location_reflects(self):
        for tip in TIPS:
            a = features([21.5, 10.75], tip, True, 9, 6)
            b = features([-21.5, 10.75], tip, True, 9, 6)
            np.testing.assert_allclose(
                a.reshape(4, 4, -1), b.reshape(4, 4, -1)[:, ::-1]
            )

    def test_range_and_zero(self):
        m = Transducer()
        x = torch.tensor(features([0, 0], "B2", True, [0, 10], [0, 8]))
        y = m(x)
        self.assertEqual(y.shape, (2, 16))
        self.assertTrue((y[0] == 0).all())
        self.assertTrue(((y[1] >= 0) & (y[1] < 2250)).all())

    def test_curve(self):
        f = np.linspace(0.5, 23, 200)
        d = calibrated_curve(f, f * 0.75 + 2 * np.sin(f))
        self.assertEqual(len(d), len(KNOTS))
        self.assertEqual(d[0], 0)
        self.assertTrue(np.all(np.diff(d) >= 0))
