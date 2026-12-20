import io
import unittest

import numpy as np
import torch

from infer_surface import infer
from learn import Surface, objective
from physics import amplitude, basis, forward, mode


class TestFoam(unittest.TestCase):
    def test_freeze_prevents_extra_sessions(self):
        import tempfile
        from pathlib import Path

        from prepare import choose_sessions

        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "metrics.json"
            p.write_text('{"sessions":{"a":{"expanded":true},"b":{"expanded":false}}}')
            self.assertEqual(choose_sessions({"a", "b"}, set(), p), ["a"])
            with self.assertRaises(ValueError):
                choose_sessions({"b"}, set(), p)
            with self.assertRaises(ValueError):
                choose_sessions({"a", "b"}, {"b"}, p)

    def test_projection_missing_punch(self):
        phi, area = mode((0, 0), 16.0)
        self.assertGreater(area, 350)
        self.assertLessEqual(phi.max(), 1.0001)
        obs = 12 * phi
        obs[phi > 0.7] = np.nan
        self.assertAlmostEqual(float(amplitude(obs, phi)), 12.0)
        with self.assertRaises(ValueError):
            amplitude(np.full_like(phi, np.nan), phi)

    def test_inverse_and_relaxation(self):
        t = np.arange(30) * 0.7
        d = np.minimum(t, 4)
        k = [0.0003, 0.000001, 0.0004]
        f = basis(t, d, 900, 5) @ k
        self.assertGreater(f[8], f[-1])
        np.testing.assert_allclose(forward(t, f, 900, k, 5), d, atol=3e-5)

    def test_unknown_not_target(self):
        x = torch.zeros((1, 2025))
        y = torch.full_like(x, float("nan"))
        y[0, 0] = 0
        x[0, -1] = 1
        self.assertLess(objective(x, y).item(), 0.001)

    def test_sensor_only_and_causality(self):
        model = Surface(8).eval()
        head = (
            "frame_index,host_received_ns,"
            + ",".join(f"r{r}c{c}_adc12" for r in range(1, 5) for c in range(1, 5))
            + "\n"
        )
        data = head + "".join(
            f"{i},{i * 200000000}" + ",2100" * 16 + "\n" for i in range(19)
        )
        a = infer(model, io.StringIO(data))
        b = infer(model, io.StringIO(data + "19,3800000000" + ",100" * 16 + "\n"))
        self.assertEqual(a["control_mm"].shape, (4, 8, 8))
        self.assertEqual(a["drop_mm"].shape, (4, 45, 45))
        np.testing.assert_allclose(a["drop_mm"], b["drop_mm"][:-1], atol=1e-5)
        with self.assertRaises(ValueError):
            infer(model, io.StringIO(data.replace("2100", "5200")))
