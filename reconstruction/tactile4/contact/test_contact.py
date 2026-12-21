import unittest
from pathlib import Path

import numpy as np
import torch

from contact_field import X, Y, complete, geometry, meta, temporal
from motion import build, describe
from predict_contact import predict_adc
from score import grouped


class Contact(unittest.TestCase):
    def test_rectangle_and_double(self):
        i = np.array([0.0, 10.75, 17.5, 18, 20.5])
        d = geometry("A1", i, np.array([0, 5, 5, 5, 9]))[0]
        np.testing.assert_allclose(d, [-5, 0, 0, 0.5, 5])
        d = geometry("D1", np.r_[-10.75, 0, 10.75], np.zeros(3))[0]
        np.testing.assert_allclose(d, [-7.5, 3.25, -7.5])

    def test_screen(self):
        d = geometry("D1", X, Y)[0]
        a = np.full((1, 2025), 6.0, "f")
        a[:, d <= 5] = 50
        z = complete(a, d, temporal(np.array([25.0])), "A")
        np.testing.assert_allclose(z[:, d <= 0], 19)
        np.testing.assert_array_equal(z[:, d > 5], a[:, d > 5])
        self.assertLess(z[0, 1012], 19)
        self.assertGreater(z[0, 1012], 6)
        np.testing.assert_allclose(
            z.reshape(45, 45), z.reshape(45, 45)[:, ::-1], atol=1e-5
        )

    def test_no_future(self):
        x = np.random.default_rng(6).normal(size=(250, 1, 16)).astype("f")
        y = x.copy()
        y[180:] *= -7
        t = temporal(x[:, 0, 0] * 5 + 10)
        np.testing.assert_array_equal(t[:180], temporal(y[:, 0, 0] * 5 + 10)[:180])
        m = build().eval()

        def run(x):
            return m(torch.tensor(describe(x))[None])[0, 0, :180].detach()

        torch.testing.assert_close(run(x), run(y))

    def test_weighting(self):
        info = {"x": {"xy": [0, 0]}, "y": {"xy": [0, 0]}, "z": {"xy": [1, 1]}}
        data = {k: {"m": {"visible": v}} for k, v in zip(info, [1, 3, 6])}
        self.assertEqual(grouped(data, info)["m"]["visible"], 4.0)

    def test_reject_bad_adc(self):
        with self.assertRaises(ValueError):
            predict_adc(np.zeros((1, 17)), "A", "A1", [0, 0], [-60, 60, -90, 90])

    @unittest.skipUnless(
        Path("run/tcn-6100-31.pt").exists(), "requires trained artifacts"
    )
    def test_standalone(self):
        torch.set_num_threads(1)
        names = [n for n, m in meta().items() if m["part"] == "val"]
        for n in names:
            with (
                np.load("learning/" + n + ".npz") as data,
                np.load("obs/" + n + ".npz") as o,
                np.load("run/" + n + ".pred.npz") as ref,
            ):
                a = predict_adc(
                    500 * np.sinh(data["x"][:, 0]),
                    n[0],
                    n.split("_")[1],
                    o["xy"],
                    o["bb"],
                )
                ix = np.searchsorted(data["ids"], o["ids"])
                for key, suffix in [
                    ("top", ""),
                    ("edge", "_edge"),
                    ("outer", "_outer"),
                ]:
                    np.testing.assert_allclose(
                        a[key][ix], ref["long" + suffix], atol=0.002
                    )
