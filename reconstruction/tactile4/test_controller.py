import unittest
import zipfile
from io import BytesIO

import numpy as np
import torch

from controller import Controls, valid_reference
from rig_media import frames


class TestController(unittest.TestCase):
    def test_normalized_decoder_and_zero_sink(self):
        net = Controls()
        k = net.kernel()
        self.assertEqual(tuple(k.shape), (2025, 64))
        torch.testing.assert_close(k.sum(1), torch.ones(2025))
        self.assertTrue((k >= 0).all())
        u, field = net(
            torch.ones(2, 6, 16), torch.tensor([0.0, 10.0]), torch.zeros(2, 2)
        )
        self.assertEqual(u.shape, (2, 64))
        self.assertTrue((u[0] == 0).all())
        self.assertTrue((u[1] > 0).all())
        torch.testing.assert_close(u @ k.T, field)
        field[1].mean().backward()
        self.assertTrue(net.field[0].weight.grad.norm() > 0)

    def test_reference_by_frame_index(self):
        keys = np.array([9, 11, 12, 17, 18])
        f = np.array([0, 8, 0, 0, 9])
        s = np.array([0, 0, 0, 0, 10])
        self.assertTrue(valid_reference(keys, f, s, [9, 12, 17, 18]))
        self.assertFalse(valid_reference(keys, f, s, [9, 11, 17]))
        self.assertFalse(valid_reference(keys, f, s, [9, 10, 17]))

    def test_no_alignment_by_ordinal(self):
        with zipfile.ZipFile(BytesIO(), "w") as z:
            z.writestr("c/frames.csv", "capture_sequence_index\n9\n12\n")
            for k in (9, 12):
                z.writestr(f"c/color/{k:09}.jpg", b"x")
            self.assertEqual(frames(z, "c/", "color")[1], [9, 12])
            z.writestr("c/color/000000010.jpg", b"x")
            with self.assertRaises(ValueError):
                frames(z, "c/", "color")
