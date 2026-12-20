import json
import unittest
from pathlib import Path

import numpy as np

from rgbd import R, project_color, radial_contour


class Registration(unittest.TestCase):
    def test_contour_does_not_follow_wire_or_island(self):
        y, x = np.mgrid[-R : R + 1, -R : R + 1]
        mask = (x / 70) ** 2 + (y / 90) ** 2 < 1
        mask[R, R + 65 :] = True
        mask[2:20, 3:30] = True
        r = radial_contour(mask)
        self.assertAlmostEqual(r[0], 70, delta=2)
        self.assertAlmostEqual(r[len(r) // 4], 90, delta=2)
        with self.assertRaises(ValueError):
            radial_contour(np.zeros_like(mask))

    def test_color_respects_geometry_and_occlusion(self):
        k = {"fx": 50.0, "fy": 50.0, "ppx": 8.0, "ppy": 8.0, "coeffs": [0.0] * 5}
        Rw = np.diag([1.0, -1.0, -1.0])
        cam = {
            "color_intrinsics": k,
            "depth_intrinsics": k,
            "depth_scale_m": 0.001,
            "depth_correction": {"offset_mm": 0, "scale_error": 0},
        }
        for which in ("depth", "color"):
            cam["R_world_to_" + which] = Rw
            cam["t_world_to_" + which] = [0.0, 0.0, 100.0]
        pix = np.zeros((16, 16, 3), np.uint8)
        pix[8, 9] = [10, 20, 30]
        d = np.full((16, 16), 100, np.uint16)
        d[8, 8] = 70
        c, w = project_color(np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), cam, pix, d)
        self.assertEqual(c[0].tolist(), [10, 20, 30])
        self.assertGreater(w[0], 0.8)
        self.assertEqual(w[1], 0)

    @unittest.skipUnless(
        Path("site/scans.json").exists(), "requires populated private export"
    )
    def test_whole_grid_matches_original_shell(self):
        p = Path("site")
        data = json.loads((p / "data.json").read_text())
        m = json.loads((p / "volume.json").read_text())
        for row in data["clips"]:
            vol = m[row["name"]]
            shape = tuple(len(vol[a]) for a in "zyx")
            mask = np.ones(shape, bool)
            mask[1:-1, 1:-1, 1:-1] = False
            self.assertEqual(vol["particles"], 8 * int(np.prod(np.array(shape) - 1)))
            for kind in ["net", "phys"]:
                u = np.fromfile(p / vol[kind]["grid"], "<i2").reshape(
                    len(row["ids"]), *shape, 3
                )
                shell = np.fromfile(p / vol[kind]["file"], "<i2")
                np.testing.assert_array_equal(u[:, mask, :].ravel(), shell)
                self.assertEqual(abs(u[:, 0]).max(), 0)
