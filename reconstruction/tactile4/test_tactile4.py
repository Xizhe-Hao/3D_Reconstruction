import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from infer import infer
from model import TactileNet
from reconstruct import fuse, prepare, registration
from train import loss, read_clip, split

ANCHORS = {"r1c1": [-32.25, -32.25], "r1c4": [32.25, -32.25], "r4c1": [-32.25, 32.25]}


class Geometry(unittest.TestCase):
    def test_mirror_and_translation(self):
        pts = {k: [10 + y, 7 + x] for k, (x, y) in ANCHORS.items()}
        r, t, e = registration(pts)
        np.testing.assert_allclose([10, 7] @ r + t, 0, atol=1e-6)
        self.assertLess(max(e), 1e-5)
        with self.assertRaises(ValueError):
            registration(dict(pts, r4c4=[0, 0]))

    def test_sources_and_disagreement(self):
        n = np.nan
        z, src = fuse(
            np.array([[3, 1, n, 2], [4, 8, n, n], [20, n, n, n], [3, n, n, n]])
        )
        np.testing.assert_allclose(z, [3, n, n, 2], equal_nan=True)
        np.testing.assert_array_equal(src, [11, 0, 0, 1])

    def test_four_views_with_missing_and_late(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            s = root / "sessions" / "example"
            s.mkdir(parents=True)
            (root / "calibration").mkdir()
            (s / "force_alignment").mkdir()
            (s / "force_alignment" / "force_labels.csv").write_text(
                "frame_index,load_N\n7,9\n2,0\n"
            )
            pads = ",".join(f"r{r}c{c}_adc12" for r in range(1, 5) for c in range(1, 5))
            ids = [2, 3, 5, 7]
            (s / "sensor_raw.csv").write_text(
                "frame_index,host_received_ns,"
                + pads
                + "\n"
                + "".join(
                    f"{i},{i * 1000000000}"
                    + (",2200" if i == 7 else ",2300") * 16
                    + "\n"
                    for i in ids
                )
            )
            for j in range(4):
                cam = s / f"d405_{j}"
                (cam / "depth").mkdir(parents=True)
                k = {
                    "height": 81,
                    "width": 81,
                    "ppx": 40,
                    "ppy": 40,
                    "fx": 200,
                    "fy": 200,
                }
                (cam / "d455.json").write_text(
                    json.dumps(
                        {"serial": j, "depth_scale_m": 0.0001, "depth_intrinsics": k}
                    )
                )
                world = {
                    "serial": j,
                    "R_world_to_depth": np.diag([1, -1, -1]).tolist(),
                    "t_world_to_depth": [0, 0, 140],
                    "depth_correction": {"offset_mm": 1, "scale_error": 0},
                }
                (root / "calibration" / f"d405_world_{j}.json").write_text(
                    json.dumps(world)
                )
                (cam / "frames.csv").write_text(
                    "capture_sequence_index,dt_ms\n2,0\n3,0\n5,0\n7,"
                    + ("41" if j == 1 else "0")
                )
                for i in ids:
                    if i == 7 and j == 2:
                        continue
                    depth = np.full((81, 81), 1060 if i == 7 else 1010, "u2")
                    cv2.imwrite(str(cam / "depth" / f"{i:09d}.png"), depth)
            cfg = {
                "pad_world_xy": ANCHORS,
                "z_bounds": [20, 50],
                "rest_s": 4,
                "xy": [0, 0],
                "indenter": "A1",
                "sponge": "A",
            }
            prepare(root, "example", cfg, root / "out")
            checkpoint = root / "field.pt"
            torch.save(
                {"weights": TactileNet("field").state_dict(), "fixed": True}, checkpoint
            )
            out = infer(s / "sensor_raw.csv", checkpoint, 4)
            self.assertEqual(out["frame"], [7])
            self.assertTrue(np.isnan(out["xy_mm"]).all())
            self.assertEqual(out["drop_mm"][0].shape, (45, 45))
            with np.load(root / "out/example.npz") as d:
                self.assertAlmostEqual(d["rest_mm"][0, 1012], 40, places=4)
                self.assertAlmostEqual(d["drop"][-1, 1012], 5, places=4)
                self.assertEqual(d["source"][-1, 1012], 9)
                self.assertEqual(d["force"][-1], 9)
                self.assertTrue(np.isnan(d["force"][1]))
                self.assertEqual(d["tactile"][-1, 0], 100)


class Learning(unittest.TestCase):
    def test_no_position_overlap_or_history_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for j, x in enumerate([0, 0, 20, 30]):
                np.savez(
                    root / f"{j}.npz",
                    pilot=False,
                    xy=[x, 0],
                    time=[0, 0.2, 1, 1.2],
                    tactile=np.arange(4)[:, None].repeat(16, 1),
                    force=np.ones(4),
                    drop=np.zeros((4, 2025)),
                )
            groups = split(root, "position", ["0,0"], ["20,0"])
            self.assertEqual([p.stem for p in groups["test"]], ["0", "1"])
            x = read_clip(groups["test"][0])[0]
            self.assertTrue((x[2] == 2).all())
            self.assertTrue((x[1, :-1] == 0).all())
            with self.assertRaises(ValueError):
                split(root, "position", ["0,0"], ["0,0"])

    def test_tactile_only_and_missing_labels(self):
        x = torch.randn(3, 24, 16)
        for variant in ("dense", "field", "frame"):
            model = TactileNet(variant)
            f, xy, z = model(x)
            self.assertEqual(z.shape, (3, 2025))
            self.assertTrue((f >= 0).all())
            if variant != "dense":
                self.assertTrue((z >= 0).all())
            missing = torch.full_like(z, torch.nan)
            value = loss(
                (f, xy, z),
                (x, f.detach(), xy.detach(), missing, None, missing),
                False,
                False,
            )
            self.assertEqual(value.item(), 0)
            value.backward()
            if variant == "frame":
                torch.testing.assert_close(z, model(x[:, -1:])[2])


if __name__ == "__main__":
    unittest.main()
