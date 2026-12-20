"""Fit oriented sponge bounds in the sensor frame from four unloaded D405 views."""

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from prepare import MAP, ROOT

NAMES = ["B_A1_r2-right", "B_A1_r4c3-single", "A_A1_gap-center"]


def cloud(name, serial, source, i):
    with np.load(MAP / (name + ".npz")) as m:
        rot, off = m["rotation"], m["offset"]
    with zipfile.ZipFile(ROOT / "samples" / (name + ".zip")) as z:
        prefix = name + "/" + serial + "/"
        k = json.loads(z.read(prefix + "d455.json"))
    w = json.loads(
        (ROOT / "calibration" / ("d405_world_" + serial[5:] + ".json")).read_text()
    )
    image = cv2.imdecode(
        np.frombuffer(source.read(prefix + f"depth/{i:09d}.png"), np.uint8), -1
    )
    d = image.astype("f") * k["depth_scale_m"] * 1000
    el = np.ones((3, 3), np.uint8)
    v, u = np.nonzero((cv2.dilate(d, el) - cv2.erode(d, el) < 0.025 * d) & (d > 0))
    corr = w["depth_correction"]
    dist = (d[v, u] - corr["offset_mm"]) / (1 + corr["scale_error"])
    K = k["depth_intrinsics"]
    cam = np.stack(
        [(u - K["ppx"]) * dist / K["fx"], (v - K["ppy"]) * dist / K["fy"], dist], 1
    )
    xyz = (cam - np.array(w["t_world_to_depth"]).reshape(3)) @ np.array(
        w["R_world_to_depth"]
    )
    xyz[:, :2] = xyz[:, :2] @ rot + off
    return xyz[(np.abs(xyz[:, :2]) < 210).all(1)]


def rest(name):
    with (
        np.load(MAP / (name + ".npz")) as m,
        zipfile.ZipFile(ROOT / "samples" / (name + ".zip")) as z,
    ):
        return json.loads(str(m["stats"]))["height"], [
            cloud(name, s, z, m["frame"][0]) for s in m["cameras"]
        ]


def bounds(h, points):
    p = np.vstack(points)
    a = p[abs(p[:, 2] - h) < 4]
    b = np.histogram2d(a[:, 1], a[:, 0], bins=300, range=((-150, 150), (-150, 150)))[0]
    mask = cv2.morphologyEx(
        (b > 5).astype("uint8"), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    _, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    i = lab[150, 150]
    if not i or stats[i, 4] < 14000:
        raise ValueError("check block")
    ys, xs = np.where(lab == i)

    # Reject isolated leads and disregard corner rounding using central spans.
    def edges(x, y):
        r = [x[y == k] for k in range(100, 201) if np.any(y == k)]
        return [round(float(np.median([f[j] for f in r])) - 149.5) for j in [0, -1]]

    bounds = edges(xs, ys) + edges(ys, xs)
    if not all(49 < abs(k) < 140 for k in bounds):
        raise ValueError("check edges")
    bg = p[(abs(p[:, 0]) > 90) | (abs(p[:, 1]) > 112), 2]
    hist = np.histogram(bg, bins=np.arange(-30, 12))[0]
    base = float(np.argmax(hist) - 29.5)
    return {"bounds": bounds, "height": round(h - base, 1), "base": base}


if __name__ == "__main__":
    result = {n: bounds(*rest(n)) for n in NAMES}
    print(result)
    Path("run/bounds.json").write_text(json.dumps(result))
