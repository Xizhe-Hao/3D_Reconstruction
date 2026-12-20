"""Estimate the 4x4 film pose from unloaded colour regions and calibrated depth."""

import cv2
import numpy as np
from scipy.spatial import cKDTree

PITCH = 21.5
INDEX = np.stack(np.meshgrid(np.arange(4), np.arange(4)), -1).reshape(-1, 2)
GRID = (INDEX - 1.5) * PITCH


def centres(im):
    # The conducting tracks divide black pads into two connected dark halves.
    binary = (im.max(2) < 65).astype("u1")
    cnt, _, stats, xy = cv2.connectedComponentsWithStats(binary)
    ok = [
        i
        for i, (l, t, w, h, n) in enumerate(stats)
        if 85 < n < 2800 and 7 < w < 80 and 7 < h < 80 and 0.28 < n / (w * h)
    ]
    if not ok:
        return np.empty((0, 2))
    xy = xy[ok]
    dist, near = cKDTree(xy).query(xy, k=2)
    points = []
    for i, (idx, x) in enumerate(zip(ok, xy)):
        j = near[i, 1]
        if 7 < dist[i, 1] < 42 and near[j, 1] == i:
            if i < j:
                points.append((x + xy[j]) / 2)
        elif stats[idx, 4] >= 430:
            points.append(x)
    return np.array(points).reshape(-1, 2)


def color_world(uv, z, c):
    k = c["color_intrinsics"]
    K = np.array([[k["fx"], 0, k["ppx"]], [0, k["fy"], k["ppy"]], [0, 0, 1.0]])
    R = np.asarray(c["R_world_to_color"])
    centre = -np.asarray(c["t_world_to_color"]).reshape(3) @ R
    d = cv2.undistortPoints(
        np.asarray(uv, float).reshape(-1, 1, 2), K, np.array(k["coeffs"])
    ).reshape(-1, 2)
    rays = np.c_[d, np.ones(len(d))] @ R
    return (centre + (z - centre[2]) * rays / rays[:, 2:])[:, :2]


def plane(raw, c):
    k = c["depth_intrinsics"]
    v, u = np.indices(raw.shape)[:, ::6, ::6].reshape(2, -1)
    corr = c["depth_correction"]
    d = (raw[v, u] * (1000 * c["depth_scale_m"]) - corr["offset_mm"]) / (
        1 + corr["scale_error"]
    )
    cam = np.column_stack(
        [(u - k["ppx"]) * d / k["fx"], (v - k["ppy"]) * d / k["fy"], d]
    )
    pts = (cam - np.asarray(c["t_world_to_depth"]).reshape(3)) @ np.array(
        c["R_world_to_depth"]
    )
    z = pts[(d > 40) & (d < 400) & (pts[:, 2] > 8) & (pts[:, 2] < 85), 2]
    if len(z) < 200:
        raise ValueError("Cannot identify top")
    hist, bins = np.histogram(z, bins=np.arange(8, 86, 1))
    mode = bins[np.argmax(np.convolve(hist, np.ones(3), "same"))] + 0.5
    return float(np.median(z[abs(z - mode) < 3]))


def rotation(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s], [-s, c]])


def fit(points):
    """Vote on a square lattice modulo a right angle. Resolve row orientation separately."""
    tree = cKDTree(points)
    pairs = np.array(list(tree.query_pairs(PITCH + 3)))
    if len(pairs) < 4:
        raise ValueError("Not enough pairs")
    vec = points[pairs[:, 1]] - points[pairs[:, 0]]
    vec = vec[np.linalg.norm(vec, axis=1) > PITCH - 3]
    if len(vec) < 4:
        raise ValueError("No repeated pitch")
    angle = np.angle(np.mean(np.exp(4j * np.arctan2(vec[:, 1], vec[:, 0])))) / 4
    rot = rotation(angle)
    origins = (points[:, None] - GRID @ rot).reshape(-1, 2)
    cand = origins[:, None] + GRID @ rot
    dist, ids = tree.query(cand)
    best = np.minimum(dist, 4).sum(1).argmin()
    origin = origins[best]
    for gate in [4, 3, 2.5]:
        d, ids = tree.query(GRID @ rot + origin)
        ok = d < gate
        if ok.sum() < 7:
            raise ValueError("Not enough inliers")
        expected = GRID[ok]
        actual = points[ids[ok]]
        u, s, v = np.linalg.svd(
            (expected - expected.mean(0)).T @ (actual - actual.mean(0))
        )
        rot = u @ v
        origin = actual.mean(0) - expected.mean(0) @ rot
    d, ids = tree.query(GRID @ rot + origin)
    ok = d < 2.5
    return origin, rot, int(ok.sum()), float(np.median(d[ok]))


def pose(frames):
    """Fit each view separately, pool agreeing centre estimates and reject lattice slips."""
    height = np.median([plane(dep, c) for _, dep, c in frames])
    estimates = []
    for color, depth, c in frames:
        uv = centres(color)
        if len(uv) < 7:
            continue
        try:
            estimates.append(fit(color_world(uv, height, c)))
        except ValueError:
            continue
    if not estimates:
        raise ValueError("No film fit")
    origins = np.array([a[0] for a in estimates])
    n = np.array([a[2] for a in estimates])
    consensus = np.linalg.norm(origins[:, None] - origins[None, :], axis=-1) < 6.0
    best = np.argmax(consensus @ n + n * 0.01)
    ok = consensus[best]
    weights = n[ok] ** 2
    origin = np.average(origins[ok], axis=0, weights=weights)
    rotations = np.array([a[1] for a in estimates])
    angles = np.arctan2(rotations[:, 0, 1], rotations[:, 0, 0])
    rot = rotation(np.average(angles[ok], weights=weights))
    # Board +x tracks film columns; film rows run toward board -y.
    world_to_local = rot.T @ np.diag([1.0, -1.0])
    return (world_to_local, -origin @ world_to_local, None), dict(
        height=float(height),
        count=int(ok.sum()),
        inliers=int(n[best]),
        origin=origin.tolist(),
        median_error=float(estimates[best][3]),
        angle=float(np.rad2deg(np.arctan2(rot[0, 1], rot[0, 0]))),
    )
