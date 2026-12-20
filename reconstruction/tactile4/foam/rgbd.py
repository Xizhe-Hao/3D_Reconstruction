"""Fuse the unloaded RGB-D references in millimetres in the film frame."""

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from reconstruct import median
from scipy import ndimage as ndi
from scipy.stats import binned_statistic_2d

from volume import MAP, NAMES, ROOT, rest

R = 128
SIZE = 2 * R + 1
AZ = 720


def radial_contour(mask):
    # Preserve the observed silhouette and round edges without following lead wires.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    seg = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_CLOSE, kernel)
    seg = cv2.morphologyEx(seg, cv2.MORPH_OPEN, kernel)
    _, labels = cv2.connectedComponents(seg)
    centre = labels[R, R]
    if not centre:
        raise ValueError("Unobserved centre")
    a = np.arange(AZ) * 2 * np.pi / AZ
    radii = np.arange(0, R, 0.25)
    coords = R + np.stack([np.sin(a), np.cos(a)])[:, :, None] * radii
    hit = (
        ndi.map_coordinates(
            (labels == centre).astype("f"), coords, order=1, mode="constant"
        )
        > 0.5
    )
    radial = np.max(hit * radii, axis=1)
    rad = ndi.gaussian_filter1d(
        ndi.median_filter(radial, 13, mode="wrap"), 4, mode="wrap"
    )
    if (rad * np.maximum(abs(np.sin(a)), abs(np.cos(a))) < 46).any():
        raise ValueError("Check silhouette")
    return rad


def project_color(xyz, cam, rgb, dep):
    # Round-trip of the color_world registration used for pad positions.
    pc = xyz @ np.asarray(cam["R_world_to_color"]).T + np.asarray(
        cam["t_world_to_color"]
    ).reshape(3)
    k = cam["color_intrinsics"]
    K = np.array([[k["fx"], 0, k["ppx"]], [0, k["fy"], k["ppy"]], [0.0, 0.0, 1.0]])
    uv = (
        cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, np.asarray(k["coeffs"]))[0]
        .reshape(-1, 2)
        .astype("f")
    )
    pd = xyz @ np.asarray(cam["R_world_to_depth"]).T + np.asarray(
        cam["t_world_to_depth"]
    ).reshape(3)
    k = cam["depth_intrinsics"]
    q = (pd[:, :2] / pd[:, 2:] * [k["fx"], k["fy"]] + [k["ppx"], k["ppy"]]).astype("f")

    def sample(img, pts, method):
        return cv2.remap(img, pts.reshape(-1, 1, 2), None, method).reshape(len(pts), -1)

    actual = sample(dep, q, cv2.INTER_NEAREST)[:, 0]
    corr = cam["depth_correction"]
    actual = (actual * cam["depth_scale_m"] * 1000 - corr["offset_mm"]) / (
        1 + corr["scale_error"]
    )
    dz = np.abs(actual - pd[:, 2])
    col = sample(rgb, uv, cv2.INTER_LINEAR)
    ok = (
        (dz < 3.2)
        & (uv[:, 0] > 2)
        & (uv[:, 0] < rgb.shape[1] - 3)
        & (uv[:, 1] > 2)
        & (uv[:, 1] < rgb.shape[0] - 3)
    )
    centre = -np.asarray(cam["t_world_to_color"]).reshape(3) @ np.asarray(
        cam["R_world_to_color"]
    )
    weight = (
        np.maximum(0, (centre[2] - xyz[:, 2]) / np.linalg.norm(centre - xyz, axis=1))
        ** 3
    )
    return col, ok * weight / (1 + 0.4 * dz**2)


def fuse_color(x, y, z, views, rot, off):
    flat = np.c_[x.ravel(), y.ravel()]
    xyz = np.c_[(flat - off) @ rot.T, z.ravel()]
    chunks = []
    for i in range(0, len(xyz), 24000):
        samples = [project_color(xyz[i : i + 24000], *v) for v in views]
        col = np.array([s[0] for s in samples], dtype="f")
        w = np.array([s[1] for s in samples], dtype="f")
        # Downweight isolated dark occluders and specular tape.
        luminance = col.mean(2)
        med = median(np.where(w > 0, luminance, np.nan))
        w /= 1 + ((luminance - np.nan_to_num(med)) / 42) ** 2
        w[luminance > 247] *= 0.2
        color = (col * w[:, :, None]).sum(0) / w.sum(0).clip(min=1e-8)[:, None]
        chunks.append(np.c_[color, (w > 0).sum(0)])
    return np.vstack(chunks).reshape(*x.shape, 4)


def sides(rad, h, pts, views, rot, off, foam):
    # Infer radial side profiles from nearby 3-D returns, regularized where grazing views disappear.
    p = np.vstack(pts)
    a = np.arctan2(p[:, 1], p[:, 0])
    theta = np.arange(AZ) * 2 * np.pi / AZ
    ix = np.rint(a * AZ / (2 * np.pi)).astype(int) % AZ
    drop = h - p[:, 2]
    delta = np.hypot(p[:, 0], p[:, 1]) - rad[ix]
    keep = (abs(delta) < 9) & (drop > 5) & (drop < 53)
    bins = [np.arange(0, 64, 3) - 1.5, np.arange(0, AZ + 1, 6) - 0.5]
    d = binned_statistic_2d(
        drop[keep], ix[keep], delta[keep], statistic="median", bins=bins
    ).statistic
    used = np.isfinite(d)

    def blur(q):
        return ndi.gaussian_filter(q, [1.3, 2], mode=("nearest", "wrap"))

    mid = blur(np.nan_to_num(d)) / (blur(used.astype(float)) + 0.2)
    mid = ndi.zoom(mid, (1, 6), order=1)
    depth = np.arange(21)[:, None] * 3
    radius = (
        rad
        + mid * np.minimum(depth / 12, 1.0)
        - np.maximum((depth - 47) / 13, 0.0) ** 2 * 5
    )
    rgb = fuse_color(
        radius * np.cos(theta),
        radius * np.sin(theta),
        np.broadcast_to(h - depth, radius.shape),
        views,
        rot,
        off,
    )
    col = rgb[:, :, :3]
    ok = (
        (rgb[:, :, 3] > 0)
        & (col[:, :, 2] - col[:, :, 0] > 22)
        & (col[:, :, 2] > 125)
        & (col[:, :, 1] > 80)
    )

    def smooth(q):
        return ndi.gaussian_filter(q, [1.2, 6], mode=("nearest", "wrap"))

    solid = np.stack(
        [
            (smooth(q * ok) + 0.16 * color) / (smooth(ok.astype(float)) + 0.16)
            for q, color in zip(col.transpose(2, 0, 1), foam)
        ],
        -1,
    )
    return np.dstack((radius, solid[:, :, ::-1])), float(ok.mean())


def scan(name, root, peer=None):
    h, pts = rest(name)
    bins = np.arange(-R - 0.5, R + 1)
    level = []
    counts = []
    for p in pts:
        a = p[(p[:, 2] > h - 10) & (p[:, 2] < h + 4)]
        level.append(
            binned_statistic_2d(
                a[:, 1], a[:, 0], a[:, 2] - h, statistic="median", bins=[bins, bins]
            ).statistic
        )
        counts.append(np.histogram2d(a[:, 1], a[:, 0], bins=[bins, bins])[0])
    values = median(np.stack(level))
    ok = (np.sum(counts, 0) >= 6) & np.isfinite(values)
    rad = radial_contour(ok)
    if name == NAMES[1]:
        # Camera FOV truncates the far edge in this capture of B.
        missing = peer["rad"] - rad > 8
        rad = ndi.gaussian_filter1d(np.where(missing, peer["rad"], rad), 5, mode="wrap")
    rad = ndi.gaussian_filter1d(rad, 5, mode="wrap")
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    inside = (
        np.hypot(xx, yy)
        < rad[np.rint(np.arctan2(yy, xx) * AZ / (2 * np.pi)).astype(int) % AZ]
    )
    support = ok & inside
    nearest = ndi.distance_transform_edt(
        ~support, return_distances=False, return_indices=True
    )
    topo = ndi.gaussian_filter(ndi.median_filter(values[tuple(nearest)], 3), 1.1)
    views = []
    with (
        np.load(MAP / (name + ".npz")) as m,
        zipfile.ZipFile(ROOT / "samples" / (name + ".zip")) as arc,
    ):
        idx = int(m["frame"][0])
        rot = m["rotation"]
        off = m["offset"]
        for serial in m["cameras"]:
            cam = json.loads(
                (
                    ROOT / "calibration" / ("d405_world_" + serial[5:] + ".json")
                ).read_text()
            )

            def pixel(path, s=serial):
                return cv2.imdecode(
                    np.frombuffer(arc.read(name + "/" + s + "/" + path), np.uint8), -1
                )

            views.append(
                (cam, pixel(f"color/{idx:09d}.jpg"), pixel(f"depth/{idx:09d}.png"))
            )
    # 0.33 mm orthophoto; unobserved texels are filled independently of supervision.
    v, u = np.mgrid[0 : 3 * (SIZE - 1) + 1, 0 : 3 * (SIZE - 1) + 1].astype("f") / 3
    height = cv2.remap(topo.astype("f"), u, v, cv2.INTER_LINEAR)
    front = cv2.remap(inside.astype("uint8"), u, v, cv2.INTER_NEAREST) > 0
    fused = fuse_color(u - R, v - R, height + h, views, rot, off)
    img = np.clip(fused[:, :, :3], 0, 255).astype("uint8")
    visible = (fused[:, :, 3] > 0) & front
    dist = ndi.distance_transform_edt(front)
    rim = (dist < 26) & (
        (img[:, :, 2].astype(float) - img[:, :, 0] < 10) | (img[:, :, 2] < 114)
    )
    visible &= ~rim
    # Do not bake the rigid punch into the film texture.
    if name == NAMES[0]:
        visible &= ~((abs(u - R - 21.5) < 19.0) & (abs(v - R + 10.75) < 6.3))
    nearest = ndi.distance_transform_edt(
        ~visible, return_distances=False, return_indices=True
    )
    img = img[tuple(nearest)]
    fraction = float(visible.sum() / front.sum())
    # Preserve a neutral sample of the real peripheral foam to extend hidden sidewalls.
    edge = (np.maximum(abs(u - R), abs(v - R)) > 53) & visible
    colors = img[edge].astype(float)
    foam = np.median(
        colors[(colors[:, 2] > colors[:, 0] + 35) & (colors[:, 1] > 96)], axis=0
    )
    if not np.isfinite(foam).all():
        raise ValueError("no foam color")
    img[~front] = foam
    if name == NAMES[1]:
        seed = cv2.imread(str(root / (NAMES[0] + "-albedo.png")))
        mask = cv2.imread(str(root / (NAMES[0] + "-coverage.png")), 0)
        patch = (abs(u - R - 21.5) < 19.2) & (abs(v - R + 10.75) < 6.5) & (mask == 0)
        seed[patch] = img[patch]
        cv2.imwrite(str(root / (NAMES[0] + "-albedo.png")), seed)
        absent = (~visible) & front & (v < R - 56) & (mask > 0)
        img[absent] = seed[absent]
    walls, wall_fraction = sides(rad, h, pts, views, rot, off, foam)
    walls.astype("<f4").tofile(root / (name + "-wall.f32"))
    cv2.imwrite(str(root / (name + "-albedo.png")), img)
    texmask = visible.astype("u1") * 255
    cv2.imwrite(str(root / (name + "-coverage.png")), texmask)
    topo.astype("<f4").tofile(root / (name + "-height.f32"))
    print(
        name,
        "top depth",
        round(support.sum() / inside.sum(), 3),
        "color",
        round(fraction, 3),
        "range",
        np.round(rad[::90], 1),
        foam,
        flush=True,
    )
    return {
        "wall_fraction": wall_fraction,
        "rad": np.round(rad, 3).tolist(),
        "size": SIZE,
        "foam": foam[::-1].tolist(),
        "color_fraction": fraction,
        "depth_fraction": float(support.sum() / inside.sum()),
        "ref": idx,
    }


if __name__ == "__main__":
    cv2.setNumThreads(1)
    root = Path("site")
    report = {}
    for s in NAMES:
        report[s] = scan(s, root, report.get(NAMES[0]))
    (root / "scans.json").write_text(json.dumps(report, allow_nan=False))
