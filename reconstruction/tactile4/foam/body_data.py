"""Multi-view outer heights and signed edge envelope change, in mm."""

import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from mask import footprint
from reconstruct import median

from learn import causal, fields, group, positions, session
from volume import MAP, ROOT, bounds

OUTDIR = Path("obs")
XY = np.arange(-100, 101, 4)
GY, GX = np.meshgrid(XY, XY, indexing="ij")
ALONG = np.arange(-36, 37, 12)


def measurements(p, h, bb):
    # Side silhouette at fixed strips, averaged over a broad depth band to avoid following a single height contour.
    x, y, v = p.T
    keep = (v > h - 32) & (v < h + 5) & (abs(x) < 102) & (abs(y) < 102)
    x, y, v = x[keep], y[keep], v[keep]
    col = np.rint((x + 100) / 4).astype(int)
    row = np.rint((y + 100) / 4).astype(int)
    bins = row * 51 + col
    order = np.lexsort((v, bins))
    idx, start, count = np.unique(bins[order], return_index=True, return_counts=True)
    a = np.full(GX.size, np.nan)
    ok = count >= 5
    a[idx[ok]] = v[order[start[ok] + count[ok] // 2]]
    sides = []
    for b, across, along, sign in zip(bb, [x, x, y, y], [y, y, x, x], [-1, 1, -1, 1]):
        good = (abs(across - b) < 14) & (v < h - 3) & (v > h - 31)
        c = across[good] * sign
        l = along[good]
        for ref in ALONG:
            z = c[abs(l - ref) < 6]
            sides.append(np.percentile(z, 94) if len(z) >= 12 else np.nan)
    return a.reshape(GX.shape), np.array(sides)


def combine(values, minimum, tol):
    mid = median(values)
    agree = abs(values - mid) <= tol
    return np.where(
        agree.sum(0) >= minimum, median(np.where(agree, values, np.nan)), np.nan
    )


def read_session(name):
    out = OUTDIR / (name + ".npz")
    if out.exists():
        return
    xy = positions(ROOT / "README.md")[name]
    ids, t, delta, f, _ = session(name)
    maps = fields(name, xy)
    if not maps:
        return
    sample = ROOT / "samples" / (name + ".zip")
    path = next(
        (
            ROOT / d / sample.name
            for d in ("depth", "sessions")
            if (ROOT / d / sample.name).is_file()
        ),
        sample,
    )
    with (
        np.load(MAP / (name + ".npz")) as m,
        zipfile.ZipFile(sample) as s,
        zipfile.ZipFile(path) as full,
    ):
        h = json.loads(str(m["stats"]))["height"]
        rot, off = m["rotation"], m["offset"]
        cameras = list(m["cameras"])
        refs = list(m["frame"][:3])
        paths = set(full.namelist())
        frames = [
            k
            for k in sorted(maps)
            if k not in refs
            and np.isfinite(f[np.searchsorted(ids, k)])
            and f[np.searchsorted(ids, k)] > 1
            and all(f"{name}/{c}/depth/{k:09d}.png" in paths for c in cameras)
        ]
        if len(frames) < 3:
            return
        if len(frames) > 26:
            frames = sorted(
                set(np.array(frames)[np.linspace(0, len(frames) - 1, 24).astype(int)])
                | {max(frames, key=lambda k: f[np.searchsorted(ids, k)])}
            )

        def project(q, cam, k, stride=3):
            prefix = name + "/" + cam + "/"
            calib = json.loads(
                (ROOT / "calibration" / ("d405_world_" + cam[5:] + ".json")).read_text()
            )
            K = calib["depth_intrinsics"]
            im = cv2.imdecode(
                np.frombuffer(q.read(prefix + f"depth/{k:09d}.png"), np.uint8), -1
            )
            kernel = np.ones((3, 3), np.uint8)
            valid = ((cv2.dilate(im, kernel) - cv2.erode(im, kernel)) < 0.025 * im) & (
                im > 0
            )
            y, x = np.nonzero(valid[::stride, ::stride])
            x *= stride
            y *= stride
            corr = calib["depth_correction"]
            d = (im[y, x] * (1000 * calib["depth_scale_m"]) - corr["offset_mm"]) / (
                1 + corr["scale_error"]
            )
            pts = np.c_[(x - K["ppx"]) * d / K["fx"], (y - K["ppy"]) * d / K["fy"], d]
            pts = (pts - np.asarray(calib["t_world_to_depth"]).reshape(3)) @ np.array(
                calib["R_world_to_depth"]
            )
            pts[:, :2] = pts[:, :2] @ rot + off
            return pts

        geom = bounds(h, [project(s, c, refs[0], 1) for c in cameras])
        bb = geom["bounds"]
        ref = []
        for cam in cameras:
            base = [measurements(project(s, cam, j, 2), h, bb) for j in refs]
            ref.append([median(np.stack(v)) for v in zip(*base)])

        def difference(q, key):
            a = []
            b = []
            for c, (r, e) in zip(cameras, ref):
                z, v = measurements(project(q, c, key, 2), h, bb)
                z = r - z
                z[(z < -4) | (z > 32) | (abs(r - h) > 6)] = np.nan
                a.append(z)
                u = e - v
                u[(abs(u) > 12) | (abs(e - np.repeat(np.abs(bb), len(ALONG))) > 11)] = (
                    np.nan
                )
                b.append(u)
            return combine(np.stack(a), 2, 1.5), combine(np.stack(b), 1, 1.8)

        obs = [difference(full, i) for i in frames]
        still = difference(s, refs[-1])
        outer, edge = map(np.stack, zip(*obs))
        keep = (
            (GX > bb[0] + 7)
            & (GX < bb[1] - 7)
            & (GY > bb[2] + 7)
            & (GY < bb[3] - 7)
            & (np.maximum(abs(GX), abs(GY)) >= 48)
        )
        outer[:, ~keep] = np.nan
        edge[:, abs(still[1]) > 0.9] = np.nan
        z = np.stack([maps[k] for k in frames])
        z[:, footprint("A1", xy)] = np.nan
        ix = np.searchsorted(ids, frames)
        np.savez_compressed(
            out,
            ids=frames,
            xy=xy,
            bb=bb,
            H=geom["height"],
            outer=outer,
            edge=edge,
            patch=z,
            force=f[ix],
            x=causal(delta, t)[ix],
            t=t[ix],
            still=still[1],
        )
        print(
            name,
            group(xy),
            bb,
            len(ix),
            int(np.isfinite(outer).sum()),
            int(np.isfinite(edge).sum()),
            round(float(np.nanmean(edge)), 2),
            flush=True,
        )


if __name__ == "__main__":
    OUTDIR.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    pos = positions(ROOT / "README.md")
    names = [n for n in pos if "_A1_" in n]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(read_session, names))
