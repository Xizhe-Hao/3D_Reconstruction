"""Create position-disjoint learning records and multi-view full-body targets."""

import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from body_data import ALONG, GX, GY, combine, measurements
from campaign import causal, group, signals
from rebuild import DEST, MAP, ROOT, positions
from reconstruct import median
from volume import bounds

LEARN = Path("learning")
OBS = Path("obs")


def qualified(st):
    return (
        st["count"] >= 2
        and st["median_error"] <= 2
        and st["rest"] is not None
        and st["rest"] <= 0.75
        and st["coverage"] >= 0.28
    )


def per_session(name):
    if (OBS / (name + ".npz")).exists():
        return
    xy = positions()[name]
    path = DEST / (name + ".npz")
    with np.load(path) as f:
        stats = json.loads(str(f["stats"]))
        a = f["drop"]
        ids = f["ids"]
        dt = f["dt"]
    full_ids, t, d, load, sink = signals(ROOT / "signals" / (name + ".zip"))
    assert np.array_equal(ids, full_ids)
    ok = (np.isfinite(a).mean(1) > 0.25) & (t >= 3)
    features = causal(d, t)
    tmp = LEARN / (name + ".part")
    with tmp.open("wb") as f:
        np.savez(f, x=features[ok], load=load[ok], ids=ids[ok], sink=sink[ok], y=a[ok])
    tmp.replace(LEARN / (name + ".npz"))
    if not qualified(stats):
        return
    eligible = np.where(ok & (load > 1) & (np.sum(np.abs(dt) <= 40, axis=0) == 4))[0]
    if len(eligible) < 8:
        raise ValueError("few load frames " + name)
    ix = np.unique(
        np.r_[
            eligible[np.linspace(0, len(eligible) - 1, 23).astype(int)],
            eligible[load[eligible].argmax()],
        ]
    )
    src = next(
        ROOT / d / (name + ".zip")
        for d in ("depth", "sessions")
        if (ROOT / d / (name + ".zip")).is_file()
    )
    with np.load(MAP / (name + ".npz")) as meta, zipfile.ZipFile(src) as z:
        cams = meta["cameras"]
        rot = meta["rotation"]
        off = meta["offset"]
        h = stats["height"]

        def project(vi, k, stride=2):
            cam = cams[vi]
            calib = json.loads(
                (ROOT / "calibration" / ("d405_world_" + cam[5:] + ".json")).read_text()
            )
            K = calib["depth_intrinsics"]
            image = cv2.imdecode(
                np.frombuffer(z.read(f"{name}/{cam}/depth/{k:09d}.png"), np.uint8), -1
            )
            kernel = np.ones((3, 3), np.uint8)
            valid = (
                cv2.dilate(image, kernel) - cv2.erode(image, kernel) < 0.025 * image
            ) & (image > 0)
            y, x = np.nonzero(valid[::stride, ::stride])
            x *= stride
            y *= stride
            corr = calib["depth_correction"]
            d = (image[y, x] * (1000 * calib["depth_scale_m"]) - corr["offset_mm"]) / (
                1 + corr["scale_error"]
            )
            pts = np.c_[(x - K["ppx"]) * d / K["fx"], (y - K["ppy"]) * d / K["fy"], d]
            pts = (pts - np.asarray(calib["t_world_to_depth"]).reshape(3)) @ np.array(
                calib["R_world_to_depth"]
            )
            pts[:, :2] = pts[:, :2] @ rot + off
            return pts

        refs = stats["refs"]
        geom = bounds(h, [project(i, refs[i][0], 1) for i in range(4)])
        bb = geom["bounds"]
        ref = []
        for i in range(4):
            base = [measurements(project(i, j), h, bb) for j in refs[i][:3]]
            ref.append([median(np.stack(v)) for v in zip(*base)])

        def diff(k):
            outer = []
            edges = []
            for i, (r, e) in enumerate(ref):
                p = project(i, k if k is not None else refs[i][-1])
                height, edge = measurements(p, h, bb)
                v = r - height
                v[(v < -4) | (v > 32) | (abs(r - h) > 6)] = np.nan
                u = e - edge
                u[(abs(u) > 12) | (abs(e - np.repeat(np.abs(bb), len(ALONG))) > 11)] = (
                    np.nan
                )
                outer.append(v)
                edges.append(u)
            return combine(np.stack(outer), 2, 1.5), combine(np.stack(edges), 1, 1.8)

        outer, edge = map(np.stack, zip(*(diff(k) for k in ids[ix])))
        still = diff(None)[1]
        keep = (
            (GX > bb[0] + 7)
            & (GX < bb[1] - 7)
            & (GY > bb[2] + 7)
            & (GY < bb[3] - 7)
            & (np.maximum(abs(GX), abs(GY)) >= 48)
        )
        outer[:, ~keep] = np.nan
        edge[:, (abs(still) > 0.9) | ~np.isfinite(still)] = np.nan
    out = OBS / (name + ".npz")
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez(
            f,
            ids=ids[ix],
            xy=xy,
            bb=bb,
            H=geom["height"],
            outer=outer,
            edge=edge,
            patch=a[ix].astype("f"),
            force=load[ix],
            x=features[ix],
            t=t[ix],
            still=still,
        )
    tmp.replace(out)
    return name, len(ix), int(np.isfinite(outer).sum()), int(np.isfinite(edge).sum())


def records():
    meta = {}
    for p in sorted(DEST.glob("*.npz")):
        with np.load(p) as f:
            st = json.loads(str(f["stats"]))
        xy = positions().get(p.stem)
        st["part"] = group(xy) if xy and qualified(st) else "excluded"
        st["xy"] = xy
        meta[p.stem] = st
    return meta


if __name__ == "__main__":
    cv2.setNumThreads(1)
    LEARN.mkdir(exist_ok=True)
    OBS.mkdir(exist_ok=True)
    pending = set(positions())
    jobs = {}
    with ProcessPoolExecutor(10) as pool:
        while pending or jobs:
            for n in list(pending):
                if (DEST / (n + ".npz")).exists():
                    jobs[pool.submit(per_session, n)] = n
                    pending.remove(n)
            for j, n in list(jobs.items()):
                if not j.done():
                    continue
                print(
                    n,
                    j.result() if not j.exception() else str(j.exception()),
                    flush=True,
                )
                del jobs[j]
            if pending and Path("done.rebuild").exists():
                raise RuntimeError(str(pending))
            time.sleep(2)
    Path("quality.json").write_text(json.dumps(records(), allow_nan=False, indent=2))
