"""Shared helpers for the press_20261214 campaign: session access (loose folder or store-only zip) and D405 fusion."""
import os, io, json, glob, zipfile, numpy as np, cv2

SERIALS = ["261922272616", "262122272754", "427622272845", "427622273990"]
PADS = [f"r{r}c{c}" for r in range(1, 5) for c in range(1, 5)]

class Source:
    """Depth images of one session, from <src>/press_20261214_four_d405_zips/sessions/<s>.zip or the loose folder."""
    def __init__(self, src, s, folder=None):
        """folder: an unpacked session folder to read instead (e.g. on a local disk)."""
        self.s = s; z = os.path.join(src, "press_20261214_four_d405_zips", "sessions", s + ".zip")
        self.zip = zipfile.ZipFile(z) if folder is None and os.path.isfile(z) else None
        self.dir = folder or os.path.join(src, "share_press_20261215", "sessions", s)
        if self.zip is None and not os.path.isdir(self.dir): raise FileNotFoundError(s)
        self.names = set(self.zip.namelist()) if self.zip else None
    def depth(self, serial, frame):
        rel = f"d405_{serial}/depth/{frame:09d}.png"
        if self.zip:
            n = f"{self.s}/{rel}"
            if n not in self.names: return None
            buf = self.zip.read(n)
        else:
            p = os.path.join(self.dir, rel)
            if not os.path.isfile(p): return None
            buf = open(p, "rb").read()
        return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)
    def color(self, serial, frame):
        rel = f"d405_{serial}/color/{frame:09d}.jpg"
        try: buf = self.zip.read(f"{self.s}/{rel}") if self.zip else open(os.path.join(self.dir, rel), "rb").read()
        except (KeyError, FileNotFoundError): return None
        return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)

def load_worlds(folder):
    return {str(w["serial"]): w for w in (json.load(open(p)) for p in sorted(glob.glob(os.path.join(folder, "d405_world_*.json"))))}

class Camera:
    """Precomputed rays of one D405: world point = origin + z * ray, after the depth correction."""
    def __init__(self, w, stride=2):
        i = w["depth_intrinsics"]; self.stride = stride
        v, u = np.mgrid[0:i["height"]:stride, 0:i["width"]:stride]
        rays = np.stack([(u - i["ppx"]) / i["fx"], (v - i["ppy"]) / i["fy"], np.ones_like(u, float)], -1)
        R, t = np.asarray(w["R_world_to_depth"], float), np.asarray(w["t_world_to_depth"], float)
        self.rays = (rays @ R).astype(np.float32); self.origin = (-t @ R).astype(np.float32)
        c = w.get("depth_correction") or {"offset_mm": 0.0, "scale_error": 0.0}
        self.off, self.gain = c["offset_mm"], 1.0 / (1.0 + c["scale_error"]); self.scale = float(w["depth_scale_m"]) * 1000.0
    def points(self, raw, edge_mm=2.0):
        z = raw.astype(np.float32) * self.scale; ok = z > 0
        g = np.where(ok, z, np.nan)
        step = np.max([np.abs(g - np.roll(g, s, a)) for a in (0, 1) for s in (1, -1)], 0)
        ok &= np.nan_to_num(step, nan=np.inf) < edge_mm * np.maximum(z, 1.0) / 200.0
        s = self.stride; z = (z[::s, ::s] - self.off) * self.gain; ok = ok[::s, ::s]
        return self.origin + z[ok][:, None] * self.rays[ok]

def cell_median(P, roi, cell, min_points=2):
    x0, x1, y0, y1 = roi; nx, ny = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    ix = np.floor((P[:, 0] - x0) / cell).astype(np.int32); iy = np.floor((P[:, 1] - y0) / cell).astype(np.int32)
    m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat, z = iy[m] * nx + ix[m], P[m, 2]; H = np.full(nx * ny, np.nan, np.float32)
    if len(flat):
        o = np.lexsort((z, flat)); ids, st, cnt = np.unique(flat[o], return_index=True, return_counts=True)
        e = cnt >= min_points; H[ids[e]] = z[o][st[e] + cnt[e] // 2]
    return H.reshape(ny, nx)

def fuse(src, cams, frame, roi, cell, zrange=(-30.0, 150.0), per_camera=False):
    hs = {}
    for serial, cam in cams.items():
        d = src.depth(serial, frame)
        if d is None: continue
        P = cam.points(d); P = P[(P[:, 2] > zrange[0]) & (P[:, 2] < zrange[1])]
        hs[serial] = cell_median(P, roi, cell)
    if not hs: return (None, hs) if per_camera else None
    st = np.stack(list(hs.values())); n = np.isfinite(st).sum(0)
    with np.errstate(invalid="ignore"): H = np.where(n > 0, np.nansum(st, 0) / np.maximum(n, 1), np.nan).astype(np.float32)
    return (H, hs) if per_camera else H
