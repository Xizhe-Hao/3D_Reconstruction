"""Fused height maps of one session from the D405s that were downloaded (depth -> world -> 2 mm grid)."""
import sys, json, glob, os, cv2, numpy as np, lib44 as L
from concurrent.futures import ThreadPoolExecutor
ses, cams = sys.argv[1], sys.argv[2].split(",")
X0, X1, Y0, Y1, CELL = -100.0, 200.0, -235.0, 100.0, 2.0
NX, NY = int((X1 - X0) / CELL), int((Y1 - Y0) / CELL)
cal = {c: json.load(open(L.find(f"calibration/d405_world_{c}.json"))) for c in cams}
idx = {c: {} for c in cams}
for c in cams:
    for p in L.PARTS:
        for f in glob.glob(os.path.join(p, "sessions", ses, f"d405_{c}", "depth", "*.png")):
            if os.path.getsize(f) > 0: idx[c][int(os.path.basename(f)[:-4])] = f
frames = sorted(set.intersection(*[set(idx[c]) for c in cams])); print(ses, cams, "frames", len(frames), frames[0], frames[-1])
grid = {}
for c in cams:
    K = cal[c]["depth_intrinsics"]; u, v = np.meshgrid(np.arange(K["width"], dtype=np.float32), np.arange(K["height"], dtype=np.float32))
    grid[c] = ((u - K["ppx"]) / K["fx"], (v - K["ppy"]) / K["fy"], np.array(cal[c]["R_world_to_depth"]), np.array(cal[c]["t_world_to_depth"]), cal[c]["depth_correction"])
def hmap(P):
    m = (P[:, 2] > 5) & (P[:, 2] < 70) & (P[:, 0] >= X0) & (P[:, 0] < X1) & (P[:, 1] >= Y0) & (P[:, 1] < Y1); P = P[m]
    H = np.full(NX * NY, np.nan, np.float32)
    if len(P) == 0: return H
    i = ((P[:, 1] - Y0) / CELL).astype(np.int64) * NX + ((P[:, 0] - X0) / CELL).astype(np.int64)
    o = np.lexsort((P[:, 2], i)); i = i[o]; z = P[o, 2]; b = np.flatnonzero(np.r_[True, i[1:] != i[:-1], True]); n = np.diff(b); ok = n >= 4
    H[i[b[:-1]][ok]] = z[(b[:-1] + n // 2)[ok]]; return H
def one(k):
    out = []
    for c in cams:
        z = cv2.imread(idx[c][k], cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.1; a, b, R, t, cor = grid[c]
        z = (z - cor["offset_mm"]) / (1 + cor["scale_error"]); m = (z > 60) & (z < 400); d = z[m]
        P = (np.stack([a[m] * d, b[m] * d, d], 1) - t) @ R; out.append(hmap(P))
    return np.stack(out)
with ThreadPoolExecutor(8) as ex: H = np.stack(list(ex.map(one, frames)))
H = H.reshape(len(frames), len(cams), NY, NX)
np.savez_compressed(f"maps_{ses}.npz", H=H.astype(np.float16), frames=np.array(frames), cams=np.array(cams), grid=np.array([X0, X1, Y0, Y1, CELL]))
r = np.nanmedian(H[:60].astype(np.float32), 0); print("rest map valid cells per cam", np.isfinite(r).sum((1, 2)))
if len(cams) > 1:
    dd = r[0] - r[1]; print("cam0-cam1 at rest: median %.2f, MAD %.2f, p90|.| %.2f mm, overlap cells %d" % (np.nanmedian(dd), np.nanmedian(np.abs(dd - np.nanmedian(dd))), np.nanpercentile(np.abs(dd), 90), np.isfinite(dd).sum()))
