"""Step 2a: register each RGB camera's DA3 surface to the D405 ...845 surface.
One fixed correction per camera (rotation, translation, depth scale about the camera centre), fitted on
presses 1,3,5,7,9,11 and tested on presses 2,4,6,8,10,12. Output rgb_registration.json, rgb_heightmaps_reg.npz."""
import glob, json, os, warnings, numpy as np
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as Rot
from d405_lib import *
warnings.filterwarnings("ignore")
run = sorted(glob.glob(os.path.join(HERE, "seconds_*_da3")))[-1]
z = np.load(os.path.join(run, "depths_da3_m.npz")); Dp = z["depths_m"]; fi = z["frame_indices"]; V, T, Hh, Ww = Dp.shape
cal = json.load(open(os.path.join(HERE, "session", "calibration.json")))
uu, vv = np.meshgrid(np.arange(Ww) + 0.0, np.arange(Hh) + 0.0); cams = []
for c in sorted(cal["cameras"], key=lambda c: c["index"]):
    K = np.array(c["K"], float); sw, sh = c["image_size"]; K[0] *= Ww / sw; K[1] *= Hh / sh
    R = np.array(c["R_world_to_cam"], float); t = np.array(c["t_world_to_cam"], float).ravel(); cams.append((K, R, t, -R.T @ t))
def world(v, t):
    K, R, tv, _ = cams[v]; d = Dp[v, t] * 1000.0; ok = np.isfinite(d) & (d > 0)
    P = np.stack([(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d], -1)[ok]; return (P - tv) @ R
P = np.load(os.path.join(HERE, "predictions.npz")); mask = P["mask"]; press = P["press"][fi]; near = P["cdist"] < 30
Hall = np.load(os.path.join(HERE, "heightmaps.npz"))["H"][1].astype(np.float32); Hd = Hall[fi]; ref_d = np.nanmedian(Hall[:46], 0)
C0 = np.array([45., -52., 40.])
def apply(p, X, cc):
    X = cc + (1 + p[6]) * (X - cc)                                   # depth scale about the camera centre
    return (X - C0) @ Rot.from_rotvec(p[:3]).as_matrix().T + C0 + p[3:6]
def box(X): return X[(X[:, 2] > 0) & (X[:, 2] < 85) & (X[:, 0] > X0 - 15) & (X[:, 0] < X1 + 15) & (X[:, 1] > Y0 - 15) & (X[:, 1] < Y1 + 15)]
def resid(p, data, cc):
    r = []
    for X, H1 in data:
        Q = apply(p, X, cc)
        h = map_coordinates(np.nan_to_num(np.where(mask, H1, np.nan), nan=-999), [(Q[:, 1] - Y0) / CELL - .5, (Q[:, 0] - X0) / CELL - .5], order=1, mode="constant", cval=-999)
        e = Q[:, 2] - h; e[(h < 0) | (np.abs(e) > 20)] = 0; r.append(e)
    return np.concatenate(r)
trp, tep = (1, 3, 5, 7, 9, 11), (2, 4, 6, 8, 10, 12)
rest_t = [t for t in range(T) if fi[t] < 46][::2]
pick = lambda ps: [t for p in ps for t in np.flatnonzero(press == p)[1::3]]
reg = {}; HMr = np.full((V, T, NY, NX), np.nan, np.float32)
for v in range(V):
    cc = cams[v][3]; tr = [(box(world(v, t))[::3], Hd[t]) for t in rest_t + pick(trp)]
    s = least_squares(resid, np.zeros(7), args=(tr, cc), loss="soft_l1", f_scale=1.5, x_scale=[.01, .01, .01, 1, 1, 1, .01])
    p = s.x; reg[v] = p
    for t in range(T): HMr[v, t] = height_map(apply(p, world(v, t), cc), 5, 75, min_pts=2)
    def score(HM_v):
        dr = (np.nanmedian(HM_v[fi < 46], 0)[None] - HM_v)[:, mask]; dd = (ref_d[None] - Hd)[:, mask]
        te = np.isin(press, tep); e = np.abs(dr - dd)[te]; ha = np.abs(HM_v[:, mask] - Hd[:, mask])[te]
        ok = np.isfinite(dr[te]) & np.isfinite(dd[te]); cc_ = np.corrcoef(dr[te][ok], dd[te][ok])[0, 1]
        return f"height MAE {np.nanmean(ha):.2f}, drop MAE {np.nanmean(e):.2f} (near indenter {np.nanmean(e[:, near]):.2f}), drop corr {cc_:.2f}"
    raw = np.stack([height_map(world(v, t), 5, 75, min_pts=2) for t in range(T) if press[t] in tep or fi[t] < 46]); sel = np.array([press[t] in tep or fi[t] < 46 for t in range(T)])
    full_raw = np.full((T, NY, NX), np.nan, np.float32); full_raw[sel] = raw
    print(f"cam{v}: rot {np.degrees(np.linalg.norm(p[:3])):.2f} deg, shift {np.round(p[3:6], 1)} mm, depth scale {1 + p[6]:.3f}")
    print(f"   held-out presses  before: {score(full_raw)}"); print(f"   held-out presses  after:  {score(HMr[v])}", flush=True)
dd = (ref_d[None] - Hd)[:, mask]; te = np.isin(press, tep)
print("zero-map baseline on held-out presses: drop MAE", round(float(np.nanmean(np.abs(dd[te]))), 2), "near", round(float(np.nanmean(np.abs(dd[te][:, near]))), 2))
json.dump({f"cam{v}": dict(rotvec_deg=np.degrees(reg[v][:3]).tolist(), shift_mm=reg[v][3:6].tolist(), depth_scale=1 + float(reg[v][6])) for v in reg}, open(os.path.join(HERE, "rgb_registration.json"), "w"), indent=1)
np.savez_compressed(os.path.join(HERE, "rgb_heightmaps_reg.npz"), HM=HMr, fi=fi)
