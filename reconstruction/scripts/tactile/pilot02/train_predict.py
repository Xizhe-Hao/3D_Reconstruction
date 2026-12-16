"""Step 3: tactile (16 pads) -> force, indentation depth, surface deformation map.
Validation = leave one press out (12 folds): every frame is predicted by a model that never saw its press.
Run with .venv-mvtracker (needs scikit-learn). Output predictions.npz."""
import json, sys, warnings, numpy as np, pandas as pd
from scipy.ndimage import binary_dilation
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from d405_lib import *
warnings.filterwarnings("ignore")
d = pd.read_csv(SHARE + "/frames_aligned.csv"); N = len(d)
pads = [c for c in d.columns if c.endswith("_adc12")]
press = d.press.fillna(0).astype(int).values
phase = d.phase.fillna("free").values

# ---- segments: one per press, split halfway between presses -------------------------------
f0 = np.array([np.flatnonzero(press == p)[0] for p in range(1, 13)])
f1 = np.array([np.flatnonzero(press == p)[-1] for p in range(1, 13)])
cut = np.r_[0, (f1[:-1] + f0[1:]) // 2 + 1, N]; seg = np.zeros(N, int)
for i in range(12): seg[cut[i]:cut[i + 1]] = i + 1

# ---- labels --------------------------------------------------------------------------------
F = d.load_N_smooth.values.copy()
k1 = np.arange(f0[0] - 6, f0[0] + 12); o = np.argsort(F[k1])
contact = float(np.interp(0.3, F[k1][o], d.distance_mm.values[k1][o]))
top = float(np.nanmax(d.distance_mm))
depth = np.clip(contact - d.distance_mm.values, 0, None)   # mm below first contact (0.3 N in press 1)
print(f"crosshead top {top:.2f} mm, contact (0.3 N, press 1) at {contact:.2f} mm")
lab = np.isfinite(F) & np.isfinite(depth)

# ---- tactile features ----------------------------------------------------------------------
A = d[pads].values.astype(float)
base_fixed = np.median(A[:46], 0)
base_pre = np.zeros((N, 16))
for i in range(12):
    w = np.arange(max(0, f0[i] - 30), max(6, f0[i] - 10)) if i else np.arange(0, 40)
    base_pre[seg == i + 1] = np.median(A[w], 0)

def feats(base, kind):
    r = (base - A) / 100.0
    out = [r]
    if "sq" in kind: out += [r ** 2, r.sum(1, keepdims=True), r.sum(1, keepdims=True) ** 2]
    if "dt" in kind:
        for lag in (3, 9):
            p = np.vstack([np.repeat(r[:1], lag, 0), r[:-lag]]); out += [r - p]
    return np.hstack(out)

# ---- deformation maps from D405 ...845 ------------------------------------------------------
H = np.load(os.path.join(HERE, "heightmaps.npz"))["H"][1].astype(np.float32)
ref = np.nanmedian(H[:46], 0); D = ref[None] - H             # drop, + = pushed down
xs = X0 + (np.arange(NX) + .5) * CELL; ys = Y0 + (np.arange(NY) + .5) * CELL; XX, YY = np.meshgrid(xs, ys)
okf = np.isfinite(D).mean((1, 2)) > 0.3                       # frames that have a depth image
valid = np.isfinite(D[okf]).mean(0)
deep = D[(press >= 9) & (phase == "hold") & okf]
rise = np.nanmax(-np.nan_to_num(deep, nan=0), 0)             # cells that go UP a lot = indenter body
ind_zone = (XX > 30) & (np.abs(YY + 50) < 30)
mask = (valid > 0.97) & ~((rise > 6) & ind_zone)
mask &= ~binary_dilation(((rise > 6) | (valid < 0.6)) & ind_zone & (XX > 36), iterations=1)
iy, ix = np.nonzero(mask); print("mask cells", mask.sum(), "bbox rows", iy.min(), iy.max() + 1, "cols", ix.min(), ix.max() + 1)
M = D[:, mask]
M = pd.DataFrame(M).interpolate(limit=6, limit_direction="both").values.astype(np.float32)  # short holes in time
M = np.clip(M, -12, 35); hasmap = np.isfinite(M).all(1) & okf
cdist = np.hypot(XX - 45, YY + 52)[mask]
print("frames with map", hasmap.sum(), "/", N)

# ---- leave-one-press-out -------------------------------------------------------------------
def mk(kind):
    if kind == "ridge": return make_pipeline(StandardScaler(), Ridge(alpha=3.0))
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=4, l2_regularization=1.0)

def lopo(X, y, kind, rows):
    pr = np.full(N, np.nan)
    for s in range(1, 13):
        tr = rows & (seg != s); te = seg == s
        pr[te] = mk(kind).fit(X[tr], y[tr]).predict(X[te])
    return pr

rep = lambda pr, y, m: float(np.nanmean(np.abs(pr[m] - y[m])))
loaded = lab & (press > 0); holdm = lab & (phase == "hold")
res = {}
print("\nLOPO MAE  [all labelled frames | frames in a press | hold frames]")
for bname, base in (("fixed", base_fixed), ("prepress", base_pre)):
    for fk in ("lin", "sq", "sq+dt"):
        X = feats(base, fk)
        for kind in ("ridge", "gbm"):
            pf = lopo(X, F, kind, lab); pd_ = lopo(X, depth, kind, lab)
            res[(bname, fk, kind)] = (pf, pd_)
            print(f"{bname:8s} {fk:6s} {kind:5s} force N: {rep(pf,F,lab):.2f} | {rep(pf,F,loaded):.2f} | {rep(pf,F,holdm):.2f}   depth mm: {rep(pd_,depth,lab):.2f} | {rep(pd_,depth,loaded):.2f} | {rep(pd_,depth,holdm):.2f}")
bF = np.mean([np.abs(F[lab & (seg == s)] - F[lab & (seg != s)].mean()).mean() for s in range(1, 13)])
bD = np.mean([np.abs(depth[lab & (seg == s)] - depth[lab & (seg != s)].mean()).mean() for s in range(1, 13)])
print("baseline (predict the training mean): force", round(bF, 2), "N, depth", round(bD, 2), "mm")
best = min(res, key=lambda k: rep(res[k][0], F, lab) / 20 + rep(res[k][1], depth, lab) / 18)
if arg("--model"): best = tuple(arg("--model").split(","))   # e.g. --model fixed,sq+dt,gbm
print("chosen:", best)
pF, pDp = res[best]; base = base_fixed if best[0] == "fixed" else base_pre; X = feats(base, best[1])

# deformation: PCA on the training maps, regress the coefficients from the tactile features
K = 4; pM = np.full(M.shape, np.nan, np.float32)
for s in range(1, 13):
    tr = hasmap & (seg != s); te = seg == s
    mu = M[tr].mean(0); U, S, Vt = np.linalg.svd(M[tr] - mu, full_matrices=False); B = Vt[:K]; C = (M[tr] - mu) @ B.T
    pc = np.column_stack([mk(best[2]).fit(X[tr], C[:, j]).predict(X[te]) for j in range(K)])
    pM[te] = mu + pc @ B
e = np.abs(pM - M); lm = hasmap & (press > 0); nearc = cdist < 30
print(f"\ndeformation map, LOPO, frames in a press: MAE all cells {np.nanmean(e[lm]):.2f} mm | within 30 mm of indenter {np.nanmean(e[lm][:, nearc]):.2f} mm"
      f" | zero-map baseline {np.nanmean(np.abs(M[lm])):.2f} / {np.nanmean(np.abs(M[lm][:, nearc])):.2f}")
mx_t = np.nanpercentile(M[:, nearc], 98, 1); mx_p = np.nanpercentile(pM[:, nearc], 98, 1)
print(f"deepest visible point (p98 near indenter): MAE {np.nanmean(np.abs(mx_t - mx_p)[lm]):.2f} mm, truth range {np.nanmin(mx_t[lm]):.1f}..{np.nanmax(mx_t[lm]):.1f}")
fr = hasmap & (press == 0)
print("free frames (no press): map MAE", round(float(np.nanmean(e[fr])), 2), "mm, force MAE", round(rep(pF, F, lab & (press == 0)), 2), "N")
per = pd.DataFrame({"press": range(1, 13), "F_peak": [np.nanmax(F[press == p]) for p in range(1, 13)],
                    "depth_peak": [np.nanmax(depth[press == p]) for p in range(1, 13)],
                    "force_MAE": [rep(pF, F, lab & (press == p)) for p in range(1, 13)],
                    "depth_MAE": [rep(pDp, depth, lab & (press == p)) for p in range(1, 13)],
                    "map_MAE_near": [float(np.nanmean(e[hasmap & (press == p)][:, nearc])) for p in range(1, 13)],
                    "map_MAE_all": [float(np.nanmean(e[hasmap & (press == p)])) for p in range(1, 13)]}).round(2)
print(per.to_string(index=False))
summary = dict(model="/".join(best), force_mae_all=rep(pF, F, lab), force_mae_press=rep(pF, F, loaded), force_mae_hold=rep(pF, F, holdm),
               depth_mae_all=rep(pDp, depth, lab), depth_mae_press=rep(pDp, depth, loaded), depth_mae_hold=rep(pDp, depth, holdm),
               force_baseline=float(bF), depth_baseline=float(bD), map_mae_press_all=float(np.nanmean(e[lm])), map_mae_press_near=float(np.nanmean(e[lm][:, nearc])),
               map_zero_all=float(np.nanmean(np.abs(M[lm]))), map_zero_near=float(np.nanmean(np.abs(M[lm][:, nearc]))),
               deepest_mae=float(np.nanmean(np.abs(mx_t - mx_p)[lm])), contact_mm=contact, per_press=per.to_dict("records"))
json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
np.savez_compressed(os.path.join(HERE, "predictions.npz"), F=F, pF=pF, depth=depth, pDepth=pDp, M=M, pM=pM, mask=mask, press=press, seg=seg,
                    hasmap=hasmap, resp=base - A, cdist=cdist, ref=ref, mx_t=mx_t, mx_p=mx_p)
