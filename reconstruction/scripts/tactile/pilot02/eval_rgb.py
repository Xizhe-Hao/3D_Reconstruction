"""Step 5 (comparison): RGB-only reconstruction (4 Blackfly + DA3 depth) -> same height-map grid,
surface drop next to the indenter, compared with the D405 result. Output rgb_compare.json."""
import glob, json, os, warnings, numpy as np
from d405_lib import *
warnings.filterwarnings("ignore")
run = sorted(glob.glob(os.path.join(HERE, "seconds_*_da3")))[-1]
z = np.load(os.path.join(run, "depths_da3_m.npz")); Dp = z["depths_m"]; fi = z["frame_indices"]; V, T, Hh, Ww = Dp.shape
cal = json.load(open(os.path.join(HERE, "session", "calibration.json")))
uu, vv = np.meshgrid(np.arange(Ww) + 0.0, np.arange(Hh) + 0.0); cams = []
for c in sorted(cal["cameras"], key=lambda c: c["index"]):
    K = np.array(c["K"], float); sw, sh = c["image_size"]; K[0] *= Ww / sw; K[1] *= Hh / sh
    cams.append((K, np.array(c["R_world_to_cam"], float), np.array(c["t_world_to_cam"], float).ravel()))

def world(v, t):
    K, R, tv = cams[v]; d = Dp[v, t] * 1000.0; ok = np.isfinite(d) & (d > 0)
    P = np.stack([(uu - K[0, 2]) / K[0, 0] * d, (vv - K[1, 2]) / K[1, 1] * d, d], -1)[ok]; return (P - tv) @ R

P = np.load(os.path.join(HERE, "predictions.npz")); mask = P["mask"]; near = P["cdist"] < 30; mxT = np.where(P["hasmap"], P["mx_t"], np.nan); press = P["press"]
HM = np.stack([[height_map(world(v, t), 10, 75, min_pts=2) for t in range(T)] for v in range(V)])     # (V,T,NY,NX)
rest = [t for t in range(T) if fi[t] < 46]
ref = np.nanmedian(HM[:, rest], 1); drop = ref[:, None] - HM
print("run", os.path.basename(run), "frames", T, "rest frames", len(rest))
print("sponge top height at rest per camera (median over mask):", [round(float(np.nanmedian(ref[v][mask])), 1) for v in range(V)], "| D405:", round(float(np.nanmedian(P["ref"][mask])), 1))
print("cells of the D405 mask seen at rest per camera:", [int(np.isfinite(ref[v][mask]).sum()) for v in range(V)], "of", int(mask.sum()))
out = {}
for name, vs in (("all4", [0, 1, 2, 3]), ("cam0+2", [0, 2])):
    f = np.nanmedian(drop[vs], 0)[:, mask]                       # (T, cells)
    mx = np.array([np.nanpercentile(r[near], 98) if np.isfinite(r[near]).sum() > 30 else np.nan for r in f])
    loaded = press[fi] > 0; e = mx - mxT[fi]
    cell = np.abs(f - P["M"][fi])[loaded & P["hasmap"][fi]]
    print(f"{name}: max visible drop vs D405, frames in a press: MAE {np.nanmean(np.abs(e[loaded])):.2f} mm, bias {np.nanmean(e[loaded]):+.2f} mm;"
          f" corr {np.corrcoef(mx[np.isfinite(e)], mxT[fi][np.isfinite(e)])[0, 1]:.3f}; per-cell map MAE {np.nanmean(cell):.2f} mm (near indenter {np.nanmean(cell[:, near]):.2f});"
          f" unloaded frames: |drop| {np.nanmean(np.abs(mx[~loaded])):.2f} mm")
    out[name] = dict(mx=mx, mae=float(np.nanmean(np.abs(e[loaded]))), bias=float(np.nanmean(e[loaded])), cell=float(np.nanmean(cell)), cell_near=float(np.nanmean(cell[:, near])))
for p in range(1, 13):
    m = (press[fi] == p); print(f"press {p:2d}: D405 {np.nanmedian(mxT[fi][m]):5.1f}  RGB all4 {np.nanmedian(out['all4']['mx'][m]):5.1f}  RGB cam0+2 {np.nanmedian(out['cam0+2']['mx'][m]):5.1f}")
best = "all4"; o = out[best]   # same bias as cam0+2 but far less noisy (corr 0.77 vs 0.46)
json.dump(dict(frame=[int(x) for x in fi], drop=[None if not np.isfinite(v) else round(float(v), 2) for v in o["mx"]], which=best, mae=o["mae"], bias=o["bias"],
               note=f"绿色点：4 台 RGB 相机 + DA3 学习深度的重建（每秒 1 帧），不使用深度相机。它能跟上每次按压的趋势，但测到的下沉只有 D405 的一半左右（按压期间平均少 {-o['bias']:.1f} mm）。"
                    "把每台 RGB 的表面配准到 D405 之后，逐格的形变图仍然对不上（最好的一台相关系数 0.65），所以形变真值只用 D405，RGB 不参与训练。"),
          open(os.path.join(HERE, "rgb_compare.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
