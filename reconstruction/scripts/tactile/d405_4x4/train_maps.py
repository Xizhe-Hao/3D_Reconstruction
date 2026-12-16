"""group7: fused surface-drop maps (truth) and tactile-only prediction of them, leave one press out."""
import numpy as np, cv2, warnings, lib44 as L
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")
ses = "group7_row4_right"
Z = np.load(f"maps_{ses}.npz"); H = Z["H"].astype(np.float32); fr = Z["frames"]; X0, X1, Y0, Y1, CELL = Z["grid"]
A = np.load("analysis.npz"); t = A[f"{ses}|t"]; seg = A[f"{ses}|seg"]; pid = A[f"{ses}|pid"]; R = A[f"{ses}|R"]; F = A[f"{ses}|F"]; sink = A[f"{ses}|sink"]
d, _, _ = L.load_session(ses); fi = d.frame_index.values; pos = {f: i for i, f in enumerate(fi)}; row = np.array([pos[f] for f in fr])   # map frame -> tactile row
print("tactile rows", len(fi), "map frames", len(fr))
rest = np.nanmedian(H[t[row] < 15], 0)                                   # per camera rest height
drop = rest[None] - H                                                    # + = surface went down
n = np.isfinite(drop).sum(1); D = np.where(n > 0, np.nansum(drop, 1) / np.maximum(n, 1), np.nan)   # mean over cameras that see the cell
top = np.nanmean(rest, 0); sponge = (top > 36) & (top < 50)
seen = np.isfinite(D).mean(0); mask = sponge & (seen > 0.97)
nc, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4); keep = lab == 1 + np.argmax(st[1:, 4])   # the sponge is the largest piece
mask = mask & (cv2.erode(cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), np.ones((5, 5), np.uint8)) > 0)   # drop 4 mm at the rim
ys, xs = np.nonzero(mask); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
print("sponge top median z %.1f; mask cells %d; bbox x %.0f..%.0f y %.0f..%.0f" % (np.nanmedian(top[sponge]), mask.sum(), X0 + x0 * CELL, X0 + x1 * CELL, Y0 + y0 * CELL, Y0 + y1 * CELL))
M = D[:, mask]; M = np.where(np.isfinite(M), M, 0.0)
hold = (pid[row] == 11)
big = np.median(M[hold], 0); print("deepest press: max cell drop %.1f mm, cells > 5 mm: %d" % (big.max(), (big > 5).sum()))
cy = ys[np.argsort(-big)[:40]].mean(); cx = xs[np.argsort(-big)[:40]].mean(); print("deepest cells centre (world mm): %.0f, %.0f" % (X0 + cx * CELL, Y0 + cy * CELL))
# tactile -> map, leave one press out (this session only: it is the only one with depth images from two cameras)
r = R[row] / 100.0; base = np.hstack([r, r ** 2, r.sum(1, keepdims=True)]); Xf = np.hstack([base, base - np.roll(base, 3, 0), base - np.roll(base, 9, 0)])
g = seg[row]; P = np.zeros_like(M)
for s in range(1, g.max() + 1):
    tr = g != s; te = g == s; pca = PCA(4).fit(M[tr]); C = pca.transform(M[tr])
    Cp = np.stack([HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_depth=4).fit(Xf[tr], C[:, k]).predict(Xf[te]) for k in range(4)], 1)
    P[te] = pca.inverse_transform(Cp)
inp = pid[row] > 0; dist = np.hypot((xs - cx) * CELL, (ys - cy) * CELL); near = dist < 40
e = np.abs(P - M)
print("map MAE in presses: all cells %.2f mm (zero map %.2f), within 40 mm of deepest point %.2f (zero %.2f)" % (e[inp].mean(), np.abs(M[inp]).mean(), e[inp][:, near].mean(), np.abs(M[inp][:, near]).mean()))
print("rest noise (first 15 s) per-cell sd %.2f mm" % M[t[row] < 15].std(0).mean())
mt = np.percentile(M, 98, 1); mp = np.percentile(P, 98, 1); print("deep-ring drop (p98) MAE in presses %.2f mm, corr with sink_mm %.3f" % (np.abs(mt - mp)[inp].mean(), np.corrcoef(mt[np.isfinite(sink[row])], sink[row][np.isfinite(sink[row])])[0, 1]))
np.savez_compressed("maps_pred_group7.npz", M=M.astype(np.float16), P=P.astype(np.float16), mask=mask, bbox=np.array([y0, y1, x0, x1]), row=row, centre=np.array([cx, cy]), top=top)
im = np.zeros(mask.shape, np.float32); im[mask] = big; v = cv2.applyColorMap(np.clip(im / 12 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS); v[~mask] = 0
tp = cv2.applyColorMap(np.clip((np.nan_to_num(top, nan=0) - 0) / 60 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
cv2.imwrite("debug_group7.png", cv2.resize(cv2.hconcat([tp, v]), None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
