"""Tactile -> deformation map, press_20261214.

Label: fused D405 height map minus the session's height map before the first contact (mm, negative = pressed in).
Under the indenter the cameras see nothing of the sample; there the label is written from the indenter's geometry
and the crosshead travel (indenter_fill.py: indentation = travel - travel at contact), on the 2 mm world map.
The filled map is then resampled into the sponge frame (origin at the sponge centre, v along its long side),
because the film is taped on the sponge and the sponge was moved between sessions. Every label cell keeps its
source (measured by the cameras / written from the indenter / joined between the two) and the scores are given
per source.
Model: PCA of the maps + extra-trees from the 16 pad responses. Tests as in analyze.py: seen condition (press g of
every session held out), new session, new indenter, new sponge.

  python -I deform.py --maps <maps dir> --pred <predictions.npz of analyze.py> --work <out dir> [--jobs 4]
writes deform_results.json, deform_examples.png, deform_log lines on stdout and deform_labels/<session>.npz
(Y[n, nv*nu] float16, source[n, nv*nu] uint8, frames).
"""
import os, sys, glob, json, time
from multiprocessing import Pool
import numpy as np, cv2
from scipy import sparse, ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import indenter_fill as IF

def arg(n, d=None): return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
MAPS, WORK, PRED, JOBS = arg("--maps"), arg("--work"), arg("--pred"), int(arg("--jobs", "4"))
G = 4.0                                   # cell of the sponge-frame grid, mm
HU, HV = 64.0, 92.0                       # half extent of the grid along the short and the long side, mm
NU, NV = int(2 * HU / G), int(2 * HV / G)
K = 20                                    # PCA components
SIZE = {"A": (146.0, 193.0), "B": (146.0, 193.0)}   # sponge top, short x long side, mm (measured on the maps)
PRIOR = (70.0, -78.0)                     # where to look for the indenter in the world frame, mm
np.seterr(all="ignore")
_P = {}
def P():
    if "p" not in _P: _P["p"] = np.load(PRED)
    return _P["p"]

def feats(R, kind):                       # same features as analyze.py
    r = R / 100.0
    if kind == "pads": X = np.hstack([r, r ** 2, r.sum(1, keepdims=True)])
    else:
        srt = -np.sort(-r, 1); c = np.clip(r, 0, None)
        X = np.hstack([srt[:, :6], c.sum(1, keepdims=True), (c ** 2).sum(1, keepdims=True), (c > 1).sum(1, keepdims=True),
                       (c > 0.5).sum(1, keepdims=True), srt[:, :2].sum(1, keepdims=True)])
    return np.hstack([X, X - np.roll(X, 3, 0), X - np.roll(X, 9, 0)])

def prep(s):
    """Pass 1: unpressed surface, sponge frame, travel at contact, indenter position (own fit)."""
    z = np.load(f"{MAPS}/{s}.npz"); H = z["H"].astype(np.float32); fr = z["frames"]; roi = z["roi"]; cell = float(z["cell"])
    p = P(); tr, F, t = p[s + "|tr"][fr], p[s + "|F"][fr], p[s + "|t"][fr]
    tc, info = IF.contact_travel(tr, F, t)
    pressed = np.nan_to_num(F - info["load_offset_n"]) > 0.3
    first = int(np.argmax(pressed)) if pressed.any() else len(F)
    H0 = np.nanmedian(H[:max(first - 3, 5)], 0)                  # surface before the first contact
    top = np.nanmedian(H0[np.isfinite(H0) & (H0 > 30) & (H0 < 60)])
    sp = np.abs(H0 - top) < 5                                    # sponge top
    op = ndimage.binary_opening(sp, iterations=3)                # drops thin bridges to things beside the sponge
    lab, n = ndimage.label(op); big = lab == (1 + np.argmax(ndimage.sum(op, lab, range(1, n + 1))))
    big = ndimage.binary_fill_holes(ndimage.binary_closing(big, iterations=4))
    cnt = max(cv2.findContours(big.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
    (cx, cy), (w, h), a = cv2.minAreaRect(cnt)                   # in cells
    if w > h: w, h, a = h, w, a + 90                             # h = long side
    a = (a + 90) % 180 - 90                                      # long side within 90 deg of the map's y axis
    th = np.deg2rad(a); ey = np.array([-np.sin(th), np.cos(th)])
    L = SIZE[s.split("_")[0]][1] / cell                          # sponge partly outside the map: put the centre where the full length gives it
    if h < L - 3 and (big[0].any() or big[-1].any()):
        sh = (L - h) / 2 * (-1 if big[0].any() else 1) * np.sign(ey[1]); cx += sh * ey[0]; cy += sh * ey[1]
    # refine: the sponge top has a known size, so slide a rectangle of that size over the outline and keep the best overlap.
    # This is not thrown off by things that merge with the outline at one end, nor by a sponge partly outside the map.
    if "--no-refine" not in sys.argv:
        from scipy.optimize import minimize
        Wc, Lc = SIZE[s.split("_")[0]][0] / cell, SIZE[s.split("_")[0]][1] / cell; gy, gx = np.mgrid[:big.shape[0], :big.shape[1]]
        def miss(q):
            t_ = np.deg2rad(q[2]); u_ = (gx - q[0]) * np.cos(t_) + (gy - q[1]) * np.sin(t_); v_ = -(gx - q[0]) * np.sin(t_) + (gy - q[1]) * np.cos(t_)
            r_ = (np.abs(u_) <= Wc / 2) & (np.abs(v_) <= Lc / 2); return 1 - (r_ & big).sum() / max((r_ | big).sum(), 1)
        best = min((minimize(miss, q0, method="Nelder-Mead", options=dict(initial_simplex=np.array(q0) + np.array([[0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 4]]),
                             xatol=0.05, fatol=1e-4, maxiter=400)) for q0 in ([cx, cy, a], [cx, cy, 10.0], [np.argwhere(big)[:, 1].mean(), np.argwhere(big)[:, 0].mean(), 10.0])),
                   key=lambda r_: r_.fun)
        if best.fun < miss([cx, cy, a]): cx, cy, a = float(best.x[0]), float(best.x[1]), float((best.x[2] + 90) % 180 - 90)
    # the waiting indenter shows in H0 in some sessions: there the unpressed surface is taken from the sponge around it
    bad = big & ~sp
    _, (jy, jx) = ndimage.distance_transform_edt(~(big & sp), return_indices=True)
    H0 = np.where(bad, H0[jy, jx], H0)
    x, y = IF.grid_xy(roi, cell, H0.shape)
    before = np.flatnonzero((tr > tc - 4) & (tr < tc - 0.5))
    Db = np.nanmedian(H[before], 0) - H0 if len(before) else np.full(H0.shape, np.nan)
    where = IF.locate(Db, x, y, s.split("_")[1], PRIOR)
    where["fit"] = "locate"
    offs = IF.SHAPES[s.split("_")[1]].get("offsets", ())
    if len(offs) > 1 and where["iou"] < 0.6:
        # twin circles far apart: the bar between them is thinner than locate()'s clean-up, so its silhouette keeps one
        # circle only. Here: the two largest blobs above the surface; centre = their midpoint, angle = the line through
        # them. The circles' holders stand higher than the bar, so a high threshold separates them best; a fit counts
        # only if the blobs are as far apart as the two circles of this indenter.
        near = (x - PRIOR[0]) ** 2 + (y - PRIOR[1]) ** 2 <= 55 ** 2; up = (np.nan_to_num(Db) > 3) & near
        for thr, it in ((20, 1), (10, 1), (3, 2)):
            hi = ndimage.binary_opening((np.nan_to_num(Db) > thr) & near, iterations=it); lab, n = ndimage.label(hi)
            if n < 2: continue
            two = 1 + np.argsort(ndimage.sum(hi, lab, range(1, n + 1)))[-2:]
            c = np.array([[x[lab == k].mean(), y[lab == k].mean()] for k in two]); d = c[1] - c[0]
            if abs(np.hypot(*d) - (max(offs) - min(offs))) < 5:
                ctr, ang = tuple(c.mean(0)), float(np.degrees(np.arctan2(d[1], d[0])) % 180)
                fp = IF.shadow(s.split("_")[1], x, y, ctr, ang, 1.0)
                where = dict(centre=ctr, angle=ang, iou=float((fp & up).sum() / (fp | up).sum()), silhouette=up, centroid=ctr,
                             silhouette_cells=int(up.sum()), fit="two blobs", spacing=float(np.hypot(*d)), trusted=True)
                break
    return s, dict(H0=H0, big=big, cx=cx, cy=cy, angle=a, size=(w * cell, h * cell), tc=tc, info=info, where=where, first=first)

def label(job):
    """Pass 2: deformation on the world map, indenter written in, resampled to the sponge frame with its source."""
    s, g, centre, ang = job
    z = np.load(f"{MAPS}/{s}.npz"); H = z["H"].astype(np.float32); fr = z["frames"]; roi = z["roi"]; cell = float(z["cell"])
    p = P(); tr = p[s + "|tr"][fr]; ind = s.split("_")[1]
    x, y = IF.grid_xy(roi, cell, g["H0"].shape)
    D = H - g["H0"]; del H
    D, src = IF.fill(D, x, y, ind, centre, ang, tr - g["tc"], blocked=g["where"]["silhouette"])
    off = (src == IF.MEASURED) & ~((D > -40) & (D < 15))         # stray camera values
    src[off] = IF.NONE; D[off] = np.nan
    th = np.deg2rad(g["angle"]); ex = np.array([np.cos(th), np.sin(th)]); ey = np.array([-np.sin(th), np.cos(th)])
    yy, xx = np.mgrid[:D.shape[1], :D.shape[2]]
    u = ((xx - g["cx"]) * ex[0] + (yy - g["cy"]) * ex[1]) * cell; v = ((xx - g["cx"]) * ey[0] + (yy - g["cy"]) * ey[1]) * cell
    iu, iv = np.floor((u + HU) / G).astype(int), np.floor((v + HV) / G).astype(int)
    ok = ndimage.binary_erosion(g["big"], iterations=1) & (iu >= 0) & (iu < NU) & (iv >= 0) & (iv < NV)
    sel = np.flatnonzero(ok); tgt = (iv * NU + iu).ravel()[sel]
    A = sparse.csr_matrix((np.ones(len(sel), np.float32), (tgt, sel)), shape=(NU * NV, ok.size))
    D = D.reshape(len(D), -1); src = src.reshape(len(src), -1)
    cnt = lambda m: (A @ m.astype(np.float32).T).T
    den = cnt(src != IF.NONE); num = (A @ np.where(src != IF.NONE, D, 0).T).T
    cm, cw, cj = cnt(src == IF.MEASURED), cnt(src == IF.WRITTEN), cnt(src == IF.JOINED)
    Y = np.where(den >= 2, num / np.maximum(den, 1), np.nan).astype(np.float32)          # n x (NV*NU)
    # source of a 4 mm cell: the commonest among its 2 mm cells; measured only if they outnumber both others
    S = np.where(cm > np.maximum(cw, cj), IF.MEASURED, np.where(cw >= cj, IF.WRITTEN, IF.JOINED)).astype(np.uint8)
    S[den < 2] = IF.NONE
    wx, wy = (centre[0] - roi[0]) / cell - 0.5, (centre[1] - roi[2]) / cell - 0.5
    ic = [float(((wx - g["cx"]) * ex[0] + (wy - g["cy"]) * ex[1]) * cell), float(((wx - g["cx"]) * ey[0] + (wy - g["cy"]) * ey[1]) * cell)]
    os.makedirs(f"{WORK}/deform_labels", exist_ok=True)
    np.savez_compressed(f"{WORK}/deform_labels/{s}.npz", Y=Y.astype(np.float16), source=S, frames=fr, grid=np.array([G, NU, NV, HU, HV]),
                        indentation=(tr - g["tc"]).astype(np.float32), indenter_uv=np.array(ic), sponge_angle=g["angle"])
    return s, Y.astype(np.float16), S, fr, ic

if __name__ == "__main__":
    from sklearn.decomposition import PCA
    from sklearn.ensemble import ExtraTreesRegressor
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(WORK, exist_ok=True); t0 = time.time()
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{MAPS}/*.npz") if ".tmp" not in f)
    names = [s for s in names if s + "|pid" in P().files]
    with Pool(JOBS) as pool: Gm = dict(pool.map(prep, names, chunksize=1))
    agreed = IF.consensus({s: Gm[s]["where"] for s in names})
    print("indenter in the world frame (median of the fits with iou >= 0.6):")
    for i, c in agreed.items(): print(f"  {i}: centre ({c['centre'][0]:.1f}, {c['centre'][1]:.1f}), angle {c['angle']:.0f}, from {c['sessions']} session(s)")
    jobs = []
    for s in names:
        w, i = Gm[s]["where"], s.split("_")[1]
        own = w["iou"] >= 0.6 or w.get("trusted", False)
        if own: c, frm = w, "own fit" + (" (two blobs)" if w["fit"] == "two blobs" else "")
        elif i in agreed: c, frm = agreed[i], "consensus"
        else:                                                    # no usable fit of this indenter in any session: centre = median of the
            kin = [k for k in agreed if k[0] == i[0]]            # other indenters, angle = that of its own family (D1 for D2, D3)
            c = dict(centre=tuple(np.median([agreed[k]["centre"] for k in agreed], 0)), angle=agreed[kin[0]]["angle"] if kin else 0.0)
            frm = "fallback (other indenters)"
        Gm[s]["own"] = own; Gm[s]["from"] = frm
        jobs.append((s, Gm[s], tuple(c["centre"]), float(c["angle"])))
    with Pool(JOBS) as pool: out = pool.map(label, jobs, chunksize=1)
    S = {}; p = P()
    for (s, Y, Sr, fr, ic), job in zip(out, jobs):
        g = Gm[s]; Y = Y.astype(np.float32)
        good = np.isfinite(Y).mean(0) > 0.9                      # for training: unknown cells take the nearest usually-known cell
        _, (jv, ju) = ndimage.distance_transform_edt(~good.reshape(NV, NU), return_indices=True)
        Yf = np.nan_to_num(np.where(np.isfinite(Y), Y, Y[:, (jv * NU + ju).ravel()]))
        off = g["info"]["load_offset_n"]
        S[s] = dict(Y=Y, Yf=Yf, src=Sr, R=p[s + "|R"][fr], pid=p[s + "|pid"][fr], sink=p[s + "|sink"][fr], hold=p[s + "|hold"][fr].astype(bool),
                    dep=p[s + "|tr"][fr] - g["tc"], geo=dict(sponge_size=g["size"], sponge_angle=g["angle"], indenter_uv=ic, indenter_world=job[2],
                    indenter_angle=job[3], own_fit_iou=g["where"]["iou"], position_from=g["from"],
                    contact_travel=g["tc"], contact_spread=g["info"].get("spread"), contact_from=g["info"]["used"], load_offset_n=off))
        fq = [float((Sr[S[s]["pid"] > 0] == k).mean()) for k in (1, 2, 3)]
        print(f"{s:24s} sponge {g['size'][0]:.0f}x{g['size'][1]:.0f} angle {g['angle']:+.0f} | contact {g['tc']:.2f} mm, load offset {off:+.2f} N | indenter world "
              f"({job[2][0]:.1f},{job[2][1]:.1f}) {g['from'].split()[0]} iou {g['where']['iou']:.2f}, u,v ({ic[0]:.0f},{ic[1]:.0f}) | deepest {np.nanmax(S[s]['dep']):.1f} mm | "
              f"cells measured {fq[0]:.2f} written {fq[1]:.3f} joined {fq[2]:.3f}", flush=True)
    print(f"labels done {time.time()-t0:.0f}s", flush=True)
    json.dump({s: S[s]["geo"] for s in names}, open(f"{WORK}/deform_geometry.json", "w"), indent=1)
    if "--labels-only" in sys.argv: sys.exit()
    ind = {s: s.split("_")[1] for s in names}; spg = {s: s.split("_")[0] for s in names}
    for d in S.values(): d["lab"] = np.isfinite(d["dep"]); d["ev"] = d["lab"] & (d["pid"] > 0)

    et = lambda: ExtraTreesRegressor(n_estimators=60, min_samples_leaf=4, max_features=0.5, n_jobs=6, random_state=0)
    def fit(X, qs, drop=None):
        ms = [S[q]["lab"] & ((S[q]["pid"] != drop) if drop else True) for q in qs]
        for m in ms: m[np.arange(len(m)) % 3 != 0] = False           # every 3rd frame is enough to train on
        Xt = np.vstack([X[q][m] for q, m in zip(qs, ms)]); Yt = np.vstack([S[q]["Yf"][m] for q, m in zip(qs, ms)])
        pca = PCA(K, random_state=0).fit(Yt); mdl = et().fit(Xt, pca.transform(Yt))
        press = np.vstack([S[q]["Yf"][m & (S[q]["pid"] > 0)] for q, m in zip(qs, ms)])
        return lambda x: pca.inverse_transform(mdl.predict(x)).astype(np.float32), press.mean(0)

    pred = {s: {} for s in names}
    for kind in ("pads", "free"):
        X = {s: feats(S[s]["R"], kind) for s in names}
        for s in names: pred[s][f"{kind}_seen"] = np.full(S[s]["Y"].shape, np.nan, np.float32); pred[s]["mean_seen"] = pred[s][f"{kind}_seen"].copy()
        for g in range(1, int(max(S[s]["pid"].max() for s in names)) + 1):
            f, mu = fit(X, names, drop=g)
            for s in names:
                m = S[s]["pid"] == g
                if m.any(): pred[s][f"{kind}_seen"][m] = f(X[s][m]); pred[s]["mean_seen"][m] = mu
        for s in names:
            f, mu = fit(X, [q for q in names if q != s]); pred[s][f"{kind}_newsession"] = f(X[s]); pred[s]["mean_newsession"] = mu
        for key, grp in (("newindenter", ind), ("newsponge", spg)):
            for i in sorted(set(grp.values())):
                tr_ = [q for q in names if grp[q] != i]
                if not tr_: continue
                f, mu = fit(X, tr_)
                for s in names:
                    if grp[s] == i: pred[s][f"{kind}_{key}"] = f(X[s]); pred[s][f"mean_{key}"] = mu
        print(f"done {kind} {time.time()-t0:.0f}s", flush=True)

    # ---------- scores: frames inside a press, per source of the label ----------
    lo = lambda M: np.nanpercentile(M, 3, axis=1)                 # depth of the dent: 3rd percentile of the labelled cells
    def score(s, p, sel):
        d = S[s]; Y = d["Y"][sel]; sr = d["src"][sel]
        Pm = np.broadcast_to(p, d["Y"].shape)[sel] if np.ndim(p) else np.zeros_like(Y)
        E = np.abs(Pm - Y); me = lambda m: float(np.nanmean(E[m])) if m.any() else np.nan
        hard = (sr == IF.MEASURED) | (sr == IF.WRITTEN)
        return dict(measured=me(sr == IF.MEASURED), measured_dent=me((sr == IF.MEASURED) & (Y < -2)), written=me(sr == IF.WRITTEN), joined=me(sr == IF.JOINED),
                    depth=float(np.nanmean(np.abs(lo(np.where(hard, Pm, np.nan)) - lo(np.where(hard, Y, np.nan))))))
    rows = {}
    for s in names:
        r = {}
        for nm, sel in (("press", S[s]["ev"]), ("holds", S[s]["ev"] & S[s]["hold"])):
            if not sel.any(): continue
            r[f"{nm}|zero"] = score(s, 0, sel)
            for k, p_ in pred[s].items(): r[f"{nm}|{k}"] = score(s, p_, sel)
        rows[s] = r
    keys = sorted({k for r in rows.values() for k in r}); M = ("measured", "measured_dent", "written", "joined", "depth")
    summ = {k: {m: float(np.nanmean([rows[s][k][m] for s in names if k in rows[s]])) for m in M} | {"sessions": sum(k in rows[s] for s in names)} for k in keys}
    print("\n== mean abs error (mm), mean over sessions. measured = cells the cameras see, measured_dent = those pressed in > 2 mm, written = under the indenter "
          "(from its geometry), joined = interpolated band, depth = error of the dent depth (3rd percentile of measured + written cells) ==")
    for k in keys: print(f"{k:28s} n={summ[k]['sessions']:2d}  " + "  ".join(f"{m} {summ[k][m]:.2f}" for m in M))
    cols = ["zero", "mean_newsession", "pads_seen", "pads_newsession", "free_newsession", "pads_newindenter", "pads_newsponge"]
    for m in ("measured_dent", "written"):
        print(f"\n== per session, frames inside a press: {m} =="); print(" " * 24 + " ".join(f"{c[:15]:>15s}" for c in cols))
        for s in names: print(f"{s:24s}" + " ".join(f"{rows[s].get('press|' + c, {}).get(m, np.nan):15.2f}" for c in cols))
    json.dump(dict(summary=summ, sessions=rows, grid=dict(cell=G, nu=NU, nv=NV), geometry={s: S[s]["geo"] for s in names},
                   indenters={i: dict(centre=c["centre"], angle=c["angle"], sessions=c["sessions"]) for i, c in agreed.items()}),
              open(f"{WORK}/deform_results.json", "w"), indent=1)

    # ---------- pictures: deepest hold of some sessions ----------
    show = names[:: max(1, len(names) // 8)][:8]
    fig, ax = plt.subplots(len(show), 5, figsize=(14, 3.4 * len(show)), squeeze=False)
    for i, s in enumerate(show):
        d = S[s]; k = np.flatnonzero(d["ev"])[np.nanargmax(d["dep"][d["ev"]])]; known = d["src"][k] != IF.NONE
        ims = [d["Y"][k], pred[s]["pads_seen"][k], pred[s]["pads_newsession"][k], pred[s]["mean_newsession"]]
        for a, im, t in zip(ax[i], ims, [f"{s}\nlabel (cameras + indenter)", "tactile, seen condition", "tactile, new session", "no tactile: mean map"]):
            q = a.imshow(np.where(known, im, np.nan).reshape(NV, NU), origin="lower", extent=[-HU, HU, -HV, HV], vmin=-22, vmax=22, cmap="RdBu")
            a.set_title(t, fontsize=8); plt.colorbar(q, ax=a)
        q = ax[i][4].imshow(d["src"][k].reshape(NV, NU).astype(float), origin="lower", extent=[-HU, HU, -HV, HV], vmin=0, vmax=3, cmap="viridis")
        ax[i][4].set_title("source: 0 none, 1 measured, 2 written, 3 joined", fontsize=8); plt.colorbar(q, ax=ax[i][4])
    plt.tight_layout(); plt.savefig(f"{WORK}/deform_examples.png", dpi=70)
    print("wrote", WORK)
