"""Three ways to make tactile -> force / deformation generalise better, alone and combined (press_20261214).

  P  parametric: the sensor predicts where the indenter is (u, v in the sponge frame) and how deep it is; the map
     is then drawn from a template (mean deformation round the indenter as a function of depth, learnt on the
     training sessions only). Without P the map is regressed directly (PCA + extra-trees, as in deform.py).
  T  history: causal features of the last seconds (lags, moving averages, running maximum of the press so far,
     time in contact) on top of the current frame.
  A  flips: the 4x4 film mirrored left-right / up-down, the map (or u, v) mirrored about the film centre.

Tests as in deform.py: seen (press g of every session held out), new session, new indenter, new sponge.
Needs deform.py to have run (deform_labels/*.npz) and analyze.py (predictions.npz).

  python -I improve.py --pred <predictions.npz> --work <out dir> [--only base,P,...] [--reference]
Scores leave out press 1 of every session, which the +MC variant uses as a calibration press.
writes improve_results.json and prints the tables.
"""
import os, sys, glob, json, time, itertools
import numpy as np
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

def arg(n, d=None): return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
WORK, PRED = arg("--work"), arg("--pred")
ONLY = arg("--only"); ONLY = ONLY.split(",") if ONLY else None
np.seterr(all="ignore")
MEASURED, WRITTEN, JOINED = 1, 2, 3
K = 20
FILM = (-3.1, -4.9)       # film centre in the sponge frame, mm (nominal film origin mapped into the sponge frame, mean of A and B; see tune.py)
DBIN = np.arange(0, 26.0, 1.0)   # depth bins of the template, mm

# ---------------------------------------------------------------- data
p = np.load(PRED)
LABELS = arg("--labels", "deform_labels")                     # folder of label files inside --work
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{WORK}/{LABELS}/*.npz"))
S = {}
for s in names:
    z = np.load(f"{WORK}/{LABELS}/{s}.npz"); fr = z["frames"]
    G, NU, NV, HU, HV = z["grid"]; NU, NV = int(NU), int(NV)
    Y = z["Y"].astype(np.float32)
    good = np.isfinite(Y).mean(0) > 0.9
    _, (jv, ju) = ndimage.distance_transform_edt(~good.reshape(NV, NU), return_indices=True)
    Yf = np.nan_to_num(np.where(np.isfinite(Y), Y, Y[:, (jv * NU + ju).ravel()]))
    R = p[s + "|R"]                                                   # whole session, for the history features
    S[s] = dict(Y=Y, Yf=Yf, src=z["source"], fr=fr, Rall=R, pid_all=p[s + "|pid"], pid=p[s + "|pid"][fr], hold=p[s + "|hold"][fr].astype(bool),
                dep=z["indentation"].astype(np.float32), F=p[s + "|F"][fr], uv=z["indenter_uv"].astype(np.float32))
    d = S[s]; d["lab"] = np.isfinite(d["dep"]); d["ev"] = d["lab"] & (d["pid"] > 0)
    d["depc"] = np.clip(d["dep"], 0, None)                            # depth target: 0 while the indenter is above the sponge
ind = {s: s.split("_")[1] for s in names}; spg = {s: s.split("_")[0] for s in names}
ug = (np.arange(NU) + 0.5) * G - HU; vg = (np.arange(NV) + 0.5) * G - HV
print(f"{len(names)} sessions, grid {NU}x{NV} at {G} mm", flush=True)

# ---------------------------------------------------------------- features
def flipR(R, fu, fv):                      # pads r1c1..r4c4: column -> u, row -> -v
    r = R.reshape(len(R), 4, 4)
    if fu: r = r[:, :, ::-1]
    if fv: r = r[:, ::-1, :]
    return r.reshape(len(R), 16)

def now(R):                                # the current frame: pads, squares, sum, where the response sits
    r = R / 100.0; c = np.clip(r, 0, None); tot = c.sum(1, keepdims=True); w = c / np.maximum(tot, 0.3)
    g = w.reshape(len(r), 4, 4); col = (g.sum(1) * np.arange(4)).sum(1, keepdims=True); row = (g.sum(2) * np.arange(4)).sum(1, keepdims=True)
    srt = -np.sort(-r, 1)
    return np.hstack([r, r ** 2, tot, w, col, row, srt[:, :4], (c > 1).sum(1, keepdims=True), (c > 0.5).sum(1, keepdims=True)])

def feats(R, pid, hist):
    X = now(R); base = [X, X - np.roll(X, 3, 0), X - np.roll(X, 9, 0)]          # as before: change over 0.5 s and 1.5 s
    if hist:
        r = R / 100.0; c = np.clip(r, 0, None); tot = c.sum(1); n = len(r)
        lag = lambda a, k: np.vstack([a[:1].repeat(k, 0), a[:-k]]) if k else a
        ema = lambda a, al: np.array(list(itertools.accumulate(a, lambda m, x: m + al * (x - m))))
        core = np.hstack([r, tot[:, None]])
        ext = [core - lag(core, k) for k in (1, 6, 18, 36)]                        # 0.17, 1, 3, 6 s
        ext += [core - ema(core, al) for al in (0.3, 0.05)]                        # against the last ~0.5 s and ~3 s
        seg = np.cumsum(np.r_[True, pid[1:] != pid[:-1]])                          # running maximum since the press began
        rm = np.zeros_like(core)
        for k in np.unique(seg):
            m = seg == k; rm[m] = np.maximum.accumulate(core[m], 0)
        on = tot > 0.5; since = np.zeros(n)                                        # time in contact, s
        for i in range(1, n): since[i] = since[i - 1] + 1 / 6 if on[i] else 0.0
        ext += [rm, core / np.maximum(rm, 0.3), since[:, None], np.log1p(since)[:, None]]
        base += ext
    return np.hstack(base).astype(np.float32)

FE = {}
def X_of(s, hist, fu=False, fv=False):
    k = (s, hist, fu, fv)
    if k not in FE: FE[k] = feats(flipR(S[s]["Rall"], fu, fv), S[s]["pid_all"], hist)[S[s]["fr"]]
    return FE[k]

def flipY(Y, fu, fv):                      # mirror the map about the film centre (to the nearest cell)
    M = Y.reshape(len(Y), NV, NU)
    if fu: M = np.roll(M[:, :, ::-1], int(round(2 * FILM[0] / G)), 2)
    if fv: M = np.roll(M[:, ::-1, :], int(round(2 * FILM[1] / G)), 1)
    return M.reshape(len(Y), -1)
def flipuv(uv, fu, fv): return np.array([2 * FILM[0] - uv[0] if fu else uv[0], 2 * FILM[1] - uv[1] if fv else uv[1]], np.float32)
FLIPS = [(False, False), (True, False), (False, True), (True, True)]

# ---------------------------------------------------------------- template (parametric drawing)
CU, CV = 2 * NU, 2 * NV                    # canvas round the indenter
def to_canvas(Ym, uv):                     # mean map of one depth bin -> indenter-centred canvas (nearest cell)
    C = np.full((CV, CU), np.nan, np.float32)
    ou = int(round(NU / 2 - uv[0] / G)); ov = int(round(NV / 2 - uv[1] / G))    # canvas index = grid index + offset
    C[ov:ov + NV, ou:ou + NU] = Ym.reshape(NV, NU)
    return C

BIN = {}
def binned(s):                             # per session: mean map per depth bin, on the canvas (loading and unloading pooled)
    if s not in BIN:
        d = S[s]; out = np.full((len(DBIN), CV, CU), np.nan, np.float32)
        for k, lo in enumerate(DBIN):
            m = d["lab"] & (d["dep"] >= lo - 0.5) & (d["dep"] < lo + 0.5) & ((d["pid"] > 0) | (lo == 0))
            if m.sum() >= 3: out[k] = to_canvas(np.nanmean(d["Y"][m], 0), d["uv"])
        BIN[s] = out
    return BIN[s]

def template(qs, drop=None):
    """T[depth bin, canvas]: mean over the training sessions (each session counts once). `drop` is ignored for the
    template: a held-out press changes a per-bin session mean by a small fraction only."""
    T = np.nanmean(np.stack([binned(q) for q in qs]), 0)
    for k in range(len(T)):                # cells no session covers: nearest known cell, far field -> 0
        bad = ~np.isfinite(T[k])
        if bad.all(): T[k] = 0; continue
        _, (jv, ju) = ndimage.distance_transform_edt(bad, return_indices=True); T[k] = T[k][jv, ju]
    return T

def draw(T, u, v, dep):                    # maps for frames with indenter at (u, v) mm and depth dep mm
    n = len(dep); out = np.empty((n, NV * NU), np.float32)
    k = np.clip(dep, 0, DBIN[-1]) / (DBIN[1] - DBIN[0]); k0 = np.clip(np.floor(k).astype(int), 0, len(DBIN) - 2); w = (k - k0).astype(np.float32)
    cu = (ug[None, :] - u[:, None]) / G + CU / 2 - 0.5; cv = (vg[None, :] - v[:, None]) / G + CV / 2 - 0.5     # canvas coordinates, n x NU / n x NV
    for i in range(n):
        Ti = (1 - w[i]) * T[k0[i]] + w[i] * T[k0[i] + 1]
        vv, uu = np.meshgrid(cv[i], cu[i], indexing="ij")
        out[i] = ndimage.map_coordinates(Ti, [vv, uu], order=1, mode="nearest").ravel()
    return out

# ---------------------------------------------------------------- models
et = lambda: ExtraTreesRegressor(n_estimators=60, min_samples_leaf=4, max_features=0.5, n_jobs=8, random_state=0)
gb = lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=4, l2_regularization=1.0, random_state=0)
gbd = lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=6, l2_regularization=1.0, min_samples_leaf=40, random_state=0)   # force, depth

def train_rows(qs, drop, step):
    ms = []
    for q in qs:
        m = S[q]["lab"].copy()
        if drop: m &= S[q]["pid"] != drop
        m[np.arange(len(m)) % step != 0] = False; ms.append(m)
    return ms

def fit(cfg, qs, drop=None):
    """Returns predict(s) -> dict(map, F, dep, u, v) for a test session."""
    hist, aug, par = "T" in cfg, "A" in cfg, "P" in cfg
    fl = FLIPS if aug else FLIPS[:1]
    ms = train_rows(qs, drop, 3)
    Xt = np.vstack([X_of(q, hist, *f)[m] for f in fl for q, m in zip(qs, ms)])
    rep = lambda key: np.hstack([S[q][key][m] for q, m in zip(qs, ms)] * len(fl))
    F = rep("F"); okF = np.isfinite(F)
    mF = gbd().fit(Xt[okF], F[okF])
    if par:
        dep = rep("depc"); mD = gbd().fit(Xt, dep)
        con = dep > 1.0                                                   # the position is only defined while in contact
        U = np.hstack([np.full(m.sum(), flipuv(S[q]["uv"], *f)[0]) for f in fl for q, m in zip(qs, ms)])
        V = np.hstack([np.full(m.sum(), flipuv(S[q]["uv"], *f)[1]) for f in fl for q, m in zip(qs, ms)])
        mU = gb().fit(Xt[con], U[con]); mV = gb().fit(Xt[con], V[con]); T = template(qs)
        def predict(s):
            X = X_of(s, hist); d = np.clip(mD.predict(X), 0, None); u = mU.predict(X); v = mV.predict(X)
            return dict(map=draw(T, u, v, d), F=mF.predict(X), dep=d, u=u, v=v, T=T)
    else:
        Yt = np.vstack([flipY(S[q]["Yf"][m], *f) for f in fl for q, m in zip(qs, ms)])
        pca = PCA(K, random_state=0).fit(Yt); mM = et().fit(Xt, pca.transform(Yt))
        def predict(s):
            X = X_of(s, hist)
            return dict(map=pca.inverse_transform(mM.predict(X)).astype(np.float32), F=mF.predict(X))
    return predict

# ---------------------------------------------------------------- scores (same as deform.py)
lo3 = lambda M: np.nanpercentile(M, 3, axis=1)
def score(s, Pm, sel):
    d = S[s]; Y = d["Y"][sel]; sr = d["src"][sel]; Pm = Pm[sel]
    E = np.abs(Pm - Y); me = lambda m: float(np.nanmean(E[m])) if m.any() else np.nan
    hard = (sr == MEASURED) | (sr == WRITTEN)
    return dict(measured=me(sr == MEASURED), measured_dent=me((sr == MEASURED) & (Y < -2)), written=me(sr == WRITTEN), joined=me(sr == JOINED),
                depth=float(np.nanmean(np.abs(lo3(np.where(hard, Pm, np.nan)) - lo3(np.where(hard, Y, np.nan))))))

def running_median(x, on, pid):
    """Causal: median of x over the frames in contact since the press began (the indenter does not move within a press)."""
    out = x.copy()
    for k in np.unique(pid[pid > 0]):
        i = np.flatnonzero((pid == k) & on)
        if len(i): out[i] = [np.median(x[i[:j + 1]]) for j in range(len(i))]
    return out

def calibrate(pred, true, m):
    """One-press calibration: straight line through the predictions of the session's first press."""
    m = m & np.isfinite(true) & np.isfinite(pred)
    if m.sum() < 20: return pred
    a, b = np.polyfit(pred[m], true[m], 1); a = float(np.clip(a, 0.5, 2.0))
    return a * pred + (np.mean(true[m]) - a * np.mean(pred[m]))

def run(cfg):
    """All four tests for one configuration; returns {variant: {test: {metric: mean over sessions}}}.
    Variants (parametric only): +M position = running median within the press; +MC also force and depth calibrated on press 1."""
    out = {s: {} for s in names}; Ts = {}
    def put(s, test, pr, m=None):
        o = out[s].setdefault(test, {})
        for k, v in pr.items():
            if k == "T":
                if m is None: Ts[s, test] = v
                continue
            if m is None: o[k] = v
            else:
                if k not in o: o[k] = np.full((len(S[s]["dep"]),) + v.shape[1:], np.nan, np.float32)
                o[k][m] = v[m]
    for g in range(1, int(max(S[s]["pid"].max() for s in names)) + 1):
        f = fit(cfg, names, drop=g)
        for s in names:
            m = S[s]["pid"] == g
            if m.any(): put(s, "seen", f(s), m)
    for s in names: put(s, "newsession", fit(cfg, [q for q in names if q != s])(s))
    for test, grp in (("newindenter", ind), ("newsponge", spg)):
        for i in sorted(set(grp.values())):
            f = fit(cfg, [q for q in names if grp[q] != i])
            for s in names:
                if grp[s] == i: put(s, test, f(s))
    res = {}
    for var in (("", "+M", "+MC") if "P" in cfg else ("",)):
        res[cfg + var] = {}
        for test in ("seen", "newsession", "newindenter", "newsponge"):
            if var and test == "seen": continue
            rows = []
            for s in names:
                d = S[s]; o = dict(out[s][test]); sel = d["ev"] & (d["pid"] >= 2)          # press 1 is kept out: it may serve as calibration
                if var:
                    on = o["dep"] > 1.0
                    o["u"] = running_median(o["u"], on, d["pid"]); o["v"] = running_median(o["v"], on, d["pid"])
                    if "C" in var:
                        o["F"] = calibrate(o["F"], d["F"], d["pid"] == 1); o["dep"] = np.clip(calibrate(o["dep"], d["depc"], d["pid"] == 1), 0, None)
                    o["map"] = draw(Ts[s, test], o["u"], o["v"], o["dep"])
                r = score(s, o["map"], sel)
                okF = sel & np.isfinite(d["F"]); r["force"] = float(np.nanmean(np.abs(o["F"][okF] - d["F"][okF])))
                if "dep" in o:
                    con = sel & (d["dep"] > 1)
                    r["dep_err"] = float(np.nanmean(np.abs(o["dep"][sel] - d["depc"][sel])))
                    r["pos_err"] = float(np.nanmean(np.hypot(o["u"][con] - d["uv"][0], o["v"][con] - d["uv"][1])))
                rows.append(r)
            res[cfg + var][test] = {k: float(np.nanmean([r[k] for r in rows if k in r])) for k in rows[0]} | {"per_session": dict(zip(names, rows))}
    return res

def reference():
    """No tactile at all, and the template with the true position and depth (the best the drawing can do)."""
    res = {}
    for test, grp in (("newsession", {s: s for s in names}), ("newindenter", ind), ("newsponge", spg)):
        rows = {"mean map": [], "template, true position+depth": [], "template of the same indenter, true position+depth": []}
        for i in sorted(set(grp.values())):
            tr_ = [q for q in names if grp[q] != i]; T = template(tr_)
            mu = np.vstack([S[q]["Yf"][S[q]["ev"]][::3] for q in tr_]).mean(0)
            for s in names:
                if grp[s] != i: continue
                d = S[s]; n = len(d["dep"]); dep = np.nan_to_num(d["depc"])
                rows["mean map"].append(score(s, np.broadcast_to(mu, d["Y"].shape), d["ev"]))
                rows["template, true position+depth"].append(score(s, draw(T, np.full(n, d["uv"][0]), np.full(n, d["uv"][1]), dep), d["ev"]))
                same = [q for q in tr_ if ind[q] == ind[s]]
                if same:
                    rows["template of the same indenter, true position+depth"].append(
                        score(s, draw(template(same), np.full(n, d["uv"][0]), np.full(n, d["uv"][1]), dep), d["ev"]))
        res[test] = {k: {m: float(np.nanmean([r[m] for r in v])) for m in v[0]} for k, v in rows.items() if v}
    return res

if __name__ == "__main__":
    t0 = time.time(); M = ("measured_dent", "written", "joined", "depth", "force", "dep_err", "pos_err", "pos_err_session")
    R = {}
    if "--reference" in sys.argv:
        R["reference"] = reference()
        print("\n== reference (mm): no tactile, and the template fed the true position and depth ==")
        for test, r in R["reference"].items():
            for k, v in r.items(): print(f"{test:12s} {k:52s} " + "  ".join(f"{m} {v[m]:.2f}" for m in M[:4]))
    print(f"  {time.time()-t0:.0f}s", flush=True)
    cfgs = ["base", "T", "A", "TA", "P", "PT", "PA", "PTA"]
    for cfg in cfgs:
        if ONLY and cfg not in ONLY: continue
        new = run(cfg); R.update(new)
        for c, rr in new.items():
            for test, r in rr.items():
                print(f"{c:7s} {test:12s} " + "  ".join(f"{m} {r[m]:.2f}" for m in M if m in r), flush=True)
        print(f"  {time.time()-t0:.0f}s", flush=True)
        json.dump(R, open(f"{WORK}/improve_results{'_' + '_'.join(ONLY) if ONLY else ''}.json", "w"), indent=1)
    print("done")
