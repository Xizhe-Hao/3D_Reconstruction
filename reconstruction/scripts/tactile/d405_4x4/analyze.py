"""Force / indentation prediction from the 4x4 tactile frame: same position vs unseen position."""
import json, warnings, numpy as np, lib44 as L
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
D = {}
for s in L.SESSIONS:
    d, R, base = L.load_session(s)
    t = d.time_s.values; F = d.load_N.values; tr = d.travel_mm.values; sink = d.sink_mm.values
    lab = np.isfinite(F)
    if not lab.any(): print(s, "no labels, skipped"); continue
    # presses: runs with travel > 2 mm; contact travel = travel where load first exceeds 0.3 N on slow ramp/any loading
    inp = np.nan_to_num(tr) > 2.0
    pid = np.zeros(len(d), int); k = 0
    for i in range(len(d)):
        if inp[i] and not inp[i - 1]: k += 1
        pid[i] = k if inp[i] else 0
    seg = np.zeros(len(d), int)                         # segment = press plus the gap before it
    starts = [np.flatnonzero(pid == p)[0] for p in range(1, k + 1)]; ends = [np.flatnonzero(pid == p)[-1] for p in range(1, k + 1)]
    cuts = [0] + [(ends[j] + starts[j + 1]) // 2 for j in range(k - 1)] + [len(d)]
    for j in range(k): seg[cuts[j]:cuts[j + 1]] = j + 1
    D[s] = dict(t=t, F=F, tr=tr, sink=sink, R=R, lab=lab, pid=pid, seg=seg, n=k)
    print(f"{s}: presses {k}, frames per press {[int((pid==p).sum()) for p in range(1,k+1)]}")
# contact travel: travel at which load crosses 0.5 N while loading, median over presses and sessions
ct = []
for s, d in D.items():
    for p in range(1, d["n"] + 1):
        i = np.flatnonzero((d["pid"] == p) & (d["F"] > 0.5))
        if len(i): ct.append(d["tr"][i[0]])
print("travel at first 0.5 N per press: median %.1f, range %.1f-%.1f" % (np.median(ct), min(ct), max(ct)))

def feats(R, kind):
    r = R / 100.0
    def hist(x): return np.hstack([x, x - np.roll(x, 3, 0), x - np.roll(x, 9, 0)])
    if kind == "pads": X = np.hstack([r, r ** 2, r.sum(1, keepdims=True)])
    else:                                               # position-free: sorted responses and summaries
        srt = -np.sort(-r, 1); c = np.clip(r, 0, None)
        X = np.hstack([srt[:, :6], c.sum(1, keepdims=True), (c ** 2).sum(1, keepdims=True), (c > 1).sum(1, keepdims=True), (c > 0.5).sum(1, keepdims=True), srt[:, :2].sum(1, keepdims=True)])
    return hist(X)
gbm = lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=4, l2_regularization=1.0)
names = list(D); res = {}; pred = {s: {} for s in names}
for target in ("F", "sink"):
    for kind in ("pads", "free"):
        X = {s: feats(D[s]["R"], kind) for s in names}
        # A: unseen position (leave one session out)
        for s in names:
            tr_ = [q for q in names if q != s]
            Xa = np.vstack([X[q][D[q]["lab"]] for q in tr_]); ya = np.hstack([D[q][target][D[q]["lab"]] for q in tr_])
            pred[s][f"{target}_{kind}_new"] = gbm().fit(Xa, ya).predict(X[s])
        # B: same position (leave one press out inside the session, other sessions also in training)
        for s in names:
            p = np.full(len(D[s]["t"]), np.nan); others = [q for q in names if q != s]
            Xo = np.vstack([X[q][D[q]["lab"]] for q in others]); yo = np.hstack([D[q][target][D[q]["lab"]] for q in others])
            for g in range(1, D[s]["n"] + 1):
                m = D[s]["lab"] & (D[s]["seg"] != g)
                p[D[s]["seg"] == g] = gbm().fit(np.vstack([Xo, X[s][m]]), np.hstack([yo, D[s][target][m]])).predict(X[s][D[s]["seg"] == g])
            pred[s][f"{target}_{kind}_same"] = p
        # C: this session only (leave one press out)
        for s in names:
            p = np.full(len(D[s]["t"]), np.nan)
            for g in range(1, D[s]["n"] + 1):
                m = D[s]["lab"] & (D[s]["seg"] != g); p[D[s]["seg"] == g] = gbm().fit(X[s][m], D[s][target][m]).predict(X[s][D[s]["seg"] == g])
            pred[s][f"{target}_{kind}_own"] = p
print("\nMAE on frames inside a press (force N | sink mm). baseline = predict the mean")
print(f"{'session':32s}" + "".join(f"{k:>12s}" for k in ("pads_new", "free_new", "pads_same", "free_same", "pads_own", "free_own", "baseline")))
for target in ("F", "sink"):
    tot = {}
    for s in names:
        m = D[s]["lab"] & (D[s]["pid"] > 0); y = D[s][target]; row = []
        for k in ("pads_new", "free_new", "pads_same", "free_same", "pads_own", "free_own"):
            e = float(np.nanmean(np.abs(pred[s][f"{target}_{k}"][m] - y[m]))); row.append(e); tot.setdefault(k, []).append(e); res[f"{s}|{target}|{k}"] = round(e, 2)
        allm = np.hstack([D[q][target][D[q]["lab"] & (D[q]["pid"] > 0)] for q in names]); b = float(np.mean(np.abs(y[m] - allm.mean()))); tot.setdefault("b", []).append(b); res[f"{s}|{target}|baseline"] = round(b, 2)
        print(f"{target:5s}{s:27s}" + "".join(f"{v:12.2f}" for v in row + [b]))
    print(f"{target:5s}{'MEAN':27s}" + "".join(f"{np.mean(v):12.2f}" for v in tot.values()))
np.savez_compressed("analysis.npz", **{f"{s}|{k}": v for s in names for k, v in {**pred[s], **{a: D[s][a] for a in ("t", "F", "tr", "sink", "R", "pid", "seg")}}.items()})
json.dump(res, open("analysis.json", "w"), indent=0)
