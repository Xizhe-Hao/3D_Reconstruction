"""Does the stiffness computed from the tactile predictions (predicted force / predicted indentation) tell the sponges apart?

For every session the force and the indentation depth are predicted from the film by models that never saw that session
(or its indenter / its position / its sponge), with two feature sets:
  pads   every pad by name + history        (can also learn how the film was taped on each sponge)
  free   sorted pads, sums, counts + history (no pad identity: only size, spread and timing of the response)
Stiffness of a hold = median over its frames of force / depth; of a session = median over its holds (depth > 8 mm).

  python -I stiffness_id.py --pred <predictions.npz> --work <out dir>
writes stiffness_id.csv, stiffness_id.json, stiffness_id.png
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import improve as I
S, names, WORK = I.S, I.names, I.WORK

def free(R, pid):
    r = R / 100.0; c = np.clip(r, 0, None); srt = -np.sort(-r, 1); tot = c.sum(1)
    X = np.hstack([srt[:, :6], tot[:, None], (c ** 2).sum(1, keepdims=True), (c > 1).sum(1, keepdims=True), (c > 0.5).sum(1, keepdims=True), srt[:, :2].sum(1, keepdims=True)])
    lag = lambda a, k: np.vstack([a[:1].repeat(k, 0), a[:-k]])
    ema = lambda a, al: np.array(list(itertools.accumulate(a, lambda m, x: m + al * (x - m))))
    out = [X] + [X - lag(X, k) for k in (1, 3, 9, 18, 36)] + [X - ema(X, al) for al in (0.3, 0.05)]
    seg = np.cumsum(np.r_[True, pid[1:] != pid[:-1]]); rm = np.zeros_like(X)
    for k in np.unique(seg): m = seg == k; rm[m] = np.maximum.accumulate(X[m], 0)
    since = np.zeros(len(r))
    for i in range(1, len(r)): since[i] = since[i - 1] + 1 / 6 if tot[i] > 0.5 else 0.0
    return np.hstack(out + [rm, X / np.maximum(rm, 0.3), since[:, None]]).astype(np.float32)
X = {"pads": {s: I.X_of(s, True) for s in names}, "free": {s: free(S[s]["Rall"], S[s]["pid_all"])[S[s]["fr"]] for s in names}}
gb = lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=4, l2_regularization=1.0, random_state=0)
ind = {s: s.split("_")[1] for s in names}; spg = {s: s[0] for s in names}; pos = {s: s.split("_", 2)[2] for s in names}

def predict(kind, train, test):
    ms = [S[q]["lab"] & (np.arange(len(S[q]["lab"])) % 3 == 0) for q in train]
    Xt = np.vstack([X[kind][q][m] for q, m in zip(train, ms)]); F = np.hstack([S[q]["F"][m] for q, m in zip(train, ms)]); D = np.hstack([S[q]["depc"][m] for q, m in zip(train, ms)])
    ok = np.isfinite(F); mF, mD = gb().fit(Xt[ok], F[ok]), gb().fit(Xt, D)
    return {s: (mF.predict(X[kind][s]), np.clip(mD.predict(X[kind][s]), 0, None)) for s in test}

def holds(s, F, D):                                 # per hold: stiffness from (F, D), frames with true depth > 8 mm
    d = S[s]; m = d["hold"] & d["lab"] & (d["dep"] > 8) & np.isfinite(d["F"]); out = []
    for k in np.unique(d["pid"][m]):
        j = m & (d["pid"] == k)
        if j.sum() >= 12: out.append(float(np.median(np.clip(F[j], 0, None) / np.maximum(D[j], 1.0))))
    return out

PROT = {"new session": [[s] for s in names],
        "new indenter (held out on both sponges)": [[s for s in names if ind[s] == i] for i in sorted(set(ind.values()))],
        "A1, new position (held out on both sponges)": [[s for s in names if ind[s] == "A1" and pos[s] == p_] for p_ in sorted({pos[s] for s in names if ind[s] == "A1"})],
        "new sponge (trained on the other sponge only)": [[s for s in names if spg[s] == b] for b in "AB"]}
rows = []
true = {s: holds(s, S[s]["F"], S[s]["depc"]) for s in names}
for kind in X:
    for pn, folds in PROT.items():
        for te in folds:
            tr = [q for q in names if q not in te] if "sponge" not in pn else [q for q in names if spg[q] != spg[te[0]]]
            pr = predict(kind, tr, te)
            for s in te:
                d = S[s]; ev = d["ev"]; h = holds(s, *pr[s]); okF = ev & np.isfinite(d["F"])
                rows.append(dict(features=kind, protocol=pn, session=s, sponge=spg[s], indenter=ind[s], k_true=float(np.median(true[s])), k_pred=float(np.median(h)),
                                 holds_true=true[s], holds_pred=h, force_err=float(np.mean(np.abs(pr[s][0] - d["F"])[okF])), depth_err=float(np.mean(np.abs(pr[s][1] - d["depc"])[ev]))))
        print("done", kind, pn, flush=True)
T = pd.DataFrame(rows)

def auc(v, y):                                      # probability that a sponge-A value is larger than a sponge-B value
    a, b = np.asarray(v)[y == "A"], np.asarray(v)[y == "B"]
    return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))
def acc(v, y, base):                                # threshold: half-way between the sponge medians of the true stiffness; `base` rescales per indenter
    thr = 0.5 * (np.median(base[y == "A"]) + np.median(base[y == "B"])); return float((((np.asarray(v) > thr) == (y == "A"))).mean()), float(thr)
res = {}; print("\n== sessions told apart by stiffness (A stiffer than B) ==")
print(f"{'features':6s} {'protocol':46s} {'n':>3s} {'acc':>5s} {'AUC':>5s} {'acc, indenter known':>20s} {'per hold acc':>13s} {'r within sponge':>16s} {'force err':>10s} {'depth err':>10s}")
for (kind, pn), g in T.groupby(["features", "protocol"], sort=False):
    y = g.sponge.values; a, thr = acc(g.k_pred.values, y, g.k_true.values)
    norm = g.groupby("indenter").k_true.transform("mean").values                      # typical stiffness of that indenter (both sponges)
    an, _ = acc(g.k_pred.values / norm, y, g.k_true.values / norm)
    hv = np.hstack(g.holds_pred.values); hy = np.hstack([[sp] * len(h) for sp, h in zip(g.sponge, g.holds_pred)]); ah = float(((hv > thr) == (hy == "A")).mean())
    rw = float(np.mean([np.corrcoef(q.k_pred, q.k_true)[0, 1] for _, q in g.groupby("sponge")]))
    res[f"{kind} | {pn}"] = dict(sessions=len(g), accuracy=a, auc=auc(g.k_pred.values, y), accuracy_indenter_known=an, per_hold_accuracy=ah, threshold=thr, r_within_sponge=rw,
                                 k_pred_A=float(g.k_pred[y == "A"].median()), k_pred_B=float(g.k_pred[y == "B"].median()), force_err=float(g.force_err.mean()), depth_err=float(g.depth_err.mean()))
    print(f"{kind:6s} {pn:46s} {len(g):3d} {a:5.2f} {auc(g.k_pred.values, y):5.2f} {an:20.2f} {ah:13.2f} {rw:16.2f} {g.force_err.mean():10.2f} {g.depth_err.mean():10.2f}")
g = T[(T.features == "pads") & (T.protocol == "new session")]; y = g.sponge.values; norm = g.groupby("indenter").k_true.transform("mean").values
res["true stiffness (Mark-10 force / crosshead depth)"] = dict(sessions=len(g), accuracy=acc(g.k_true.values, y, g.k_true.values)[0], auc=auc(g.k_true.values, y),
    accuracy_indenter_known=acc(g.k_true.values / norm, y, g.k_true.values / norm)[0], k_A=float(g.k_true[y == "A"].median()), k_B=float(g.k_true[y == "B"].median()))
r = res["true stiffness (Mark-10 force / crosshead depth)"]
print(f"{'truth':6s} {'Mark-10 force / crosshead depth':46s} {len(g):3d} {r['accuracy']:5.2f} {r['auc']:5.2f} {r['accuracy_indenter_known']:20.2f}   median A {r['k_A']:.2f}, B {r['k_B']:.2f} N/mm")
T.drop(columns=["holds_true", "holds_pred"]).to_csv(f"{WORK}/stiffness_id.csv", index=False); json.dump(res, open(f"{WORK}/stiffness_id.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 4, figsize=(17, 8.4), sharex=True, sharey=True)
for i, kind in enumerate(X):
    for j, pn in enumerate(PROT):
        g = T[(T.features == kind) & (T.protocol == pn)]; a = ax[i][j]; k = f"{kind} | {pn}"
        for sp, col in (("A", "#c4612d"), ("B", "#2a6f97")):
            q = g[g.sponge == sp]; a.scatter(q.k_true, q.k_pred, s=34, color=col, alpha=0.85, label=f"sponge {sp}", edgecolor="white", linewidth=0.6)
        a.plot([0.4, 1.6], [0.4, 1.6], color="#bbbbbb", lw=1); a.axhline(res[k]["threshold"], color="#888888", lw=0.8, ls="--")
        a.set_title(f"{'every pad by name' if kind == 'pads' else 'no pad identity'} · {pn}\nsessions right {res[k]['accuracy']:.0%}, AUC {res[k]['auc']:.2f}", fontsize=8.5, loc="left")
        a.grid(color="#e4e4e4"); a.set_xlim(0.4, 1.6); a.set_ylim(0.4, 1.6)
        if i == 1: a.set_xlabel("true stiffness (N/mm)")
        if j == 0: a.set_ylabel("stiffness from the tactile predictions (N/mm)")
ax[0][0].legend(frameon=False, fontsize=8)
fig.suptitle("One dot per session. Dashed line: threshold half-way between the two sponges' true stiffness. A dot is right if sponge A lies above it and sponge B below.", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{WORK}/stiffness_id.png", dpi=110); print("wrote", WORK)
