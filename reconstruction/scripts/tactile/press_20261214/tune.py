"""Quick comparison of ways to estimate force, indentation depth and indenter centre better (press_20261214).
New-session test in 10 groups of sessions (faster than one session at a time). History features + flips throughout.

  python -I tune.py --pred <predictions.npz> --work <out dir> --readme <dataset README.md>
"""
import os, sys, re, json, time
import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import improve as I
S, names = I.S, I.names
README = sys.argv[sys.argv.index("--readme") + 1]

# ---- pad centres in the sponge frame: nominal film coordinates -> (u, v) by a robust affine fit per sponge
nom = {}
for l in open(README):
    m = re.match(r"\| `([AB]_[^`]+)` \| (\w) \| (\w+) \| (\S+) \| ([-\d.]+), ([-\d.]+) \|", l)
    if m: nom[m.group(1)] = (float(m.group(5)), float(m.group(6)))
AFF = {}
for b in "AB":
    q = [s for s in names if s[0] == b and s in nom]; A = np.c_[np.array([nom[s] for s in q]), np.ones(len(q))]; U = np.array([S[s]["uv"] for s in q]); w = np.ones(len(q))
    for _ in range(8):
        C = np.linalg.lstsq(A * w[:, None], U * w[:, None], rcond=None)[0]; w = 1 / np.maximum(np.hypot(*(A @ C - U).T), 2.0)
    AFF[b] = C
PADN = np.array([[(c - 1.5) * 21.5, (r - 1.5) * 21.5, 1.0] for r in range(4) for c in range(4)])       # r1c1 .. r4c4
PADUV = {b: PADN @ AFF[b] for b in "AB"}
print("film centre in the sponge frame:", {b: AFF[b][2].round(1).tolist() for b in "AB"})

def gains():
    """Relative sensitivity of every pad, per sponge (the film was taped once on each): the response of a pad is
    modelled as gain x h(distance of the indenter from the pad, load), h shared by all pads of both sponges."""
    rows = []
    for s in names:
        d = S[s]; m = d["hold"] & d["lab"] & np.isfinite(d["F"]); m[np.flatnonzero(m)[::1]] = True
        R = np.clip(np.nan_to_num(d["Rall"][d["fr"]][m]), 0, None); dist = np.hypot(PADUV[s[0]][:, 0] - d["uv"][0], PADUV[s[0]][:, 1] - d["uv"][1])
        for p_ in range(16): rows.append(np.c_[np.full(m.sum(), dist[p_]), d["F"][m], R[:, p_], np.full(m.sum(), p_ + 16 * (s[0] == "B"))][::4])
    T = np.vstack(rows); g = np.ones(32)
    for _ in range(4):
        h = HGB(max_iter=120, max_depth=3, learning_rate=0.1).fit(T[:, :2], T[:, 2] / g[T[:, 3].astype(int)]).predict(T[:, :2])
        ok = h > 40
        for k in range(32):
            j = ok & (T[:, 3] == k)
            if j.sum() > 30: g[k] = np.median(T[j, 2] / h[j])
        g[:16] /= np.median(g[:16]); g[16:] /= np.median(g[16:])
        g = np.clip(g, 0.25, 4.0)
    return np.clip(g, 0.25, 4.0)

def run(tag, deep=False):
    I.FE.clear(); t0 = time.time(); out = {}
    hgb = (lambda: HGB(max_iter=400, learning_rate=0.05, max_depth=6, l2_regularization=1.0, min_samples_leaf=40, random_state=0)) if deep else I.gb
    for k in range(10):
        te = names[k::10]; tr = [q for q in names if q not in te]; ms = I.train_rows(tr, None, 3)
        Xt = np.vstack([I.X_of(q, True, *f)[m] for f in I.FLIPS for q, m in zip(tr, ms)]); rep = lambda key: np.hstack([S[q][key][m] for q, m in zip(tr, ms)] * 4)
        F = rep("F"); dep = rep("depc"); okF = np.isfinite(F); con = dep > 1.0
        U = np.hstack([np.full(m.sum(), I.flipuv(S[q]["uv"], *f)[0]) for f in I.FLIPS for q, m in zip(tr, ms)]); V = np.hstack([np.full(m.sum(), I.flipuv(S[q]["uv"], *f)[1]) for f in I.FLIPS for q, m in zip(tr, ms)])
        mF, mD, mU, mV = hgb().fit(Xt[okF], F[okF]), hgb().fit(Xt, dep), I.gb().fit(Xt[con], U[con]), I.gb().fit(Xt[con], V[con])
        for s in te: X = I.X_of(s, True); out[s] = dict(F=mF.predict(X), dep=np.clip(mD.predict(X), 0, None), u=mU.predict(X), v=mV.predict(X))
    res = {}
    for sm in (0, 5, 9, 15):                                     # trailing median over the last sm frames (causal)
        e = []
        for s in names:
            d = S[s]; o = out[s]; ev = d["ev"]; okF = ev & np.isfinite(d["F"]); con = ev & (d["dep"] > 1)
            f_ = (lambda a: a) if not sm else (lambda a: np.array([np.median(a[max(0, i - sm + 1):i + 1]) for i in range(len(a))]))
            dp, Fp, u, v = f_(o["dep"]), f_(o["F"]), f_(o["u"]), f_(o["v"]); dist = np.hypot(u - d["uv"][0], v - d["uv"][1])[con]
            e.append([np.mean(np.abs(Fp - d["F"])[okF]), np.nanmean(np.abs(dp - d["depc"])[ev]), dist.mean(), (dist < 10).mean()])
        res[f"median{sm}"] = np.mean(e, 0).round(3).tolist()
        print(f"{tag:26s} trailing median {sm:2d} frames: force {res[f'median{sm}'][0]:.2f} N  depth {res[f'median{sm}'][1]:.2f} mm  centre {res[f'median{sm}'][2]:.2f} mm  within 10 mm {res[f'median{sm}'][3]:.1%}   ({time.time()-t0:.0f}s)", flush=True)
    return res

if __name__ == "__main__":
    I.FILM = tuple(float(x) for x in np.mean([AFF[b][2] for b in "AB"], 0)); print("film centre used for the flips:", np.round(I.FILM, 1))
    R = {}; tag = I.LABELS
    if "--base" in sys.argv: R[tag] = run(tag)
    if "--gains" not in sys.argv: sys.exit()
    g = gains(); print("pad gains A:", g[:16].round(2).tolist()); print("pad gains B:", g[16:].round(2).tolist())
    raw = {s: S[s]["Rall"] for s in names}
    for s in names: S[s]["Rall"] = raw[s] / g[16 * (s[0] == "B"):16 * (s[0] == "B") + 16]
    R["pad gains equalised"] = run("pad gains equalised")
    for s in names: S[s]["Rall"] = raw[s]
    json.dump(dict(results=R, gains=g.tolist(), film={b: AFF[b].tolist() for b in "AB"}), open(f"{I.WORK}/tune_results.json", "w"), indent=1)
