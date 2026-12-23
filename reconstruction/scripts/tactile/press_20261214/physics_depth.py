"""Does a material model help the depth estimate?  (press_20261214)

The film measures force better than depth. Here the depth is computed from the force with a viscoelastic contact model
of the kind used in tactile4/foam/physics.py (branch foam-web-04):
    F = k0 d + k3 d^3 + kv (d - q),   q relaxing towards d with time constant tau
fitted per sponge and indenter on the training sessions (Mark-10 load, crosshead depth), then solved for d(t) given F(t).
Compared, on sessions left out of training (10 groups):
  direct          depth regressed straight from the film (what the page uses)
  physics(true F) the model driven by the Mark-10 load: what the model itself can do
  physics(film F) the model driven by the force predicted from the film
  mean of both    average of direct and physics(film F)

  python -I physics_depth.py --pred <predictions.npz> --work <out dir>
"""
import os, sys, json
import numpy as np
from scipy.optimize import nnls
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import improve as I
S, names = I.S, I.names
ind = {s: s.split("_")[1] for s in names}
T = {s: I.p[s + "|t"][S[s]["fr"]] for s in names}
TAUS = np.geomspace(0.6, 60, 14)

def basis(t, d, tau):
    q = np.zeros(len(t)); st = 0.0
    for i in range(1, len(t)):
        a = np.exp(-max(t[i] - t[i - 1], 0) / tau); st = a * st + (1 - a) * d[i]; q[i] = st
    return np.column_stack([d, d ** 3, d - q])

def fit_model(sessions):
    best = None
    for tau in TAUS:
        X, y = [], []
        for s in sessions:
            d = np.nan_to_num(S[s]["depc"]); F = S[s]["F"]; m = S[s]["lab"] & np.isfinite(F) & (d > 0.5)
            X.append(basis(T[s], d, tau)[m]); y.append(np.clip(F[m], 0, None))
        X, y = np.vstack(X), np.hstack(y); sc = np.linalg.norm(X, axis=0).clip(min=1e-9); k, loss = nnls(X / sc, y)
        if best is None or loss < best[0]: best = (loss, k / sc, tau)
    return best[1], best[2]

def solve(t, F, k, tau):                             # causal: depth at each frame from the force so far
    q = 0.0; out = np.zeros(len(t))
    for i in range(len(t)):
        a = np.exp(-max(t[i] - t[i - 1], 0) / tau) if i else 1.0; f = max(F[i], 0.0) if np.isfinite(F[i]) else 0.0
        lo, hi = 0.0, 40.0
        for _ in range(18):
            d = (lo + hi) / 2
            if k[0] * d + k[1] * d ** 3 + k[2] * (d - a * q) * 1.0 < f: lo = d
            else: hi = d
        d = (lo + hi) / 2; q = a * q + (1 - a) * d; out[i] = d
    return out

if __name__ == "__main__":
    rows = {}; params = {}
    for kf in range(10):
        te = names[kf::10]; tr = [q for q in names if q not in te]; ms = I.train_rows(tr, None, 3)
        Xt = np.vstack([I.X_of(q, True, *f)[m] for f in I.FLIPS for q, m in zip(tr, ms)]); rep = lambda key: np.hstack([S[q][key][m] for q, m in zip(tr, ms)] * 4)
        F = rep("F"); dep = rep("depc"); ok = np.isfinite(F); mF, mD = I.gbd().fit(Xt[ok], F[ok]), I.gbd().fit(Xt, dep)
        for s in te:
            same = [q for q in tr if ind[q] == ind[s] and q[0] == s[0]]; level = "same sponge and indenter"
            if not same: same = [q for q in tr if q[0] == s[0]]; level = "same sponge, all indenters"
            k, tau = fit_model(same); params[s] = dict(k=k.tolist(), tau=float(tau), from_=level, sessions=len(same))
            X = I.X_of(s, True); Fp = mF.predict(X); dd = np.clip(mD.predict(X), 0, None); d = S[s]; ev = d["ev"]; okF = ev & np.isfinite(d["F"])
            dt = solve(T[s], d["F"], k, tau); dp = solve(T[s], Fp, k, tau); e = lambda a: float(np.nanmean(np.abs(a - d["depc"])[ev]))
            rows[s] = dict(direct=e(dd), physics_true_force=e(dt), physics_film_force=e(dp), mean_of_both=e((dd + dp) / 2), force=float(np.mean(np.abs(Fp - d["F"])[okF])),
                           hold_direct=float(np.nanmean(np.abs(dd - d["depc"])[ev & d["hold"]])), hold_physics_film=float(np.nanmean(np.abs(dp - d["depc"])[ev & d["hold"]])), level=level)
        print("fold", kf, flush=True)
    keys = ("force", "direct", "physics_true_force", "physics_film_force", "mean_of_both", "hold_direct", "hold_physics_film")
    mean = {k: float(np.mean([rows[s][k] for s in names])) for k in keys}
    print("\n== depth error (mm), frames inside a press, mean over 60 sessions =="); [print(f"  {k:22s} {v:.2f}") for k, v in mean.items()]
    for b in "AB": print(f"  sponge {b}: " + "  ".join(f"{k} {np.mean([rows[s][k] for s in names if s[0] == b]):.2f}" for k in keys[1:5]))
    print("  fitted from:", {l: sum(rows[s]["level"] == l for s in names) for l in set(r["level"] for r in rows.values())})
    print("  median parameters per sponge (k0 N/mm, k3, kv N/mm, tau s):", {b: np.round(np.median([params[s]["k"] + [params[s]["tau"]] for s in names if s[0] == b], 0), 3).tolist() for b in "AB"})
    json.dump(dict(mean=mean, sessions=rows, params=params), open(f"{I.WORK}/physics_depth.json", "w"), indent=1)
