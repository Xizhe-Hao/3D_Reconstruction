"""Deformation when the press force is known (press_20261214).

On this rig the indenter hangs on the Mark-10, so the force can be read directly instead of being estimated from the film.
The depth then comes from the viscoelastic contact model of physics_depth.py (fitted on the training sessions of the same
sponge and indenter) driven by that force; the film still gives the indenter centre and, in the blind condition, its type.
Same three conditions and scores as conditions.py; new-session test in 10 groups of sessions, with the film-only result of
the same folds next to it.

  python -I force_known.py --pred <predictions.npz> --work <out dir>     -> force_known.json
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import improve as I, conditions as C, physics_depth as P
S, names = I.S, I.names
res = {}; t0 = time.time()
for kf in range(10):
    te = names[kf::10]; tr = [q for q in names if q not in te]
    for s, o in C.fold(tr, te).items():
        d = S[s]; ev = d["ev"]; n = len(d["dep"]); same = [q for q in tr if C.ind[q] == C.ind[s] and q[0] == s[0]] or [q for q in tr if q[0] == s[0]]
        k, tau = P.fit_model(same); dph = P.solve(P.T[s], d["F"], k, tau)
        Ts, Tm = o["templates"]["same"], o["templates"]["mix"]; tu, tv = np.full(n, d["uv"][0]), np.full(n, d["uv"][1])
        r = dict(film={c: C.score(s, o["maps"][c], ev) for c in C.CONDS}, force={}, dep_film=float(np.nanmean(np.abs(o["dep"] - d["depc"])[ev])), dep_force=float(np.nanmean(np.abs(dph - d["depc"])[ev])))
        r["force"]["known"] = C.score(s, I.draw(Ts, tu, tv, dph), ev); r["force"]["posed"] = C.score(s, I.draw(Ts, o["u"], o["v"], dph), ev); r["force"]["blind"] = C.score(s, I.draw(Tm, o["u"], o["v"], dph), ev)
        con = ev & (d["dep"] > 1); r["centre"] = float(np.hypot(o["u"] - d["uv"][0], o["v"] - d["uv"][1])[con].mean()); res[s] = r
    print(f"fold {kf} ({time.time()-t0:.0f}s)", flush=True)
    M = ("under", "dent", "outer", "band", "all"); done = list(res)
    mean = dict(sessions=len(done), dep_film=float(np.mean([res[s]["dep_film"] for s in done])), dep_force=float(np.mean([res[s]["dep_force"] for s in done])), centre=float(np.mean([res[s]["centre"] for s in done])),
                **{src: {c: {m: float(np.nanmean([res[s][src][c][m] for s in done])) for m in M} for c in C.CONDS} for src in ("film", "force")})
    json.dump(dict(mean=mean, sessions=res), open(f"{I.WORK}/force_known.json", "w"), indent=1)
print(f"\\ndepth error: film {mean['dep_film']:.2f} mm, force + material model {mean['dep_force']:.2f} mm; centre {mean['centre']:.2f} mm")
for src in ("film", "force"):
    for c in C.CONDS: print(f"{src:6s} {c:6s} " + "  ".join(f"{m} {mean[src][c][m]:.2f}" for m in M))
