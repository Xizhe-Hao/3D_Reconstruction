"""Tactile -> deformation under three conditions, as on the replay page (press_20261214).

Pipeline (the best of improve.py): history features + flips; the film predicts force, indentation depth and the
indenter centre; the map is drawn from a template (mean deformation round the indenter as a function of depth).
  known   indenter and position given: template of that indenter, true centre, predicted depth
  posed   indenter given, position predicted: template of that indenter, predicted centre and depth
  blind   nothing given: the indenter is classified from the film (11 classes); the template is the mix of the
          indenters' templates weighted by the class probabilities of the session; predicted centre and depth
Protocols: new session, new indenter (no template of that indenter exists: known/posed are empty), new sponge.

  python -I conditions.py --pred <predictions.npz> --work <out dir>     -> conditions_results.json
"""
import os, sys, json, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import improve as I
S, names = I.S, I.names
ind = {s: s.split("_")[1] for s in names}; spg = {s: s[0] for s in names}
CONDS = ("known", "posed", "blind")

def fold(train, tests):
    """Fit on `train`, return {session: dict(F, dep, u, v, cls, proba, maps{cond: map or None}, generic)}."""
    f = I.fit("PTA", train); out = {}
    ms = [S[q]["lab"] & (S[q]["dep"] > 1) & (np.arange(len(S[q]["lab"])) % 6 == 0) for q in train]
    Xc = np.vstack([I.X_of(q, True)[m] for q, m in zip(train, ms)]); yc = np.hstack([[ind[q]] * int(m.sum()) for q, m in zip(train, ms)])
    clf = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_depth=4, random_state=0).fit(Xc, yc)
    Ti = {i: I.template([q for q in train if ind[q] == i]) for i in clf.classes_}
    for s in tests:
        d = S[s]; p = f(s); n = len(d["dep"]); con = p["dep"] > 1
        pr = clf.predict_proba(I.X_of(s, True)); cls = clf.classes_[pr.argmax(1)]
        w = pr[con].mean(0) if con.sum() > 10 else pr.mean(0)                       # the indenter does not change within a session
        Tmix = sum(wi * Ti[i] for wi, i in zip(w, clf.classes_))
        Ts = Ti.get(ind[s]); tu, tv = np.full(n, d["uv"][0]), np.full(n, d["uv"][1])
        maps = dict(known=I.draw(Ts, tu, tv, p["dep"]) if Ts is not None else None, posed=I.draw(Ts, p["u"], p["v"], p["dep"]) if Ts is not None else None,
                    blind=I.draw(Tmix, p["u"], p["v"], p["dep"]))
        out[s] = dict(F=p["F"], dep=p["dep"], u=p["u"], v=p["v"], cls=cls, weights=dict(zip(clf.classes_, w.tolist())), maps=maps, generic=p["map"])
        out[s]["templates"] = dict(same=Ts, mix=Tmix)                              # kept so the maps can be redrawn with another depth
    return out

lo3 = lambda M: np.nanpercentile(M, 3, axis=1)
def score(s, Pm, sel):
    d = S[s]; Y = d["Y"][sel]; sr = d["src"][sel]; E = np.abs(Pm[sel] - Y); me = lambda m: float(np.nanmean(E[m])) if m.any() else np.nan
    hard = (sr == 1) | (sr == 2)
    return dict(under=me(sr == 2), dent=me((sr == 1) & (Y < -2)), outer=me((sr == 1) & (Y >= -2)), band=me(sr == 3), all=me(sr != 0),
                depth3=float(np.nanmean(np.abs(lo3(np.where(hard, Pm[sel], np.nan)) - lo3(np.where(hard, Y, np.nan))))))

def session_scores(s, o):
    d = S[s]; ev = d["ev"]; con = ev & (d["dep"] > 1); okF = ev & np.isfinite(d["F"])
    dist = np.hypot(o["u"] - d["uv"][0], o["v"] - d["uv"][1])[con]
    r = dict(force=float(np.mean(np.abs(o["F"] - d["F"])[okF])), dep_err=float(np.nanmean(np.abs(o["dep"] - d["depc"])[ev])),
             centre=float(dist.mean()), within10=float((dist < 10).mean()), cls_frames=float((o["cls"][con] == ind[s]).mean()),
             cls_session=float(max(o["weights"], key=o["weights"].get) == ind[s]), generic=score(s, o["generic"], ev))
    for c in CONDS: r[c] = score(s, o["maps"][c], ev) if o["maps"][c] is not None else None
    return r

if __name__ == "__main__":
    t0 = time.time(); R = {}
    PROT = {"newsession": [[s] for s in names], "newindenter": [[s for s in names if ind[s] == i] for i in sorted(set(ind.values()))],
            "newsponge": [[s for s in names if spg[s] == b] for b in "AB"]}
    for pn, folds in PROT.items():
        per = {}
        for te in folds:
            tr = [q for q in names if q not in te] if pn != "newsponge" else [q for q in names if spg[q] != spg[te[0]]]
            for s, o in fold(tr, te).items(): per[s] = session_scores(s, o)
        mean = lambda f: float(np.nanmean([f(per[s]) for s in names if f(per[s]) is not None]))
        agg = {k: mean(lambda r, k=k: r[k]) for k in ("force", "dep_err", "centre", "within10", "cls_frames", "cls_session")}
        for c in CONDS + ("generic",):
            agg[c] = None if any(per[s][c] is None for s in names) else {m: mean(lambda r, c=c, m=m: r[c][m]) for m in ("under", "dent", "outer", "band", "all", "depth3")}
        R[pn] = dict(mean=agg, sessions=per)
        print(f"\n== {pn} ({time.time()-t0:.0f}s): force {agg['force']:.2f} N, depth {agg['dep_err']:.2f} mm, centre {agg['centre']:.2f} mm, within 10 mm {agg['within10']:.1%}, "
              f"indenter right {agg['cls_frames']:.1%} of frames, {agg['cls_session']:.1%} of sessions")
        for c in CONDS + ("generic",):
            if agg[c]: print(f"   {c:8s} " + "  ".join(f"{m} {v:.2f}" for m, v in agg[c].items()), flush=True)
        json.dump(R, open(f"{I.WORK}/conditions_results.json", "w"), indent=1)
    print("done")
