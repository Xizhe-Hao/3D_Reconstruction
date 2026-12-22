"""Can a press tell sponge A from sponge B?  (press_20261214)

One sample per hold of the press program. Feature sets:
  static     size and spread of the pad response at the end of the hold (no pad identity)
  dynamic    + how the response relaxes during the hold, overshoots on the ramp and recovers after release
  +force     dynamic + the true load of the hold (Mark-10)      -> "pressed with a known force"
  +depth     dynamic + the true indentation (crosshead)         -> "pressed to a known depth"
  physics    true load and true indentation only, no sensor     -> what the material itself allows
Tests: A1 only with a position held out on both sponges; all sessions with one indenter held out; one session held out.

  python -I sponge_id.py --pred <predictions.npz> --work <out dir>     (needs deform_labels/ for the contact travel)
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
def arg(n, d=None): return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
WORK, PRED = arg("--work"), arg("--pred"); np.seterr(all="ignore")
p = np.load(PRED); names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{WORK}/deform_labels/*.npz"))
rows = []
for s in names:
    z = np.load(f"{WORK}/deform_labels/{s}.npz"); fr = z["frames"]
    R, t, F, tr, pid, hold = (p[f"{s}|{k}"] for k in ("R", "t", "F", "tr", "pid", "hold"))
    tc = float(np.nanmedian(tr[fr] - z["indentation"])); dep = tr - tc
    c = np.clip(R, 0, None); ts = c.sum(1); mx = c.max(1); srt = -np.sort(-c, 1)
    h = hold.astype(bool); lab = np.cumsum(h & ~np.r_[False, h[:-1]]) * h
    for k in range(1, int(lab.max()) + 1):
        i = np.flatnonzero(lab == k)
        if len(i) < 24: continue                                  # holds of 4 s or more
        a, b = i[:3], i[-3:]; e = np.flatnonzero(pid == pid[i[0]])[-1]; ramp = np.arange(max(0, i[0] - 18), i[0])
        m = lambda x, j: float(np.mean(x[j])); post = lambda d: float(np.mean(ts[min(len(ts) - 1, e + d):min(len(ts), e + d + 3)]))
        tt = np.log(np.arange(1, len(i) + 1) / 6.0); sl = np.polyfit(tt, np.log(np.maximum(ts[i], 1)), 1)[0]
        mid = i[len(i) // 2 - 1:len(i) // 2 + 2]
        rows.append(dict(session=s, sponge=s[0], indenter=s.split("_")[1], position=s.split("_", 2)[2], hold=k,
            ts_end=m(ts, b), mx_end=m(mx, b), second=m(srt[:, 1], b) / max(m(mx, b), 1), third=m(srt[:, 2], b) / max(m(mx, b), 1),
            spread=m(ts, b) / max(m(mx, b), 1), n50=m((c > 50).sum(1), b), n150=m((c > 150).sum(1), b),
            relax=m(ts, b) / max(m(ts, a), 1), relax_half=m(ts, mid) / max(m(ts, a), 1), relax_max=m(mx, b) / max(m(mx, a), 1), relax_slope=float(sl),
            spread_change=m(ts, b) / max(m(mx, b), 1) - m(ts, a) / max(m(mx, a), 1),
            overshoot=float(ts[ramp].max()) / max(m(ts, a), 1) if len(ramp) else 1.0, rise=float(np.max(np.diff(ts[np.r_[ramp, a]]))) / max(m(ts, a), 1),
            rec1=post(6) / max(m(ts, b), 1), rec3=post(18) / max(m(ts, b), 1),
            F=m(F, b), F_relax=m(F, b) / max(m(F, a), 0.1), dep=m(dep, b), stiff=m(F, b) / max(m(dep, b), 0.5)))
D = pd.DataFrame(rows); D.to_csv(f"{WORK}/sponge_id_holds.csv", index=False)
print(f"{len(D)} holds from {D.session.nunique()} sessions")
print("\n== medians per sponge (all holds) ==")
print(D.groupby("sponge")[["ts_end", "spread", "relax", "relax_slope", "overshoot", "rec1", "rec3", "F", "dep", "stiff", "F_relax"]].median().round(3).to_string())
print("\n== load (N) at the holds nearest 14 mm indentation, per indenter ==")
q = D[(D.dep > 12) & (D.dep < 16)]; print(q.groupby(["indenter", "sponge"]).F.median().unstack().round(1).to_string())

ST = ["ts_end", "mx_end", "second", "third", "spread", "n50", "n150"]; DY = ST + ["relax", "relax_half", "relax_max", "relax_slope", "spread_change", "overshoot", "rise", "rec1", "rec3"]
SETS = {"static (sensor)": ST, "dynamic (sensor)": DY, "dynamic + true force": DY + ["F"], "dynamic + true depth": DY + ["dep"],
        "physics only: true force + depth": ["F", "dep"]}
y = (D.sponge == "B").values.astype(int)
def run(cols, groups, sub):
    X = np.nan_to_num(D[cols].values.astype(float)); pr = np.full(len(D), np.nan)
    for g in sorted(set(groups[sub])):
        te = sub & (groups == g); trn = sub & (groups != g)
        if len(set(y[trn])) < 2: continue
        pr[te] = RandomForestClassifier(300, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(X[trn], y[trn]).predict_proba(X[te])[:, 1]
    ok = sub & np.isfinite(pr); per_hold = float(((pr[ok] > 0.5) == y[ok]).mean())
    ses = D[ok].assign(pr=pr[ok]).groupby("session").agg(pr=("pr", "mean"), y=("sponge", lambda v: int(v.iloc[0] == "B")))
    return per_hold, float(((ses.pr > 0.5) == ses.y).mean()), len(ses)
alls = np.ones(len(D), bool); a1 = (D.indenter == "A1").values
TESTS = [("A1 only, position held out on both sponges", D.position.values, a1), ("all, indenter held out on both sponges", D.indenter.values, alls),
         ("all, one session held out", D.session.values, alls)]
res = {}
print("\n== accuracy: per hold / per session (chance 0.50) ==")
for nm, cols in SETS.items():
    res[nm] = {}
    for tn, g, sub in TESTS:
        r = run(cols, g, sub); res[nm][tn] = dict(per_hold=r[0], per_session=r[1], sessions=r[2])
    print(f"{nm:34s} " + "   ".join(f"{res[nm][tn]['per_hold']:.2f} / {res[nm][tn]['per_session']:.2f}" for tn, _, _ in TESTS))
print(" " * 35 + "   ".join(tn for tn, _, _ in TESTS))
rf = RandomForestClassifier(500, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(np.nan_to_num(D[DY].values.astype(float)), y)
print("\nmost used sensor features:", ", ".join(f"{c} {v:.2f}" for v, c in sorted(zip(rf.feature_importances_, DY), reverse=True)[:6]))
json.dump(res, open(f"{WORK}/sponge_id_results.json", "w"), indent=1)
