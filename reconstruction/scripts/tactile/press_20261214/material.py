"""Material section of the replay page: can a press tell the sponges apart / give their stiffness? (press_20261214)

Uses the per-hold features of sponge_id.py (sponge_id_holds.csv), its results and those of stiffness_id.py.
  python -I material.py --work <out dir>     -> material.json
"""
import sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
W = sys.argv[sys.argv.index("--work") + 1]
D = pd.read_csv(f"{W}/sponge_id_holds.csv"); D = D[D.dep > 8].reset_index(drop=True)
ST = ["ts_end", "mx_end", "second", "third", "spread", "n50", "n150"]
DY = ST + ["relax", "relax_half", "relax_max", "relax_slope", "spread_change", "overshoot", "rise", "rec1", "rec3"]
y = (D.sponge == "B").values.astype(int); k = D.stiff.values
def auc(v, lab):
    a, b = v[lab == 0], v[lab == 1]; return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))
TESTS = {"newindenter": (D.indenter.values, np.ones(len(D), bool)), "a1position": (D.position.values, (D.indenter == "A1").values)}
out = dict(holds=int(len(D)), sessions=int(D.session.nunique()), regress={}, points={})
for nm, cols in (("static", ST), ("dynamic", DY)):
    for tn, (grp, sub) in TESTS.items():
        pr = np.full(len(D), np.nan)
        for g in sorted(set(grp[sub])):
            te = sub & (grp == g); tr = sub & (grp != g)
            pr[te] = RandomForestRegressor(300, min_samples_leaf=3, random_state=0, n_jobs=4).fit(D[cols].values[tr], k[tr]).predict(D[cols].values[te])
        g = D.assign(v=pr)[np.isfinite(pr)].groupby("session").agg(v=("v", "median"), k=("stiff", "median"), sponge=("sponge", "first"), indenter=("indenter", "first")).reset_index()
        yy = (g.sponge == "B").values.astype(int); thr = 0.5 * (g.k[yy == 0].median() + g.k[yy == 1].median())
        out["regress"][f"{nm}|{tn}"] = dict(auc=auc(g.v.values, yy), right=float(((g.v > thr) == (yy == 0)).mean()), A=float(g.v[yy == 0].median()), B=float(g.v[yy == 1].median()),
                                           n=int(len(g)), threshold=float(thr), hold_err=float(np.nanmean(np.abs(pr - k))), true_A=float(g.k[yy == 0].median()), true_B=float(g.k[yy == 1].median()))
        if nm == "dynamic": out["points"][tn] = [dict(s=r.session, sponge=r.sponge, ind=r.indenter, k=round(r.k, 3), v=round(r.v, 3)) for r in g.itertuples()]
inds = sorted(D.indenter.unique()); rng = np.random.default_rng(0); out["curve"] = []
for n in (2, 4, 6, 8, 10):
    acc, ah = [], []
    for rep in range(6):
        pr = np.full(len(D), np.nan)
        for i in inds:
            use = rng.choice([j for j in inds if j != i], n, replace=False); tr = D.indenter.isin(use).values; te = (D.indenter == i).values
            pr[te] = RandomForestClassifier(200, min_samples_leaf=3, random_state=rep, n_jobs=4).fit(D[DY].values[tr], y[tr]).predict_proba(D[DY].values[te])[:, 1]
        g = D.assign(p=pr).groupby("session").agg(p=("p", "mean"), y=("sponge", lambda s: int(s.iloc[0] == "B"))); acc.append(float(((g.p > 0.5) == g.y).mean())); ah.append(float(((pr > 0.5) == y).mean()))
    out["curve"].append(dict(indenters=n, per_hold=float(np.mean(ah)), per_session=float(np.mean(acc)), sd=float(np.std(acc))))
out["classify"] = json.load(open(f"{W}/sponge_id_results.json")); out["ratio"] = json.load(open(f"{W}/stiffness_id.json"))
q = D[(D.dep > 12) & (D.dep < 16)].groupby(["indenter", "sponge"]).F.median().unstack().round(1)
out["load14"] = [dict(indenter=i, A=float(r.A), B=float(r.B)) for i, r in q.iterrows()]
out["medians"] = {sp: {c: float(g[c].median()) for c in ("stiff", "rec3", "rise", "overshoot", "relax", "F_relax")} for sp, g in D.groupby("sponge")}
json.dump(out, open(f"{W}/material.json", "w"), indent=1)
for a, b in out["regress"].items(): print(a, {x: round(v, 2) for x, v in b.items()})
print(out["curve"]); print(out["medians"])
