"""Does the v4 dead-weight per-pad calibration (counts = a * F^b) help force prediction on pilot02?
Same leave-one-press-out protocol as train_predict.py. Run with .venv-mvtracker."""
import json, os, warnings, numpy as np, pandas as pd
from d405_lib import HERE, arg
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
# --v4-model: pad_calibration/model.json of the v4 dead-weight calibration (default: its place under reconstruction/Data)
cal = json.load(open(arg("--v4-model", os.path.join(HERE, "..", "..", "Data", "weight_cal_v4_4x4_raw_20261117", "weight_cal_v4", "pad_calibration", "model.json"))))
d = pd.read_csv(os.path.join(HERE, "share", "frames_aligned.csv")); P = np.load(os.path.join(HERE, "predictions.npz"))
pads = [c.replace("_adc12", "").upper() for c in d.columns if c.endswith("_adc12")]
c = np.clip(P["resp"], 0, None); F = P["F"]; seg = P["seg"]; press = P["press"]; lab = np.isfinite(F); inp = lab & (press > 0)
a = np.array([cal["pads"][p]["a"] for p in pads]); b = np.array([cal["pads"][p]["b"] for p in pads])
Fpad = (c / a) ** (1 / b)                                   # per-pad force from the v4 curves, N
Fsh = (c / np.array([cal["pads"][p]["a_shared"] for p in pads])) ** (1 / cal["b_shared"])
hold = (d.phase.values == "hold")
print("v4 per-pad range of validity: up to 500 g = 4.9 N per pad (200 g on saturating pads)")
print("per-pad force from v4 at the hold of each press (N), 5 strongest pads:")
top = np.argsort(-np.median(Fpad[hold & (press == 11)], 0))[:5]
print(pd.DataFrame({f"press {p}": np.median(Fpad[hold & (press == p)], 0)[top] for p in (2, 4, 6, 8, 10, 11)}, index=[pads[i] for i in top]).round(1).to_string())
print("counts at press 11 hold on those pads:", np.median(c[hold & (press == 11)], 0)[top].round(0), "| v4 counts at 500 g:", (a[top] * 4.9 ** b[top]).round(0))
mae = lambda pr, m: float(np.nanmean(np.abs(pr[m] - F[m])))
def lopo(X, kind="ridge"):
    pr = np.full(len(F), np.nan)
    for s in range(1, 13):
        tr = lab & (seg != s); te = seg == s
        m = make_pipeline(StandardScaler(), Ridge(alpha=3.0)) if kind == "ridge" else HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=4, l2_regularization=1.0)
        pr[te] = m.fit(X[tr], F[tr]).predict(X[te])
    return pr
def scale_lopo(x):
    pr = np.full(len(F), np.nan)
    for s in range(1, 13):
        tr = lab & (seg != s); pr[seg == s] = x[seg == s] * (x[tr] @ F[tr]) / (x[tr] @ x[tr])
    return pr
S = Fpad.sum(1); Ssh = Fsh.sum(1)
ratio = [np.median(S[hold & (press == p)]) / np.median(F[hold & (press == p)]) for p in range(2, 13)]
print("\nsum of v4 per-pad forces / Mark-10 force at each hold (press 2..12):", np.round(ratio, 2))
rows = [("v4 per-pad curves, summed, used as is", S), ("v4 shared-exponent curves, summed, as is", Ssh),
        ("v4 per-pad sum x one fitted scale", scale_lopo(S)), ("raw counts sum x one fitted scale", scale_lopo(c.sum(1))),
        ("ridge on 16 v4 per-pad forces", lopo(Fpad)), ("ridge on 16 raw responses", lopo(c / 100)),
        ("ridge on raw + v4 forces", lopo(np.hstack([c / 100, Fpad]))), ("GBM on 16 v4 per-pad forces", lopo(Fpad, "gbm")), ("GBM on 16 raw responses", lopo(c / 100, "gbm"))]
print("\nforce MAE, leave one press out (N)            frames in a press | all frames")
for n, pr in rows: print(f"  {n:42s} {mae(pr, inp):5.2f} | {mae(pr, lab):5.2f}")
print(f"  {'current page model (GBM, raw + squares + history)':42s} {mae(P['pF'], inp):5.2f} | {mae(P['pF'], lab):5.2f}")

# ---- save for the viewer ---------------------------------------------------------------------
r = lambda x: [None if not np.isfinite(v) else round(float(v), 2) for v in x]
names = {"v4 per-pad curves, summed, used as is": "v4 calibration, per-pad forces summed (no training)",
         "v4 per-pad sum x one fitted scale": "v4 calibration sum x one fitted scale",
         "raw counts sum x one fitted scale": "Raw counts sum x one fitted scale",
         "ridge on 16 v4 per-pad forces": "Linear model on 16 v4-calibrated pad forces",
         "ridge on 16 raw responses": "Linear model on 16 raw pad responses"}
tab = [dict(name=names[n], mae_press=round(mae(pr, inp), 2), mae_all=round(mae(pr, lab), 2), v4=("v4" in n)) for n, pr in rows if n in names]
tab.append(dict(name="Model shown on this page (boosted trees, raw responses + history)", mae_press=round(mae(P["pF"], inp), 2), mae_all=round(mae(P["pF"], lab), 2), v4=False))
json.dump(dict(F_v4=r(np.where(lab, S, np.nan)), F_v4_scaled=r(np.where(lab, scale_lopo(S), np.nan)), ratio=[round(float(x), 2) for x in ratio], table=tab),
          open(os.path.join(HERE, "v4_force.json"), "w"))
