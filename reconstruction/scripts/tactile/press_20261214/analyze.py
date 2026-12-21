"""Tactile-only force / sink prediction on the four-D405 press campaign (press_20261214, sponges A and B).

Needs only sensor_raw.csv and force_alignment/force_labels.csv of each session (depth images are not used).
  python analyze.py --data <folder holding sessions/<name>/...> --work <output folder>
A session folder may hold force_labels.csv directly or under force_alignment/.
Writes holds.csv, frames_summary.csv, predictions.npz, results.json and figures (*.png) into --work.
"""
import os, sys, glob, json, warnings, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import indenter_fill as IF
def arg(n, d=None): return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
DATA = os.path.abspath(arg("--data", "."))
WORK = os.path.abspath(arg("--work", "press_out")); os.makedirs(WORK, exist_ok=True)
PADS = [f"r{r}c{c}" for r in range(1, 5) for c in range(1, 5)]

def find(s, name):
    for p in (f"{DATA}/sessions/{s}/{name}", f"{DATA}/sessions/{s}/force_alignment/{name}"):
        if os.path.isfile(p): return p

def load(s):
    d = pd.read_csv(find(s, "sensor_raw.csv"))
    d = d.merge(pd.read_csv(find(s, "force_labels.csv")).drop(columns=["host_received_ns"]), on="frame_index", how="left")
    # the load cell was not zeroed the same in every session: take the load relative to the retracted crosshead
    off = IF.contact_travel(d.travel_mm.values, d.load_N.values, d.time_s.values)[1]["load_offset_n"]
    d["load_N"] -= off; d["load_instant_N"] -= off
    adc = d[[p + "_adc12" for p in PADS]].values.astype(float)
    base = np.median(adc[d.time_s.values < 5], 0)
    R = base - adc
    tr = d.travel_mm.values
    inp = np.nan_to_num(tr) > 2.0                       # inside a press (crosshead away from home)
    pid = np.cumsum(inp & ~np.r_[False, inp[:-1]]) * inp
    n = int(pid.max()); seg = np.zeros(len(d), int)
    st = [np.flatnonzero(pid == p)[0] for p in range(1, n + 1)]; en = [np.flatnonzero(pid == p)[-1] for p in range(1, n + 1)]
    cuts = [0] + [(en[j] + st[j + 1]) // 2 for j in range(n - 1)] + [len(d)]
    for j in range(n): seg[cuts[j]:cuts[j + 1]] = j + 1
    # hold = travel steady (|d travel| < 0.05 mm per frame over +-2 frames) and in contact
    dtr = np.abs(np.gradient(np.nan_to_num(tr)))
    steady = pd.Series(dtr).rolling(5, center=True, min_periods=1).max().values < 0.05
    hold = steady & (np.nan_to_num(tr) > 9) & (np.nan_to_num(d.load_N.values) > 0.3)
    # direction on ramps: loading if travel rising
    dirn = np.sign(np.gradient(np.nan_to_num(tr)))
    # baseline drift: unloaded frames late in the session vs the start
    rest = (np.nan_to_num(tr) < 0.5) & (d.time_s.values > d.time_s.values.max() - 40)
    drift = (np.median(adc[rest], 0) - base) if rest.sum() > 5 else np.full(16, np.nan)
    noise = adc[d.time_s.values < 5].std(0)
    return dict(d=d, R=R, base=base, F=d.load_N.values, tr=tr, sink=d.sink_mm.values, t=d.time_s.values,
                lab=np.isfinite(d.load_N.values), load_offset=off, pid=pid, seg=seg, n=n, hold=hold, dirn=dirn, drift=drift, noise=noise)

sessions = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f"{DATA}/sessions/*/sensor_raw.csv"))
sessions = [s for s in sessions if "pilot" not in s and find(s, "force_labels.csv")]
meta = pd.read_csv(f"{DATA}/sessions.csv").set_index("folder") if os.path.isfile(f"{DATA}/sessions.csv") else None
S = {s: load(s) for s in sessions}
print(f"{len(S)} sessions: {', '.join(S)}")
print("load offset removed (N):", {k: round(v["load_offset"], 2) for k, v in S.items()})

# ---------- 1. sensor health: noise, baseline, drift ----------
rows = []
for s, x in S.items():
    rows.append(dict(session=s, baseline_med=np.median(x["base"]), baseline_min=x["base"].min(), noise_med=np.median(x["noise"]),
                     drift_med=np.nanmedian(x["drift"]), drift_maxabs=np.nanmax(np.abs(x["drift"])), presses=x["n"],
                     labelled=int(x["lab"].sum()), hold_frames=int(x["hold"].sum())))
health = pd.DataFrame(rows).set_index("session"); health.to_csv(f"{WORK}/frames_summary.csv")
print("\n== sensor health (ADC counts) =="); print(health.round(1).to_string())

# ---------- 2. holds: load vs tactile per hold ----------
H = []
for s, x in S.items():
    for p in range(1, x["n"] + 1):
        m = x["hold"] & (x["pid"] == p)
        if m.sum() < 10: continue
        r = x["R"][m].mean(0); c = np.clip(r, 0, None)
        H.append(dict(session=s, press=p, frames=int(m.sum()), travel=np.nanmean(x["tr"][m]), load=np.nanmean(x["F"][m]),
                      load_relax=(x["F"][m][:5].mean() - x["F"][m][-5:].mean()) / max(x["F"][m][:5].mean(), 1e-6),
                      sink=np.nanmean(x["sink"][m]), tsum=c.sum(), tmax=c.max(), active=int((c > 50).sum()),
                      tsum_drift=(np.clip(x["R"][m][-5:], 0, None).sum(1).mean() - np.clip(x["R"][m][:5], 0, None).sum(1).mean())))
H = pd.DataFrame(H); H.to_csv(f"{WORK}/holds.csv", index=False)
print(f"\n== {len(H)} holds; load relaxation during a hold: median {100*H.load_relax.median():.1f} %"
      f"; tactile sum change during a hold: median {H.tsum_drift.median():+.0f} counts")
# per session monotonicity and sensitivity (tactile sum per N, from a fit through the origin)
sens = H.groupby("session").apply(lambda g: pd.Series(dict(
    holds=len(g), load_max=g.load.max(), tsum_max=g.tsum.max(),
    counts_per_N=float((g.tsum * g.load).sum() / (g.load ** 2).sum()),
    spearman=g[["load", "tsum"]].corr("spearman").iloc[0, 1],
    sink_max=g.sink.max())))
if meta is not None:
    sens["indenter"] = meta.loc[sens.index, "indenter"]; sens["position"] = meta.loc[sens.index, "position"]
print(sens.round(2).to_string())

# ---------- 3. loading vs unloading (slow ramp) ----------
hy = []
for s, x in S.items():
    ramp = x["lab"] & ~x["hold"] & (np.nan_to_num(x["tr"]) > 12) & (np.nan_to_num(x["tr"]) < 19)
    for k, sgn in (("load", 1), ("unload", -1)):
        m = ramp & (x["dirn"] == sgn)
        if m.sum() < 5: continue
        hy.append(dict(session=s, phase=k, frames=int(m.sum()), load=np.nanmean(x["F"][m]),
                       tsum=np.clip(x["R"][m], 0, None).sum(1).mean(), sink=np.nanmean(x["sink"][m])))
hy = pd.DataFrame(hy).pivot(index="session", columns="phase", values=["load", "tsum", "sink"])
print("\n== ramps between 12 and 19 mm travel: loading vs unloading =="); print(hy.round(2).to_string())

# ---------- 4. prediction ----------
def feats(R, kind):
    r = R / 100.0
    if kind == "pads": X = np.hstack([r, r ** 2, r.sum(1, keepdims=True)])
    else:
        srt = -np.sort(-r, 1); c = np.clip(r, 0, None)
        X = np.hstack([srt[:, :6], c.sum(1, keepdims=True), (c ** 2).sum(1, keepdims=True), (c > 1).sum(1, keepdims=True),
                       (c > 0.5).sum(1, keepdims=True), srt[:, :2].sum(1, keepdims=True)])
    return np.hstack([X, X - np.roll(X, 3, 0), X - np.roll(X, 9, 0)])     # + change over 0.5 s and 1.5 s
gbm = lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=4, l2_regularization=1.0)
names = list(S); pred = {s: {} for s in names}; res = {}
ind = {s: (meta.loc[s, "indenter"] if meta is not None else s.split("_")[1]) for s in names}
spg = {s: s.split("_")[0] for s in names}
maxn = max(S[s]["n"] for s in names)
for target in ("F", "sink"):
    for kind in ("pads", "free"):
        X = {s: feats(S[s]["R"], kind) for s in names}
        def stack(qs, drop_seg=None):
            ms = [S[q]["lab"] & np.isfinite(S[q][target]) & ((S[q]["seg"] != drop_seg) if drop_seg else True) for q in qs]
            return np.vstack([X[q][m] for q, m in zip(qs, ms)]), np.hstack([S[q][target][m] for q, m in zip(qs, ms)])
        for s in names: pred[s][f"{target}_{kind}_seen"] = np.full(len(S[s]["t"]), np.nan)
        for g in range(1, maxn + 1):                     # seen condition: press g of every session held out
            mdl = gbm().fit(*stack(names, drop_seg=g))
            for s in names:
                m = S[s]["seg"] == g
                if m.any(): pred[s][f"{target}_{kind}_seen"][m] = mdl.predict(X[s][m])
        for s in names:                                  # unseen condition: whole session held out
            pred[s][f"{target}_{kind}_newsession"] = gbm().fit(*stack([q for q in names if q != s])).predict(X[s])
        for i in sorted(set(ind.values())):              # unseen indenter shape
            mdl = gbm().fit(*stack([q for q in names if ind[q] != i]))
            for s in names:
                if ind[s] == i: pred[s][f"{target}_{kind}_newindenter"] = mdl.predict(X[s])
        for b in sorted(set(spg.values())):              # unseen sponge
            tr_ = [q for q in names if spg[q] != b]
            for s in names:
                if spg[s] == b: pred[s][f"{target}_{kind}_newsponge"] = (gbm().fit(*stack(tr_)).predict(X[s]) if tr_ else np.full(len(S[s]["t"]), np.nan))
        print(f"  done {target} {kind}", flush=True)
tests = [f"{k}_{t}" for t in ("seen", "newsession", "newindenter", "newsponge") for k in ("pads", "free")]
tab = {}
for target in ("F", "sink"):
    allm = np.hstack([S[q][target][S[q]["lab"] & (S[q]["pid"] > 0) & np.isfinite(S[q][target])] for q in names])
    for s in names:
        m = S[s]["lab"] & (S[s]["pid"] > 0) & np.isfinite(S[s][target]); y = S[s][target]
        row = {k: float(np.nanmean(np.abs(pred[s][f"{target}_{k}"][m] - y[m]))) for k in tests}
        row["predict_mean"] = float(np.mean(np.abs(y[m] - allm.mean())))
        hm = m & S[s]["hold"]
        row["seen_pads_holds"] = float(np.nanmean(np.abs(pred[s][f"{target}_pads_seen"][hm] - y[hm]))) if hm.any() else np.nan
        row["newsession_free_holds"] = float(np.nanmean(np.abs(pred[s][f"{target}_free_newsession"][hm] - y[hm]))) if hm.any() else np.nan
        tab[(target, s)] = row
T = pd.DataFrame(tab).T; T.index.names = ["target", "session"]
for target, unit in (("F", "N"), ("sink", "mm")):
    print(f"\n== MAE of {target} ({unit}) on frames inside a press =="); t = T.loc[target]
    print(t.round(2).to_string()); print("MEAN", t.mean().round(2).to_dict())
    res[target] = dict(mean=t.mean().round(3).to_dict(), per_session=t.round(3).to_dict(orient="index"))
json.dump(dict(results=res, sensitivity=sens.reset_index().to_dict(orient="records")), open(f"{WORK}/results.json", "w"), indent=1, default=float)
np.savez_compressed(f"{WORK}/predictions.npz", **{f"{s}|{k}": v for s in names for k, v in
                    {**pred[s], **{a: S[s][a] for a in ("t", "F", "tr", "sink", "R", "pid", "hold")}}.items()})

# ---------- 5. figures ----------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for s, g in H.groupby("session"):
    ax[0].plot(g.load, g.tsum, "o-", ms=3, lw=1, label=s)
ax[0].set(xlabel="hold load (N)", ylabel="summed pad response (counts)", title="Hold load vs summed tactile response")
pass
t = T.loc["F"]; order = t.sort_values("free_newsession").index
xx = np.arange(len(order))
for k, c in (("pads_seen", "#2a6f97"), ("free_newsession", "#e07a5f"), ("predict_mean", "#999999")):
    ax[1].plot(xx, t.loc[order, k], "o", color=c, label=k)
ax[1].set_xticks(xx); ax[1].set_xticklabels(order, rotation=90, fontsize=6); ax[1].set(ylabel="force MAE (N)", title="Force error per session")
ax[1].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{WORK}/overview.png", dpi=130)
fig, axs = plt.subplots(len(names), 1, figsize=(12, 1.6 * len(names)), sharex=False)
for a, s in zip(np.atleast_1d(axs), names):
    x = S[s]; a.plot(x["t"], x["F"], "k", lw=0.8, label="Mark-10")
    a.plot(x["t"], pred[s]["F_pads_seen"], color="#2a6f97", lw=0.7, label="seen condition")
    a.plot(x["t"], pred[s]["F_free_newsession"], color="#e07a5f", lw=0.7, label="new condition")
    a.set_ylabel("N", fontsize=7); a.set_title(s, fontsize=8, loc="left"); a.tick_params(labelsize=6)
np.atleast_1d(axs)[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(f"{WORK}/force_traces.png", dpi=110)
print(f"\nwritten to {WORK}")
