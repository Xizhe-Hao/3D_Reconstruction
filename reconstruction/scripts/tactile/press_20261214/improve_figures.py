"""Figures for the current state of tactile -> force / deformation (press_20261214).
  python -I improve_figures.py --pred <predictions.npz> --work <out dir>
writes summary_scores.png, summary_examples.png, summary_traces.png into <work>/summary/.
Needs improve.py to have run (improve_results_*.json); refits the new-session models for four example sessions.
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import improve as I
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = f"{I.WORK}/summary"; os.makedirs(OUT, exist_ok=True)
EX = ["B_B2_r3-on-pads", "A_A1_r3-right", "A_C1_r2-on-pads", "B_D2_offset"]
INK, GRID = "#222222", "#dddddd"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888"})

# ---------- 1. scores
R = {}
for f in glob.glob(f"{I.WORK}/improve_results_*.json"): R.update(json.load(open(f)))
rows = [("mean map (no sensor)", None, "#bbbbbb"), ("base", "direct regression (before)", "#8d99ae"), ("TA", "direct + history + flips", "#2a6f97"),
        ("PTA", "position+depth -> template, + history + flips", "#e07a5f"), ("oracle", "template with true position and depth (limit)", "#3a3a3a")]
tests = [("newsession", "new session"), ("newindenter", "new indenter"), ("newsponge", "new sponge")]
mets = [("written", "under the indenter (mm)"), ("depth", "deepest point (mm)"), ("measured_dent", "dent seen by the cameras (mm)"), ("force", "force (N)")]
def val(key, test, m):
    if key == "mean map (no sensor)": return R["reference"][test]["mean map"].get(m)
    if key == "oracle": return R["reference"][test]["template, true position+depth"].get(m)
    return R[key][test].get(m)
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for a, (m, title) in zip(ax, mets):
    w = 0.16
    for j, (key, lab, col) in enumerate(rows):
        v = [val(key, t, m) for t, _ in tests]
        if any(x is None for x in v): continue
        x = np.arange(3) + (j - 2) * w
        a.bar(x, v, w * 0.92, color=col, label=lab or key)
        for xi, vi in zip(x, v): a.text(xi, vi + 0.05, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    a.set_xticks(np.arange(3)); a.set_xticklabels([t for _, t in tests]); a.set_title("mean abs. error: " + title, fontsize=9, loc="left")
    a.yaxis.grid(True, color=GRID); a.set_axisbelow(True)
ax[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(2.3, -0.12), ncol=5)
fig.tight_layout(); fig.savefig(f"{OUT}/summary_scores.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# ---------- 2. examples on sessions the models have not seen
P = {}
for s in EX:
    tr = [q for q in I.names if q != s]
    P[s] = dict(TA=I.fit("TA", tr)(s), PTA=I.fit("PTA", tr)(s), mu=np.vstack([I.S[q]["Yf"][I.S[q]["ev"]][::3] for q in tr]).mean(0))
    print("fitted", s, flush=True)
ext = [-I.HU, I.HU, -I.HV, I.HV]
fig, ax = plt.subplots(len(EX), 6, figsize=(15, 4.1 * len(EX)), squeeze=False)
for i, s in enumerate(EX):
    d = I.S[s]; pr = P[s]; m = d["ev"] & d["hold"] & (d["pid"] >= 2)
    k = np.flatnonzero(m)[np.argsort(d["dep"][m])[-len(d["dep"][m]) // 20]]              # a frame of the deepest hold
    known = d["src"][k] != 0
    orc = I.draw(pr["PTA"]["T"], d["uv"][:1], d["uv"][1:], d["depc"][k:k + 1])[0]
    ims = [("label (cameras + indenter)", d["Y"][k]), ("direct + history + flips", pr["TA"]["map"][k]), ("position+depth -> template", pr["PTA"]["map"][k]),
           ("template, true position+depth", orc), ("mean map (no sensor)", pr["mu"])]
    for a, (t, im) in zip(ax[i], ims):
        q = a.imshow(np.where(known, im, np.nan).reshape(I.NV, I.NU), origin="lower", extent=ext, vmin=-22, vmax=22, cmap="RdBu")
        e = np.nanmean(np.abs(im - d["Y"][k])[known]) if t[0] != "l" else None
        a.set_title(t + (f"\nerror {e:.1f} mm" if e is not None else f"\n{s}, pressed {d['dep'][k]:.1f} mm, {d['F'][k]:.1f} N"), fontsize=8)
        a.plot(*d["uv"], "k+", ms=10, mew=1.5)
        if t.startswith("position"): a.plot(pr["PTA"]["u"][k], pr["PTA"]["v"][k], "o", mfc="none", mec="#111111", ms=9, mew=1.5)
        a.set_xlabel("u (mm)"); plt.colorbar(q, ax=a, fraction=0.05)
    a = ax[i][5]; c = int(np.clip(round((d["uv"][1] + I.HV) / I.G - 0.5), 0, I.NV - 1)); u = I.ug
    for (t, im), col in zip(ims, [INK, "#2a6f97", "#e07a5f", "#888888", "#cccccc"]):
        a.plot(u, np.where(known, im, np.nan).reshape(I.NV, I.NU)[c], color=col, lw=2 if t[0] == "l" else 1.3, label=t.split(" (")[0])
    a.set_title("cut along u through the indenter", fontsize=8); a.set_xlabel("u (mm)"); a.set_ylabel("height change (mm)"); a.grid(color=GRID)
    if i == 0: a.legend(fontsize=6.5, frameon=False)
fig.suptitle("Deformation of sessions left out of training. + true indenter position, o position predicted from the sensor. Colour: height change in mm (red = pressed in)", fontsize=10, y=1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/summary_examples.png", dpi=85, bbox_inches="tight"); plt.close(fig)

# ---------- 3. traces over time
fig, ax = plt.subplots(len(EX), 2, figsize=(15, 2.5 * len(EX)), squeeze=False)
for i, s in enumerate(EX):
    d = I.S[s]; pr = P[s]; t = np.arange(len(d["dep"])) / 6.0
    ax[i][0].plot(t, d["F"], color=INK, lw=1.2, label="Mark-10"); ax[i][0].plot(t, pr["TA"]["F"], color="#2a6f97", lw=0.9, label="from the sensor")
    eF = np.nanmean(np.abs(pr["TA"]["F"] - d["F"])[d["ev"]]); ax[i][0].set_title(f"{s}: force (N), error {eF:.1f} N", fontsize=8, loc="left")
    ax[i][1].plot(t, d["depc"], color=INK, lw=1.2, label="crosshead"); ax[i][1].plot(t, pr["PTA"]["dep"], color="#e07a5f", lw=0.9, label="from the sensor")
    eD = np.nanmean(np.abs(pr["PTA"]["dep"] - d["depc"])[d["ev"]]); ax[i][1].set_title(f"{s}: indentation depth (mm), error {eD:.1f} mm", fontsize=8, loc="left")
    for a in ax[i]: a.grid(color=GRID); a.legend(fontsize=7, frameon=False, loc="upper left")
for a in ax[-1]: a.set_xlabel("time (s)")
fig.tight_layout(); fig.savefig(f"{OUT}/summary_traces.png", dpi=110, bbox_inches="tight"); plt.close(fig)
print("wrote", OUT)
