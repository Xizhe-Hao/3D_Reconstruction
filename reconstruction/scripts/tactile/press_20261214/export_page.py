"""Build the interactive replay page for press_20261214 (tactile -> force / deformation).

  python -I export_page.py --pred <predictions.npz> --work <out dir> [session ...]
writes <work>/page/: index.html, serve.py, stats.json, sessions.json, data/<session>.json + .bin
Then:  python3 <work>/page/serve.py   (opens the page in the browser; loopback only)

Needs deform.py (deform_labels/), analyze.py (predictions.npz) and improve.py (improve_results_*.json).
Every replay session is predicted by models trained without that session, under the three conditions of
conditions.py (known / posed / blind). Also needs conditions.py, sponge_id.py, stiffness_id.py and material.py to have run.
"""
import os, sys, json, glob, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import improve as I, conditions as C

DEFAULT = ["A_A1_r3-right", "A_B2_r2-on-pads", "A_C1_offset", "A_D3_r3-on-pads", "B_A1_gap-center",
           "B_A3_r3-on-pads", "B_B2_r3-on-pads", "B_B4_offset", "B_D2_offset"]
opts = {"--pred", "--work"}; a = sys.argv[1:]
EX = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in opts)] or DEFAULT
OUT = f"{I.WORK}/page"; os.makedirs(f"{OUT}/data", exist_ok=True)
STEP, Q = 2, 0.2                                   # every 2nd tactile frame (3 Hz); maps stored as int8 in steps of 0.2 mm
INDENTERS = {"A1": "矩形 35×10", "A2": "方形 18.7", "A3": "三角形", "B1": "圆 D15", "B2": "圆 D21.1", "B3": "圆 D30", "B4": "圆 D45",
             "C1": "半球 D21.1", "D1": "双圆 D15 间距 21.5", "D2": "双圆 D15 间距 43", "D3": "双圆 D15 间距 64.5"}
r2 = lambda x: [None if not np.isfinite(v) else round(float(v), 2) for v in x]
q8 = lambda M: np.where(np.isfinite(M), np.clip(np.round(M / Q), -127, 127), -128).astype(np.int8)

# ---------- statistics (all sessions)
R = {}
for f in ("improve_results_TA.json",):                    # improve.py --only TA --reference, run on the current labels
    if os.path.isfile(f"{I.WORK}/{f}"): R.update(json.load(open(f"{I.WORK}/{f}")))
CR = json.load(open(f"{I.WORK}/conditions_results.json")); ref = R.get("reference", {})
pick = lambda d: None if d is None else {k: d.get(k) for k in ("written", "measured_dent", "joined", "force")}
others = {t: dict(direct=pick(R.get("TA", {}).get(t)), mean=pick(ref.get(t, {}).get("mean map")), oracle=pick(ref.get(t, {}).get("template, true position+depth")),
                  oracle_same=pick(ref.get(t, {}).get("template of the same indenter, true position+depth"))) for t in CR}
geo = json.load(open(f"{I.WORK}/deform_results.json"))["geometry"]
size = lambda b: "{:.0f} × {:.0f} mm".format(*np.median([geo[s]["sponge_size"] for s in geo if s[0] == b], 0))
spec = dict(A=size("A"), B=size("B"), sessions=len(I.names), frames=int(sum(I.S[s]["lab"].sum() for s in I.names)),
            holds=json.load(open(f"{I.WORK}/material.json"))["holds"], grid=f"{I.G:.0f} mm · {I.NU} × {I.NV}")
fk = json.load(open(f"{I.WORK}/force_known.json"))["mean"] if os.path.isfile(f"{I.WORK}/force_known.json") else None      # force_known.py
ph = json.load(open(f"{I.WORK}/physics_depth.json")) if os.path.isfile(f"{I.WORK}/physics_depth.json") else None            # physics_depth.py
if ph: ph = dict(mean=ph["mean"], params={b: np.round(np.median([v["k"] + [v["tau"]] for s, v in ph["params"].items() if s[0] == b], 0), 3).tolist() for b in "AB"})
json.dump(dict(conditions={t: v["mean"] for t, v in CR.items()}, others=others, spec=spec, force_known=fk, physics=ph), open(f"{OUT}/stats.json", "w"))
shutil.copy(f"{I.WORK}/material.json", f"{OUT}/material.json")
shutil.copy(f"{HERE}/page_template.html", f"{OUT}/index.html"); shutil.copy(f"{HERE}/page_serve.py", f"{OUT}/serve.py")
if "--stats-only" in sys.argv: print("wrote statistics and page"); sys.exit()

# ---------- replay sessions
index = []
for s in EX:
    d = I.S[s]; o = C.fold([q for q in I.names if q != s], [s])[s]; sc = C.session_scores(s, o)
    n = len(d["dep"]); keep = np.arange(0, n, STEP); known = d["src"] != 0
    maps = {c: (o["maps"][c] if o["maps"][c] is not None else np.full(d["Y"].shape, np.nan, np.float32)) for c in C.CONDS}
    err = {c: np.nanmean(np.where(known, np.abs(maps[c] - d["Y"]), np.nan), 1) for c in C.CONDS}
    t = I.p[s + "|t"][d["fr"]]
    meta = dict(session=s, sponge=s[0], indenter=s.split("_")[1], indenter_text=INDENTERS.get(s.split("_")[1], ""), position=s.split("_", 2)[2],
                n=len(keep), nu=I.NU, nv=I.NV, cell=float(I.G), q=Q, blocks=["label", "known", "posed", "blind", "source"],
                t=r2(t[keep] - t[0]), F=r2(d["F"][keep]), F_pred=r2(o["F"][keep]), dep=r2(d["depc"][keep]), dep_pred=r2(o["dep"][keep]),
                u=r2(o["u"][keep]), v=r2(o["v"][keep]), uv=r2(d["uv"]), weights={k: round(float(v), 3) for k, v in o["weights"].items()},
                pid=[int(x) for x in d["pid"][keep]], hold=[int(x) for x in d["hold"][keep]], R=np.round(d["Rall"][d["fr"]][keep]).astype(int).tolist(),
                err={c: r2(v[keep]) for c, v in err.items()}, summary=sc)
    json.dump(meta, open(f"{OUT}/data/{s}.json", "w"))
    with open(f"{OUT}/data/{s}.bin", "wb") as f:
        f.write(q8(d["Y"][keep]).tobytes())
        for c in C.CONDS: f.write(q8(maps[c][keep]).tobytes())
        f.write(d["src"][keep].astype(np.int8).tobytes())
    index.append(dict(session=s, sponge=s[0], indenter=meta["indenter"], indenter_text=meta["indenter_text"], position=meta["position"], n=len(keep), duration=float(t[-1] - t[0])))
    print(f"{s}: {len(keep)} frames, force {sc['force']:.2f} N, centre {sc['centre']:.1f} mm, under the indenter known {sc['known']['under']:.2f} / posed {sc['posed']['under']:.2f} / blind {sc['blind']['under']:.2f} mm", flush=True)
    json.dump(index, open(f"{OUT}/sessions.json", "w"))
print("wrote", OUT)
