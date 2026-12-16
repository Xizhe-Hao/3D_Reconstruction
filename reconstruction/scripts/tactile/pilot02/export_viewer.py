"""Step 4: pack predictions + maps into viewer/data*.js (plain script files, so the page opens from disk)."""
import base64, json, os, shutil, numpy as np, pandas as pd
from d405_lib import *
V = os.path.join(HERE, "viewer"); os.makedirs(V, exist_ok=True)
shutil.copyfile(os.path.join(CODE, "viewer_template.html"), os.path.join(V, "index.html"))
d = pd.read_csv(SHARE + "/frames_aligned.csv"); P = np.load(os.path.join(HERE, "predictions.npz"), allow_pickle=True)
S = json.load(open(os.path.join(HERE, "summary.json")))
mask = P["mask"]; iy, ix = np.nonzero(mask); r0, r1, c0, c1 = iy.min(), iy.max() + 1, ix.min(), ix.max() + 1
h, w = r1 - r0, c1 - c0; N = len(d)
LO, HI = -12.0, 35.0

def pack(M):
    full = np.zeros((N, NY, NX), np.uint8)            # 0 = no data
    q = np.clip(np.round((M - LO) / (HI - LO) * 254) + 1, 1, 255); q[~np.isfinite(M)] = 0
    full[:, mask] = q.astype(np.uint8)
    return base64.b64encode(full[:, r0:r1, c0:c1].tobytes()).decode()

Mt = P["M"].copy(); Mt[~P["hasmap"]] = np.nan
r = lambda a, n=2: [None if not np.isfinite(v) else round(float(v), n) for v in a]
meta = dict(n=N, fps=6, h=int(h), w=int(w), cell=CELL, x0=X0 + c0 * CELL, y0=Y0 + r0 * CELL, lo=LO, hi=HI,
            cx=45.0, cy=-52.0, t=r(d.t_s.values), F=r(P["F"]), pF=r(P["pF"]), depth=r(P["depth"]), pDepth=r(P["pDepth"]),
            mxT=r(np.where(P["hasmap"], P["mx_t"], np.nan)), mxP=r(P["mx_p"]), press=P["press"].tolist(),
            phase=d.phase.fillna("free").tolist(), resp=np.round(P["resp"]).astype(int).tolist(),
            fileA=d["d405_427622272845_file"].astype(int).tolist(), fileB=d["d405_262122272754_file"].astype(int).tolist(),
            pads=[c.replace("_adc12", "").upper() for c in d.columns if c.endswith("_adc12")], summary=S)
v4p = os.path.join(HERE, "v4_force.json")
if os.path.exists(v4p): meta["v4"] = json.load(open(v4p))
extra = os.path.join(HERE, "rgb_compare.json")
if os.path.exists(extra): meta["rgb"] = json.load(open(extra, encoding="utf-8"))
open(os.path.join(V, "data.js"), "w").write("window.DATA=" + json.dumps(meta, separators=(",", ":")) + ";")
open(os.path.join(V, "maps_true.js"), "w").write('window.MAP_TRUE="' + pack(Mt) + '";')
open(os.path.join(V, "maps_pred.js"), "w").write('window.MAP_PRED="' + pack(P["pM"]) + '";')
print("grid", h, w, {f: round(os.path.getsize(os.path.join(V, f)) / 1e6, 1) for f in os.listdir(V)})
