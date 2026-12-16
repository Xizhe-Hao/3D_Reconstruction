"""Step 6: pack a self-contained, shareable copy of the viewer into share_page/
(data.json, two PNG atlases with the deformation maps, two small WebM videos)."""
import json, os, sys, cv2, numpy as np, pandas as pd
from d405_lib import *
OUT = os.path.join(HERE, "share_page"); os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(SHARE + "/frames_aligned.csv"); P = np.load(os.path.join(HERE, "predictions.npz"), allow_pickle=True)
S = json.load(open(os.path.join(HERE, "summary.json")))
mask = P["mask"]; iy, ix = np.nonzero(mask); r0, r1, c0, c1 = iy.min(), iy.max() + 1, ix.min(), ix.max() + 1
h, w = r1 - r0, c1 - c0; N = len(d); LO, HI = -12.0, 35.0; COLS = 46; ROWS = int(np.ceil(N / COLS))

def atlas(M, name):
    full = np.zeros((N, NY, NX), np.uint8)
    q = np.clip(np.round((M - LO) / (HI - LO) * 254) + 1, 1, 255); q[~np.isfinite(M)] = 0
    full[:, mask] = q.astype(np.uint8); full = full[:, r0:r1, c0:c1]
    A = np.zeros((ROWS * h, COLS * w), np.uint8)
    for k in range(N): A[(k // COLS) * h:(k // COLS + 1) * h, (k % COLS) * w:(k % COLS + 1) * w] = full[k]
    cv2.imwrite(os.path.join(OUT, name), A, [cv2.IMWRITE_PNG_COMPRESSION, 9])

Mt = P["M"].copy(); Mt[~P["hasmap"]] = np.nan
atlas(Mt, "maps_true.png"); atlas(P["pM"], "maps_pred.png")
r = lambda a, n=2: [None if not np.isfinite(v) else round(float(v), n) for v in a]
meta = dict(n=N, fps=6, h=int(h), w=int(w), cols=COLS, cell=CELL, x0=X0 + c0 * CELL, y0=Y0 + r0 * CELL, lo=LO, hi=HI, cx=45.0, cy=-52.0,
            t=r(d.t_s.values), F=r(P["F"]), pF=r(P["pF"]), depth=r(P["depth"]), pDepth=r(P["pDepth"]),
            mxT=r(np.where(P["hasmap"], P["mx_t"], np.nan)), mxP=r(P["mx_p"]), press=P["press"].tolist(),
            phase=d.phase.fillna("free").tolist(), resp=np.round(P["resp"]).astype(int).tolist(),
            pads=[c.replace("_adc12", "").upper() for c in d.columns if c.endswith("_adc12")], summary=S)
v4p = os.path.join(HERE, "v4_force.json")
if os.path.exists(v4p): meta["v4"] = json.load(open(v4p))
rc = os.path.join(HERE, "rgb_compare.json")
if os.path.exists(rc): j = json.load(open(rc, encoding="utf-8")); meta["rgb"] = dict(frame=j["frame"], drop=j["drop"], bias=j["bias"])
json.dump(meta, open(os.path.join(OUT, "data.json"), "w"), separators=(",", ":"))

# camera views as JPEG contact sheets: every 2nd frame (3 Hz), 320 px wide, 200 frames per sheet (20 x 10)
SW, STEP, PER, SC = 320, 2, 200, 20
def sheets(prefix, frames, sh):
    buf, n = [], 0
    def flush():
        nonlocal buf, n
        if not buf: return
        A = np.zeros((int(np.ceil(PER / SC)) * sh, SC * SW, 3), np.uint8)
        for i, f in enumerate(buf): A[(i // SC) * sh:(i // SC + 1) * sh, (i % SC) * SW:(i % SC + 1) * SW] = f
        cv2.imwrite(os.path.join(OUT, f"{prefix}_{n}.jpg"), A, [cv2.IMWRITE_JPEG_QUALITY, 62]); n += 1; buf = []
    for k, f in enumerate(frames):
        if k % STEP: continue
        buf.append(cv2.resize(f, (SW, sh), interpolation=cv2.INTER_AREA))
        if len(buf) == PER: flush()
    flush(); return n
if "novideo" not in sys.argv:
    na = sheets("d405", (cv2.imread(os.path.join(SHARE, "d405_427622272845", "color", f"{int(s):09d}.jpg")) for s in d["d405_427622272845_file"]), 181)
    def rgb():
        cap = cv2.VideoCapture(os.path.join(SHARE, "video", "camera_2_26224284_6fps.mp4"))
        while True:
            ok, f = cap.read()
            if not ok: break
            yield f
    nb = sheets("rgb2", rgb(), 240)
    meta["views"] = dict(step=STEP, per=PER, cols=SC, w=SW, d405=dict(n=na, h=181), rgb2=dict(n=nb, h=240))
    json.dump(meta, open(os.path.join(OUT, "data.json"), "w"), separators=(",", ":"))
else:   # keep the existing contact sheets
    cnt = lambda pre: len([f for f in os.listdir(OUT) if f.startswith(pre + "_") and f.endswith(".jpg")])
    meta["views"] = dict(step=STEP, per=PER, cols=SC, w=SW, d405=dict(n=cnt("d405"), h=181), rgb2=dict(n=cnt("rgb2"), h=240))
    json.dump(meta, open(os.path.join(OUT, "data.json"), "w"), separators=(",", ":"))
print({f: round(os.path.getsize(os.path.join(OUT, f)) / 1e6, 2) for f in os.listdir(OUT)})
