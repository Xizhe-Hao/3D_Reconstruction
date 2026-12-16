"""Export everything the page needs into page/ (data.json, map atlases, camera contact sheets)."""
import json, glob, os, shutil, sys, cv2, numpy as np, pandas as pd, lib44 as L
os.makedirs("page", exist_ok=True); shutil.copyfile(os.path.join(L.CODE, "page_template.html"), "page/index.html")
A = np.load("analysis.npz"); RES = json.load(open("analysis.json"))
meta = pd.read_csv(L.find("sessions.csv")).set_index("folder")
r1 = lambda x, n=2: [None if not np.isfinite(v) else round(float(v), n) for v in x]
def count(ses, cam, kind):
    s = set()
    for p in L.PARTS:
        for f in glob.glob(os.path.join(p, "sessions", ses, f"d405_{cam}", kind, "*")):
            if os.path.getsize(f) > 0 and os.path.basename(f)[:-4].isdigit(): s.add(os.path.basename(f))
    return len(s)
out = dict(sessions=[], pads=L.PADS, cams=L.SERIALS)
for s in L.SESSIONS:
    d, R, base = L.load_session(s); m = meta.loc[s]; lab = f"{s}|F" in A.files
    e = dict(id=s, name=("Row %d, %s" % (m.pad_row, m.side)) + (" (extra, 6 Dec)" if s.startswith("optional") else ""), pads=m.pressed_pads, labelled=bool(lab), n=len(d),
             note=("" if isinstance(m.note, float) else str(m.note)), t=r1(d.time_s.values), resp=np.round(R).astype(int).ravel().tolist(),
             images={c: [count(s, c, "depth"), count(s, c, "color")] for c in L.SERIALS})
    if lab:
        F = A[f"{s}|F"]; pid = A[f"{s}|pid"]; sink = A[f"{s}|sink"]
        e.update(F=r1(F), sink=r1(sink), travel=r1(A[f"{s}|tr"], 1), pid=pid.tolist(),
                 pF_same=r1(A[f"{s}|F_pads_same"]), pF_new=r1(A[f"{s}|F_free_new"]), pS_same=r1(A[f"{s}|sink_pads_same"]), pS_new=r1(A[f"{s}|sink_free_new"]),
                 mae=dict(F_same=RES[f"{s}|F|pads_same"], F_new=RES[f"{s}|F|free_new"], F_base=RES[f"{s}|F|baseline"], S_same=RES[f"{s}|sink|pads_same"], S_new=RES[f"{s}|sink|free_new"], S_base=RES[f"{s}|sink|baseline"]))
        holds = []
        for p in range(2, 12):
            i = np.flatnonzero(pid == p); i = i[int(len(i) * 0.4):int(len(i) * 0.95)]
            holds.append([round(float(np.nanmedian(F[i])), 2), round(float(np.median(np.clip(R[i], 0, None).sum(1)))), round(float(np.nanmedian(sink[i])), 2)])
        e["holds"] = holds; i = np.flatnonzero(pid == 11); e["peak"] = np.round(np.median(R[i[len(i) // 2:]], 0)).astype(int).tolist()
    else:
        i = np.argsort(-R.sum(1))[:40]; e["peak"] = np.round(np.median(R[i], 0)).astype(int).tolist()
    out["sessions"].append(e)
ks = [k for k in ("F_same", "F_new", "F_base", "S_same", "S_new", "S_base")]
out["summary"] = {k: round(float(np.mean([e["mae"][k] for e in out["sessions"] if e["labelled"]])), 2) for k in ks}
# ---- group7 deformation maps -> PNG atlases --------------------------------------------------
Z = np.load("maps_pred_group7.npz"); M = Z["M"].astype(np.float32); P = Z["P"].astype(np.float32); mask = Z["mask"]; y0, y1, x0, x1 = Z["bbox"]; row = Z["row"]
assert (row == np.arange(len(row))).all()
LO, HI, COLS = -3.0, 20.0, 48; h, w = y1 - y0, x1 - x0; n = len(M)
def atlas(V, name):
    a = np.zeros((int(np.ceil(n / COLS)) * h, COLS * w), np.uint8); full = np.zeros(mask.shape, np.uint8)
    q = (1 + np.clip((V - LO) / (HI - LO), 0, 1) * 254).astype(np.uint8)
    for k in range(n):
        full[:] = 0; full[mask] = q[k]; a[(k // COLS) * h:(k // COLS + 1) * h, (k % COLS) * w:(k % COLS + 1) * w] = full[y0:y1, x0:x1][::-1]   # flip so +Y is up
    cv2.imwrite(f"page/{name}.png", a, [cv2.IMWRITE_PNG_COMPRESSION, 9]); print(name, a.shape, os.path.getsize(f"page/{name}.png") // 1024, "KB")
atlas(M, "maps_true"); atlas(P, "maps_pred")
G = [float(v) for v in np.load("maps_group7_row4_right.npz")["grid"]]
out["map"] = dict(session="group7_row4_right", h=int(h), w=int(w), lo=LO, hi=HI, cols=COLS, n=n, cell=G[4], x0=G[0] + x0 * G[4], y0=G[2] + y0 * G[4],
                  mae_all=0.31, mae_near=0.61, zero_all=1.30, zero_near=2.89, rest_sd=0.12, cams=["262122272754", "427622273990"])
# ---- camera contact sheets (group7, camera ...754, 3 frames per second) ----------------------
STEP, PER, VC, VW = 2, 200, 20, 320; cam = "262122272754"; idx = {}
for p in L.PARTS:
    for f in glob.glob(os.path.join(p, "sessions", "group7_row4_right", f"d405_{cam}", "color", "*.jpg")):
        if os.path.getsize(f) > 0 and os.path.basename(f)[:-4].isdigit(): idx[int(os.path.basename(f)[:-4])] = f   # skip '(1)' duplicates of the download
fi = pd.read_csv(L.find("sessions/group7_row4_right/sensor_raw.csv")).frame_index.values; VH = 180; ns = 0
if "novideo" not in sys.argv:
    rows = list(range(0, n, STEP))
    for sh in range(int(np.ceil(len(rows) / PER))):
        part = rows[sh * PER:(sh + 1) * PER]; sheet = np.zeros((int(np.ceil(len(part) / VC)) * VH, VC * VW, 3), np.uint8)
        for j, k in enumerate(part):
            im = cv2.imread(idx[int(fi[k])]); sheet[(j // VC) * VH:(j // VC + 1) * VH, (j % VC) * VW:(j % VC + 1) * VW] = cv2.resize(im, (VW, VH), interpolation=cv2.INTER_AREA)
        cv2.imwrite(f"page/cam_{sh}.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 72]); ns += 1
    print("sheets", ns, [os.path.getsize(f) // 1024 for f in sorted(glob.glob("page/cam_*.jpg"))])
out["view"] = dict(step=STEP, per=PER, cols=VC, w=VW, h=VH, cam=cam)
json.dump(out, open("page/data.json", "w"), separators=(",", ":")); print("data.json", os.path.getsize("page/data.json") // 1024, "KB"); print(out["summary"])
for e in out["sessions"]: print(e["id"], e["name"], e["pads"], e["images"], e.get("mae"))
