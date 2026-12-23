"""Does the MPM simulation of branch foam-web-04 improve the deformation maps?  (press_20261214)

The solver (tlmpm_masked.cpp: quasi-static total-Lagrangian material points, compressible Neo-Hookean, bottom fixed) is
driven by a prescribed vertical displacement of some top nodes; everything else follows from the physics.
On the nine replay sessions (models never saw them), one frame per hold:
  punch   the indenter footprint is pushed down to the depth; the rest of the top surface comes from the simulation.
          Depth and position either true (what physics alone can do) or as estimated from the film ("blind").
  patch   the 88 x 88 mm film area is driven with a map (true, or the blind prediction); the simulation gives the surround.
Compared with the template maps of the page on the same frames and cells.

  python -I mpm_test.py --work <out dir> [--nu 0.0]       (needs <work>/page/data and <work>/sim/tlmpm_masked.so)
"""
import sys, json, glob, os, ctypes, time
import numpy as np
from scipy import ndimage
W = sys.argv[sys.argv.index("--work") + 1]; NU = float(sys.argv[sys.argv.index("--nu") + 1]) if "--nu" in sys.argv else 0.0
lib = ctypes.CDLL(f"{W}/sim/tlmpm_masked.so"); lib.solve.restype = ctypes.c_double
dp = ctypes.POINTER(ctypes.c_double)
FILM, HALF, THICK, STEPS = (-3.1, -4.9), (73.0, 96.5), {"A": 57.15, "B": 60.1}, 160

def simulate(xs, ys, zs, mask, drive, nu):
    """drive: frames x plane, downward displacement (mm) of the masked top nodes. Returns top-surface height change, frames x plane."""
    nx, ny, nz = len(xs), len(ys), len(zs); n = len(drive); out = np.zeros((n, nx * ny * nz, 3))
    a = lambda v: np.ascontiguousarray(v, dtype=np.float64); x_, y_, z_, d_ = a(xs), a(ys), a(zs), a(drive); m_ = np.ascontiguousarray(mask, dtype=np.uint8)
    r = lib.solve(nx, ny, nz, x_.ctypes.data_as(dp), y_.ctypes.data_as(dp), z_.ctypes.data_as(dp), n, d_.ctypes.data_as(dp), out.ctypes.data_as(dp),
                  ctypes.c_double(nu), STEPS, m_.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
    if r < 0: raise RuntimeError(f"solver failed ({r})")
    return out[:, -nx * ny:, 2], r

def follow(xs, ys, zs, mask, targets, nu):
    """Quasi-static path through the targets (rows, in the given order) in steps of at most 1 mm; returns the surface at each target."""
    path, keep, prev = [], [], np.zeros(targets.shape[1])
    for tg in targets:
        k = max(1, int(np.ceil(np.abs(tg - prev).max())))
        path += [prev + (tg - prev) * (j + 1) / k for j in range(k)]; keep.append(len(path) - 1); prev = tg
    return simulate(xs, ys, zs, mask, np.array(path), nu)[0][keep]

def fill(M):                                         # unknown cells take the nearest known value
    out = M.copy()
    for i, m in enumerate(M):
        bad = ~np.isfinite(m)
        if bad.any() and not bad.all(): j = ndimage.distance_transform_edt(bad, return_indices=True)[1]; out[i] = m[tuple(j)]
    return np.nan_to_num(out)

rows = []; t0 = time.time()
for f in sorted(glob.glob(f"{W}/page/data/*.json")):
    m = json.load(open(f)); s = m["session"]; nu_, nv, n, G = m["nu"], m["nv"], m["n"], m["cell"]; N = nu_ * nv
    raw = np.fromfile(f[:-5] + ".bin", np.int8).reshape(5, n, N); blk = {k: np.where(raw[i] == -128, np.nan, raw[i] * m["q"]) for i, k in enumerate(m["blocks"][:4])}; src = raw[4]
    pid, hold, dep = np.array(m["pid"]), np.array(m["hold"]), np.array([x or 0 for x in m["dep"]]); depp = np.array(m["dep_pred"]); up, vp = np.array(m["u"]), np.array(m["v"])
    fr = [int(np.flatnonzero((pid == k) & (hold == 1))[len(np.flatnonzero((pid == k) & (hold == 1))) // 2]) for k in np.unique(pid[(pid >= 2) & (hold == 1)]) if ((pid == k) & (hold == 1)).sum() >= 6]
    fr = [i for i in fr if dep[i] > 3]
    # grid: label cell centres plus the sponge edges; coordinates relative to the film centre are not needed with a mask
    ug = (np.arange(nu_) + 0.5) * G - nu_ * G / 2; vg = (np.arange(nv) + 0.5) * G - nv * G / 2
    xs = np.r_[-HALF[0], ug, HALF[0]]; ys = np.r_[-HALF[1], vg, HALF[1]]; zs = np.linspace(0, THICK[s[0]], 13); nx, ny = len(xs), len(ys)
    inner = np.zeros((ny, nx), bool); inner[1:-1, 1:-1] = True; inner = inner.ravel()
    to_plane = lambda M: (lambda P: (P.__setitem__((slice(None), inner), M), P)[1])(np.zeros((len(M), nx * ny)))
    L = blk["label"][fr]; S_ = src[fr]; foot = (src[max(fr, key=lambda i: dep[i])] == 2)            # cells under the indenter at the deepest hold
    uu, vv = np.meshgrid(ug, vg); patch = ((np.abs(uu - FILM[0]) <= 44) & (np.abs(vv - FILM[1]) <= 44)).ravel()
    # the footprint moved to the estimated centre (blind): shift by whole cells
    def shifted(i): return ndimage.shift(foot.reshape(nv, nu_).astype(float), [round((vp[i] - m["uv"][1]) / G), round((up[i] - m["uv"][0]) / G)], order=0).ravel() > 0.5
    runs = {}; od = np.argsort(dep[fr]); back = np.argsort(od); frs = [fr[i] for i in od]          # holds from shallow to deep
    runs["MPM punch, true depth and position"] = follow(xs, ys, zs, to_plane(foot[None])[0] > 0, to_plane(np.where(foot, dep[frs][:, None], 0.0)), NU)[:, inner][back]
    con = depp > 1; du, dv = (np.median(up[con]) - m["uv"][0], np.median(vp[con]) - m["uv"][1]) if con.any() else (0, 0)   # one footprint position per session
    fp = ndimage.shift(foot.reshape(nv, nu_).astype(float), [round(dv / G), round(du / G)], order=0).ravel() > 0.5; fp = fp if fp.any() else foot
    ob = np.argsort(depp[fr]); bb = np.argsort(ob)
    runs["MPM punch, depth and position from the film"] = follow(xs, ys, zs, to_plane(fp[None])[0] > 0, to_plane(np.where(fp, depp[[fr[i] for i in ob]][:, None], 0.0)), NU)[:, inner][bb]
    for nm, key in (("MPM, film area driven by the true map", "label"), ("MPM, film area driven by the blind prediction", "blind")):
        runs[nm] = follow(xs, ys, zs, to_plane(patch[None])[0] > 0, to_plane(np.where(patch, -fill(blk[key][frs]), 0.0)), NU)[:, inner][back]
    cand = {k: v for k, v in runs.items()}; cand["template, blind (page)"] = blk["blind"][fr]; cand["template, known (page)"] = blk["known"][fr]; cand["zero"] = np.zeros_like(L)
    reg = {"under": S_ == 2, "dent": (S_ == 1) & (L < -2), "outer": (S_ == 1) & (L >= -2), "band": S_ == 3, "all": S_ != 0,
           "dent outside the film": (S_ == 1) & (L < -2) & ~patch, "outer outside the film": (S_ == 1) & (L >= -2) & ~patch}
    for k, P in cand.items():
        E = np.abs(P - L); rows.append(dict(session=s, method=k, frames=len(fr), **{r: float(np.nanmean(E[mk])) if mk.any() else np.nan for r, mk in reg.items()}))
    print(f"{s}: {len(fr)} holds ({time.time()-t0:.0f}s)", flush=True)
import pandas as pd
T = pd.DataFrame(rows); order = list(dict.fromkeys(T.method)); R = T.groupby("method")[list(reg)].mean().loc[order]
print(f"\n== mean abs error (mm) over {T.session.nunique()} sessions, one frame per hold, Poisson ratio {NU} =="); print(R.round(2).to_string())
T.to_csv(f"{W}/mpm_test_nu{NU}.csv", index=False); json.dump(R.round(3).to_dict(orient="index"), open(f"{W}/mpm_test_nu{NU}.json", "w"), indent=1)
