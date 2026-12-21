"""Fused D405 height maps for every tactile frame of every session (the deformation labels).

  python build_maps.py --src <.../Data/1215 on the Drive mount> --data <local small files> --out <folder>
                       [--zips <local folder to keep downloaded zips>] [--loose-step 3] [session ...]
A zipped session is first copied whole to --zips (sequential reads are far faster through the Drive mount than
per-image reads) and read from there; a loose session is read image by image, every --loose-step-th frame.
Writes <out>/<session>.npz: H[n, ny, nx] float16 height in mm (NaN = unseen), frames[n], ncam[n], roi, cell.
Sessions whose npz exists are skipped, so the script can be restarted.
"""
import os, sys, glob, time, shutil, zipfile, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import presslib as L

def arg(n, d=None): return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
SRC, DATA, OUT = arg("--src"), os.path.abspath(arg("--data")), os.path.abspath(arg("--out"))
ZIPS = arg("--zips"); DISK = arg("--disk")       # --disk <folder of unpacked sessions>: read every frame from there
STEP = int(arg("--loose-step", "3"))
ROI, CELL = (-30.0, 180.0, -180.0, 70.0), 2.0
_g = {}

def _init(root, s):
    W = L.load_worlds(DATA + "/calibration")
    _g["cams"] = {k: L.Camera(W[k], 2) for k in L.SERIALS}; _g["src"] = L.Source(root, s, os.path.join(DISK, s) if DISK else None)

def _one(f):
    H, hs = L.fuse(_g["src"], _g["cams"], int(f), ROI, CELL, per_camera=True)
    if H is None: return f, None, 0
    return f, H.astype(np.float16), len(hs)

def local_root(s):
    """Make a zipped session local, return the folder to read it from; None for a loose session.

    Default: read the zip once front to back through the Drive mount. Drive for desktop then keeps it in its
    local cache and the per-image reads that follow are fast. With --zips the zip is copied there instead
    (this doubles the disk use, because Drive caches what was read as well)."""
    z = os.path.join(SRC, "press_20261214_four_d405_zips", "sessions", s + ".zip")
    if not os.path.isfile(z): return None
    t = time.time()
    if not ZIPS:
        with open(z, "rb") as a:
            while a.read(32 << 20): pass
        print(f"  read {os.path.getsize(z)/1e9:.1f} GB in {time.time()-t:.0f}s", flush=True); return SRC
    dst = os.path.join(ZIPS, "press_20261214_four_d405_zips", "sessions", s + ".zip"); os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not (os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(z)):
        with open(z, "rb") as a, open(dst + ".part", "wb") as b: shutil.copyfileobj(a, b, 32 << 20)
        os.replace(dst + ".part", dst); print(f"  copied {os.path.getsize(dst)/1e9:.1f} GB in {time.time()-t:.0f}s", flush=True)
    return ZIPS

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    allnames = sorted(os.listdir(DATA + "/sessions"))
    zipped = lambda a: os.path.isfile(os.path.join(SRC, "press_20261214_four_d405_zips", "sessions", a + ".zip"))
    todo = [a for a in sys.argv[1:] if a in allnames] or sorted(allnames, key=lambda a: (not DISK and not zipped(a), a[0] != "B", a))  # zips first
    for s in todo:
        out = os.path.join(OUT, s + ".npz")
        if os.path.isfile(out): continue
        t0 = time.time(); print(s, flush=True)
        try:
            root = DISK or local_root(s); frames = pd.read_csv(f"{DATA}/sessions/{s}/sensor_raw.csv").frame_index.values
            if root is None: frames = frames[::STEP]
            with Pool(9 if DISK else 6 if root else 24, _init, (root or SRC, s)) as pool: r = pool.map(_one, frames, chunksize=4)
        except Exception as e:
            print("  FAILED", repr(e), flush=True); continue
        r = [x for x in r if x[1] is not None]
        np.savez_compressed(out + ".tmp.npz", H=np.stack([x[1] for x in r]), frames=np.array([x[0] for x in r]), ncam=np.array([x[2] for x in r], np.uint8),
                            roi=np.array(ROI), cell=CELL)
        os.replace(out + ".tmp.npz", out)
        print(f"  {len(r)} frames in {time.time()-t0:.0f}s, free {shutil.disk_usage(OUT).free/1e9:.0f} GB", flush=True)
        if shutil.disk_usage(OUT).free < 40e9: sys.exit("less than 40 GB free: stopped")
