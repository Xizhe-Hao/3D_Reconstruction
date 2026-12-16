"""Step 1: every frame, both D405s -> world height map (2 mm cells). Output heightmaps.npz."""
import numpy as np, pandas as pd, time
from multiprocessing import Pool
from d405_lib import *

def work(a):
    s, stem, ok = a
    if not ok: return np.full((NY, NX), np.nan, np.float32)
    z = read_depth(s, stem)
    if z is None: return np.full((NY, NX), np.nan, np.float32)
    P, _, _ = world_points(z, CAL[s]); return height_map(P)

CAL = {s: load_cal(s) for s in SERIALS}
if __name__ == "__main__":
    d = pd.read_csv(SHARE + "/frames_aligned.csv"); t = time.time(); out = []
    with Pool(8) as p:
        for s in SERIALS:
            jobs = [(s, int(a), int(b)) for a, b in zip(d[f"d405_{s}_file"], d[f"d405_{s}_ok"])]
            out.append(np.stack(p.map(work, jobs, chunksize=16))); print(s, out[-1].shape, round(time.time() - t), "s", flush=True)
    np.savez_compressed(os.path.join(HERE, "heightmaps.npz"), H=np.stack(out).astype(np.float16), serials=SERIALS, grid=[X0, X1, Y0, Y1, CELL])
