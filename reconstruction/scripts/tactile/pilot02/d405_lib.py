"""Shared helpers: D405 depth -> world points -> height map."""
import json, os, sys, cv2, numpy as np
def arg(name, default=None):
    """Value of a '--name value' command-line option."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
CODE = os.path.dirname(os.path.abspath(__file__))          # where these scripts and the page template live
HERE = os.path.abspath(arg("--work", os.getcwd()))         # working folder: holds share/ (the dataset) and receives every output
SHARE = os.path.join(HERE, "share")
SERIALS = ["262122272754", "427622272845"]

def load_cal(serial):
    c = json.load(open(os.path.join(SHARE, "calibration", f"d405_world_{serial}.json")))
    # NOTE: the calibration file stores 1280x720 intrinsics; the recording is 848x480,
    # so take the intrinsics of the recorded stream from d405_<serial>/d455.json.
    K = json.load(open(os.path.join(SHARE, f"d405_{serial}", "d455.json")))["depth_intrinsics"]
    return dict(fx=K["fx"], fy=K["fy"], cx=K["ppx"], cy=K["ppy"],
                R=np.array(c["R_world_to_depth"]), t=np.array(c["t_world_to_depth"]), raw=c)

def read_depth(serial, stem):
    p = os.path.join(SHARE, f"d405_{serial}", "depth", f"{int(stem):09d}.png")
    z = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    return None if z is None else z.astype(np.float32) * 0.1  # mm

def world_points(z, cal, zmin=40, zmax=600):
    v, u = np.nonzero((z > zmin) & (z < zmax))
    d = z[v, u]
    X = np.stack([(u - cal["cx"]) / cal["fx"] * d, (v - cal["cy"]) / cal["fy"] * d, d], 1)
    return (X - cal["t"]) @ cal["R"], u, v

# height-map grid (world mm), covers the sponge top
X0, X1, Y0, Y1, CELL = -20.0, 140.0, -170.0, 60.0, 2.0
NX, NY = int((X1 - X0) / CELL), int((Y1 - Y0) / CELL)

def height_map(P, zlo=10.0, zhi=70.0, min_pts=3):
    """Median z per 2 mm cell of points with zlo<z<zhi. NaN where fewer than min_pts points."""
    m = (P[:, 2] > zlo) & (P[:, 2] < zhi) & (P[:, 0] >= X0) & (P[:, 0] < X1) & (P[:, 1] >= Y0) & (P[:, 1] < Y1)
    P = P[m]
    H = np.full(NX * NY, np.nan, np.float32)
    if len(P) == 0: return H.reshape(NY, NX)
    idx = ((P[:, 1] - Y0) / CELL).astype(np.int64) * NX + ((P[:, 0] - X0) / CELL).astype(np.int64)
    o = np.lexsort((P[:, 2], idx)); idx = idx[o]; z = P[o, 2]
    b = np.flatnonzero(np.r_[True, idx[1:] != idx[:-1], True]); n = np.diff(b)
    ok = n >= min_pts
    H[idx[b[:-1]][ok]] = z[(b[:-1] + n // 2)[ok]]
    return H.reshape(NY, NX)
