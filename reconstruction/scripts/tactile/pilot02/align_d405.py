"""Step 2: estimate a rigid correction of D405 ...754 so its surface matches D405 ...845
(the two disagree by a ~5 deg tilt with the shipped poses). Output d405_754_correction.json."""
import json, numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation as Rot
from d405_lib import *
d = pd.read_csv(SHARE + "/frames_aligned.csv")
hold = lambda p: d.index[(d.press == p) & (d.phase == "hold")].values
frames = [10, 30] + [int(hold(p)[k]) for p in (5, 7, 9, 11) for k in (15, 40)]
test = [int(hold(p)[30]) for p in (4, 6, 8, 10)]
c0, c1 = load_cal(SERIALS[0]), load_cal(SERIALS[1])
def load(frs):
    out = []
    for k in frs:
        P0, _, _ = world_points(read_depth(SERIALS[0], d[f"d405_{SERIALS[0]}_file"][k]), c0)
        P0 = P0[(P0[:, 2] > 15) & (P0[:, 2] < 60) & (P0[:, 0] > X0) & (P0[:, 0] < X1) & (P0[:, 1] > Y0) & (P0[:, 1] < Y1)][::23]
        P1, _, _ = world_points(read_depth(SERIALS[1], d[f"d405_{SERIALS[1]}_file"][k]), c1)
        out.append((P0, height_map(P1, 15, 60)))
    return out
C = np.array([50., -55., 40.])
def resid(p, data):
    R = Rot.from_rotvec(p[:3]).as_matrix(); r = []
    for P0, H1 in data:
        Q = (P0 - C) @ R.T + C + p[3:]
        h = map_coordinates(np.nan_to_num(H1, nan=-999), [(Q[:, 1] - Y0) / CELL - .5, (Q[:, 0] - X0) / CELL - .5], order=1, mode="nearest")
        e = Q[:, 2] - h; e[(h < 0) | (np.abs(e) > 15)] = 0; r.append(e)
    return np.concatenate(r)
tr, te = load(frames), load(test)
stat = lambda p, data: (lambda e: (round(float(np.median(e)), 2), round(float(np.median(np.abs(e - np.median(e)))), 2), round(float(np.percentile(np.abs(e), 90)), 2)))(resid(p, data)[resid(p, data) != 0])
p0 = np.zeros(6); print("before: train", stat(p0, tr), "test", stat(p0, te), "(median, MAD, p90|e| mm)")
s = least_squares(resid, p0, args=(tr,), loss="soft_l1", f_scale=1.0, x_scale=[.01, .01, .01, 1, 1, 1])
p = s.x; print("after:  train", stat(p, tr), "test", stat(p, te)); print("rotation deg", np.degrees(p[:3]).round(2), "|rot|", np.degrees(np.linalg.norm(p[:3])).round(2), "shift mm", p[3:].round(2))
json.dump({"note": "X_corrected = R @ (X_world - C) + C + t, applied to world points of D405 262122272754", "R": Rot.from_rotvec(p[:3]).as_matrix().tolist(), "C": C.tolist(), "t": p[3:].tolist(), "rotvec_deg": np.degrees(p[:3]).tolist(),
           "before_test_median_mad_p90_mm": stat(p0, te), "after_test_median_mad_p90_mm": stat(p, te)}, open(os.path.join(HERE, "d405_754_correction.json"), "w"), indent=1)
