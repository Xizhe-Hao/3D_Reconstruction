"""Shared helpers for the share_d405_4x4 dataset (2026-12-07). The download is split in parts; find() resolves a relative path."""
import os, sys, glob, json, numpy as np, pandas as pd

def arg(name, default=None):
    """Value of a '--name value' command-line option."""
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

CODE = os.path.dirname(os.path.abspath(__file__))          # where these scripts and the page template live
HERE = os.path.abspath(arg("--work", os.getcwd()))         # working folder: every output is written here
os.makedirs(HERE, exist_ok=True); os.chdir(HERE)
# --data: the dataset. Either the share_d405_4x4 folder itself, or a folder holding the unzipped download
# parts (<part>/share_d405_4x4/...). Default: <work>/data.
DATA = os.path.abspath(arg("--data", os.path.join(HERE, "data")))
PARTS = (([DATA] if os.path.isdir(os.path.join(DATA, "sessions")) else []) + sorted(glob.glob(os.path.join(DATA, "share_d405_4x4")))
         + sorted(glob.glob(os.path.join(DATA, "*", "share_d405_4x4"))))
if not PARTS: sys.exit(f"No share_d405_4x4 data under {DATA}; pass --data <folder>")
SESSIONS = ["group1_row1_left", "group2_row1_right", "group3_row2_right", "group4_row2_left", "group5_row3_right",
            "group6_row3_left", "group7_row4_right", "group8_row4_left", "optional_row1_middle_20261206"]
SERIALS = ["262122272754", "427622272845", "427622273990"]
PADS = [f"r{r}c{c}" for r in range(1, 5) for c in range(1, 5)]

def find(rel):
    for p in PARTS:
        f = os.path.join(p, rel)
        if os.path.isfile(f) and os.path.getsize(f) > 0: return f
    return None

def load_session(s):
    """Tactile frames joined with force labels. resp = baseline - adc (counts), baseline = median of first 5 s."""
    d = pd.read_csv(find(f"sessions/{s}/sensor_raw.csv"))
    f = find(f"sessions/{s}/force_alignment/force_labels.csv")
    if f is not None:
        d = d.merge(pd.read_csv(f).drop(columns=["host_received_ns"]), on="frame_index", how="left")
    else:
        d["time_s"] = (d.host_received_ns - d.host_received_ns.iloc[0]) / 1e9
        for c in ("load_N", "travel_mm", "sink_mm"): d[c] = np.nan
    adc = d[[p + "_adc12" for p in PADS]].values.astype(float)
    base = np.median(adc[d.time_s.values < 5], 0)
    return d, base - adc, base
