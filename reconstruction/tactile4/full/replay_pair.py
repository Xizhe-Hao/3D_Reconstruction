"""Save a paired replay with the same predicted surface and the prior calibration."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from body_export import save
from body_fit import drive_field


def pair(row, vol, site, priors, report):
    name = row["name"]
    m = vol[name]
    c = priors[name[0]]["chosen"]
    m["nu"] = c["nu"]
    row["material"] = c
    raw = np.fromfile(site / row["binary"], dtype="<i2").reshape(len(row["ids"]), -1)
    pred = raw[:, :2025].astype("f") / 100
    obs = raw[:, 2025:4050].astype(float)
    obs[obs == -32768] = np.nan
    g = [np.array(m[q], dtype=float) for q in "xyz"]
    drive = drive_field(*g[:2], pred)
    for method in ["net", "phys"]:
        for key in ["grid", "file"]:
            m[method][key] = "prior-" + m[method][key]
        save(site, row, m, method, g, drive, c)
    row["combinedMae"] = np.nanmean(
        abs(pred + np.array(row["shift"])[:, None] - obs / 100), axis=1
    ).tolist()


def main():
    site = Path("site/replay")
    meta = json.loads(Path(site / "data.json").read_text())
    vol = json.loads(Path(site / "volume.json").read_text())
    priors = json.loads(Path("../foam-pilot/body/run/full_fit.json").read_text())
    report = json.loads(Path("site/report.json").read_text())
    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(pair, r, vol, site, priors, report) for r in meta["clips"]]
        for job in jobs:
            job.result()
    for r in meta["comparison"]["detail"]:
        r["metrics"]["prior"] = next(
            a for a in report["body"] if a["name"] == r["name"]
        )["methods"]["prior"]
    (site / "prior-data.json").write_text(json.dumps(meta, allow_nan=False))
    (site / "prior-volume.json").write_text(json.dumps(vol, allow_nan=False))


if __name__ == "__main__":
    main()
