"""Build a self-contained private replay from held-out positions. No fitting here."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from mask import footprint

from learn import ROOT, RUN, causal, group, load, positions, predict, session
from physics import amplitude, basis, forward, mode, stream

SITE = Path("site")
MEDIA = Path("../runs/controls-v3/site")


def export(name):
    xy = positions(ROOT / "README.md")[name]
    assert group(xy) == "test"
    m = json.loads((RUN / "metrics.json").read_text())
    params = json.loads((RUN / "physics.json").read_text())[name[0]]
    model, _ = load(m["chosen"])
    ids, t, x, f, _ = session(name)
    full, ctrl = predict(model, torch.tensor(causal(x, t)))
    full = full.numpy()
    ctrl = ctrl.numpy()
    phi, area = mode(xy, params["length"])
    cams = []
    if name.startswith("B"):
        media = json.loads((MEDIA / "media.json").read_text())
        obs = media["observed"][name]
        zs = (
            np.fromfile(MEDIA / obs["file"], dtype="<i2")
            .reshape(-1, 2025)
            .astype(float)
        )
        zs[zs == -32768] = np.nan
        zs /= 100
        ii = np.searchsorted(ids, obs["ids"])
        assert np.array_equal(ids[ii], obs["ids"])
        for serial in media["cameras"]:
            clip = media["sessions"][name][serial]["clip"]
            if clip["ids"] != obs["ids"]:
                continue
            shutil.copyfile(MEDIA / clip["file"], SITE / clip["file"])
            cams.append({"camera": serial, "file": clip["file"], "fps": clip["fps"]})
    else:
        tt, ff, z = stream(name, xy)
        rows = np.isfinite(ff)
        ii = np.searchsorted(t, tt[rows])
        zs = z[rows]
    zs[:, footprint("A1", xy)] = np.nan
    assert len(ii) == len(zs) and np.all(np.isfinite(f[ii]))
    sim = forward(t, np.nan_to_num(f), area, params["k"], params["tau"])
    d = amplitude(zs, phi)
    reaction = (basis(t[ii], d, area, params["tau"]) @ params["k"]).clip(0)
    err = np.abs(full[ii] - zs)
    file = SITE / (name + ".bin")
    np.rint(
        100
        * np.concatenate([full[ii], np.nan_to_num(zs, nan=-327.68), ctrl[ii]], axis=1)
    ).clip(-32768, 32767).astype("<i2").tofile(file)

    def values(arr):
        return np.round(arr.astype(float), 4).tolist()

    info = {
        "name": name,
        "files": cams,
        "xy": xy,
        "area": area,
        "axis": 45,
        "n": m["chosen"],
        "binary": file.name,
        "ids": ids[ii].tolist(),
        "time": values(t[ii]),
        "adc": values(x[ii]),
        "force": values(f[ii]),
        "reaction": values(reaction),
        "mode": values(phi),
        "sim": values(sim[ii]),
        "depth": values(d),
        "mae": values(np.nanmean(err, axis=1)),
        "visible": values(np.isfinite(zs).mean(1)),
        "dent": float(np.mean(err[zs > 1])),
        "material": params,
    }
    print(name, len(ii), len(cams), float(np.nanmean(err)), info["dent"], flush=True)
    return info


if __name__ == "__main__":
    torch.set_num_threads(2)
    SITE.mkdir(exist_ok=True)
    clips = [
        export(n) for n in ("B_A1_r2-right", "B_A1_r4c3-single", "A_A1_gap-center")
    ]
    data = {"clips": clips, "metrics": json.loads((RUN / "metrics.json").read_text())}
    (SITE / "data.json").write_text(json.dumps(data, allow_nan=False))
