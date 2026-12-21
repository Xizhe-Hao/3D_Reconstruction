"""Publish continuous test-only artifacts. Keep the previous site untouched."""

import gzip
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from evaluate_body import predict
from signals_body import axes, meta

OUT = Path("site")
SOURCE = Path(__file__).resolve().parent.parent
CONTACT = Path(os.environ["PRE"]) / "site"
FULL = Path(os.environ["REF"]) / "site/replay"


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")))


def static():
    for dirname in ["vendor", "play"]:
        shutil.copytree(FULL / dirname, OUT / dirname, dirs_exist_ok=True)
    shutil.copy(SOURCE / "foam/material.js", OUT)
    scans = json.loads((CONTACT / "scans.json").read_text())
    names = [n for n, r in meta().items() if r["part"] == "test"]
    dump("scans.json", {n: scans[n] for n in names})
    for n in names:
        for s in ("-albedo.png", "-wall.f32", "-height.f32"):
            shutil.copy(CONTACT / (n + s), OUT)
    data = json.loads((FULL / "data.json").read_text())
    volume = json.loads((FULL / "volume.json").read_text())
    mat = json.loads(Path("run/materials.json").read_text())
    clips = []
    for clip in data["clips"]:
        n = clip["name"]
        assert n in names
        shutil.copy(FULL / (n + "-coverage.png"), OUT)
        for item in clip["files"]:
            shutil.copy(FULL / item["file"], OUT)
        best = mat[n[0]][0]
        volume[n]["nu"] = best["nu"]
        volume[n]["z"] = axes(n)[2].tolist()
        clips.append(
            {"name": n, "ids": clip["ids"], "files": clip["files"], "material": best}
        )
    dump("volume.json", volume)
    dump("data.json", {"clips": clips})
    # Reuse the verified mesh and orbit controls. Reduce tessellation for continuous playback.
    scene = (SOURCE / "contact/scene.js").read_text()
    scene = (
        scene.replace("na = 512", "na = 256")
        .replace("nr = 134", "nr = 96")
        .replace(
            "Math.min(2, window.devicePixelRatio)",
            "Math.min(1.5, window.devicePixelRatio)",
        )
    )
    scene = scene.replace(
        "mesh.material.map = photo ? tex : null;\n    mesh.material.needsUpdate = true;",
        "if(Boolean(mesh.material.map)!==photo){mesh.material.map=photo?tex:null;mesh.material.needsUpdate=true;}",
    )
    (OUT / "scene.js").write_text(scene)
    page = OUT / "play/index.html"
    html = page.read_text()
    i = html.index('<div class="tabs">')
    j = html.index("</div>", i)
    html = (
        html[:i]
        + '<div class="tabs"><a href="../">统计数据</a><a href="../#test">测试重建</a><span>Playground</span>'
        + html[j:]
    )
    html = html.replace(
        "本页使用全量拟合的材料参数。",
        "本页使用连续帧拟合的平衡模量、等效泊松比和表层参数。交互使用准静态解，不含离线松弛项。",
    )
    page.write_text(html)
    for suffix in [".html", ".css", ".js"]:
        for p in Path("src").glob("*" + suffix):
            shutil.copy(p, OUT)


def pack(n):
    torch.set_num_threads(1)
    assert meta()[n]["part"] == "test"
    mode = json.loads(Path("run/selected.json").read_text())["model"]
    with (
        np.load("obs/" + n + ".npz") as o,
        np.load("fit/" + n + ".npz") as fit,
        np.load("learning/" + n + ".npz") as l,
        np.load("cache/" + n + ".npz") as c,
        np.load("dense/" + n + ".npz") as d,
    ):
        assert np.array_equal(l["ids"], fit["ids"])
        if mode == "previous":
            from contact_field import features, field

            outer, edge = [
                c["tm"] @ field(features(n, o["xy"], o["bb"], k)[0], k)
                for k in ["outer", "edge"]
            ]
        else:
            outer, edge = predict(n, c, o, fit, mode)
        p = c["p"]
        load = l["load"]
        ids = l["ids"]
        y = l["y"].astype("f")
        x = l["x"][:, 0]
        t = c["t"]
        a = d["outer"].astype("f")
        b = d["edge"].astype("f")
        idx = {}
        for file, fields in [
            (
                "seq",
                {
                    "p": p,
                    "y": y,
                    "outer": outer,
                    "edge": edge,
                    "wall": b,
                    "adc": np.sinh(x) * 500,
                },
            ),
            ("mpm", {"disp": fit["disp"]}),
        ]:
            with gzip.open(OUT / f"{n}.{file}", mode="wb", compresslevel=3) as fp:
                for key, v in fields.items():
                    scale = 1 if key == "adc" else 50
                    idx[key] = [fp.tell() // 2, v[0].size, scale]
                    q = np.nan_to_num(
                        np.rint(v.astype("f") * scale).clip(-32767, 32767), nan=-32768
                    ).astype("<i2")
                    fp.write(q.tobytes())

        def rnd(v):
            return [round(float(z), 4) if np.isfinite(z) else None for z in v]

        return {
            "ids": ids.tolist(),
            "t": rnd(t),
            "xy": o["xy"].tolist(),
            "H": float(-axes(n)[2][0]),
            "axes": [v.tolist() for v in axes(n)],
            "f": rnd(load),
            "reaction": rnd(fit["force"]),
            "index": idx,
            "max": rnd(p.max(1)),
            "error": rnd(np.nanmean(abs(p - y), 1)),
            "outer": rnd(np.nanmean(abs(outer - a), 1)),
            "edge": rnd(np.nanmean(abs(edge - b), 1)),
        }


if __name__ == "__main__":
    import sys

    if "--static" in sys.argv:
        static()
    else:
        report = json.loads(Path("run/report.json").read_text())
        names = list(report["test"]["sessions"])
        with ProcessPoolExecutor(5) as pool:
            sessions = dict(zip(names, pool.map(pack, names)))
        dump("cases.json", sessions)
        dump(
            "metrics.json",
            {
                **{
                    part: {
                        k: r[k] for k in ["frames", "loaded", "positions", "metrics"]
                    }
                    for part in ["train", "val", "test"]
                    for r in [report[part]]
                },
                "chosen": report["chosen"],
                "size": report["size"],
                "counts": report["counts"],
                "material": {k: v[0] for k, v in report["materials"].items()},
                "perCase": report["test"]["sessions"],
            },
        )
        print(len(names), sum(len(q["t"]) for q in sessions.values()))
