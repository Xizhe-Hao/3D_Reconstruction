"""One-mode foundation for A1. mm, s, N. Parameters describe an assembly, not bulk E."""

import json

import numpy as np
from campaign import group, positions
from mask import footprint
from scipy.optimize import nnls
from scipy.sparse import diags, eye, kronsum
from scipy.sparse.linalg import spsolve

from learn import OUT, ROOT, RUN, fields, session


def mode(xy, length):
    # Minimize sum(u²) + length² sum(|grad u|²); flat contact, free boundary.
    n = 45
    line = diags(
        [-np.ones(n - 1), np.r_[1, np.full(n - 2, 2), 1], -np.ones(n - 1)], [-1, 0, 1]
    )
    stiffness = (eye(n * n) + kronsum(line, line) * (length / 2) ** 2).tocsr()
    punch = footprint("A1", xy, 0.0)
    if not punch.any():
        raise ValueError("outside grid")
    phi = np.ones(n * n)
    free = ~punch
    phi[free] = spsolve(
        stiffness[free][:, free], -stiffness[free][:, punch] @ phi[punch]
    )
    return phi, float(4 * phi @ (stiffness @ phi))


def amplitude(z, phi):
    ok = np.isfinite(z)
    denom = ok @ (phi**2)
    if np.any(denom < 1e-6):
        raise ValueError("unobservable displacement")
    return np.maximum(0, (np.nan_to_num(z) @ phi) / denom)


def basis(t, d, area, tau):
    state = 0.0
    q = np.zeros(len(t))
    for i in range(1, len(t)):
        decay = np.exp(-(t[i] - t[i - 1]) / tau)
        state = decay * state + (1 - decay) * d[i]
        q[i] = state
    return area * np.column_stack([d, d**3, d - q])


def forward(t, load, area, k, tau):
    # Same exponential update as basis(), plus a monotone scalar contact solve.
    q = 0.0
    out = []
    for i, f in enumerate(load):
        a = np.exp(-(t[i] - t[i - 1]) / tau) if i else 1.0
        lo, hi = 0.0, 80.0
        for _ in range(22):
            d = (lo + hi) / 2
            if k[0] * d + k[1] * d**3 + k[2] * a * (d - q) < max(f, 0) / area:
                lo = d
            else:
                hi = d
        q = a * q + (1 - a) * d
        out.append(d)
    return np.array(out)


def stream(name, xy):
    ids, t, _, f, _ = session(name)
    with np.load(OUT / (name + ".npz")) as data:
        i = np.searchsorted(ids, data["ids"])
        z = data["drop"]
    valid = np.isfinite(z).mean(1) > 0.25
    return t[i][valid], f[i][valid], z[valid]


def fit(material):
    pos = positions(ROOT / "README.md")
    entries = {}
    dense = {}
    for name, xy in pos.items():
        if not name.startswith(material + "_A1_"):
            continue
        if (OUT / (name + ".npz")).exists():
            dense[name] = stream(name, xy)
        if group(xy) != "train":
            continue
        maps = fields(name, xy)
        if not maps:
            continue
        ids, _, _, f, _ = session(name)
        z = np.stack([maps[k] for i, k in enumerate(ids) if k in maps and f[i] > 2])
        entries[name] = z

    def error(length):
        mse = []
        for name, z in entries.items():
            phi, _ = mode(pos[name], length)
            pred = amplitude(z, phi)[:, None] * phi
            mse.append(np.nanmean((z - pred) ** 2))
        return float(np.mean(mse))

    losses = {l: error(l) for l in np.arange(4.0, 38.0, 1.0)}
    length = min(losses, key=losses.get)
    pools = {}
    for name, (t, f, z) in dense.items():
        phi, area = mode(pos[name], length)
        d = amplitude(z, phi)
        pools[name] = (t, f, d, area)
    training = [n for n in dense if group(pos[n]) == "train"]

    def regression(tau):
        x = []
        y = []
        for name in training:
            t, f, d, area = pools[name]
            use = np.isfinite(f) & (f > 0.3)
            x.append(basis(t, d, area, tau)[use])
            y.append(f[use])
        x, y = np.vstack(x), np.concatenate(y)
        scale = np.linalg.norm(x, axis=0).clip(min=1e-9)
        k, loss = nnls(x / scale, y)
        return float(loss), k / scale, len(y)

    candidates = [(regression(tau), float(tau)) for tau in np.geomspace(1.7, 100, 40)]
    (loss, k, n), tau = min(candidates, key=lambda p: p[0][0])
    tests = {}
    for name, (t, f, d, area) in pools.items():
        valid = (f > 1) & np.isfinite(f)
        calc = np.maximum(0, basis(t, d, area, tau) @ k)
        dsim = forward(t, np.nan_to_num(f), area, k, tau)
        phi, _ = mode(pos[name], length)
        z = dense[name][2]
        err = np.abs(dsim[:, None] * phi - z)
        tests[name] = {
            "split": group(pos[name]),
            "loaded": int(valid.sum()),
            "force_mae_N": float(np.mean(abs(calc - f)[valid])),
            "dent_mae_mm": float(np.mean(err[valid[:, None] & (z > 1)])),
        }
    return {
        "length": length,
        "k": k.tolist(),
        "tau": tau,
        "training": training,
        "shape_sessions": list(entries),
        "frames": n,
        "rmse_N": loss / n**0.5,
        "tests": tests,
    }


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True)
    report = {m: fit(m) for m in "AB"}
    (RUN / "physics.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    print(report)
