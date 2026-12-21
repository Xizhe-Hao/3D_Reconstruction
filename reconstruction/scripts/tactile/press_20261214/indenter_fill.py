"""Deformation under the indenter, written from its geometry (press_20261214).

The D405s cannot see the sample under the indenter: the cells there show the indenter itself or nothing.
But the indenter is rigid, so while it presses, the sample surface under it has the indenter's shape, at a
depth the test frame gives:

    indentation = crosshead travel - travel at which the indenter touched the sample

This module writes that into a deformation map (height minus unpressed height, mm, negative = pressed in)
and joins it to the measured surface around. It works on any regular grid, the world maps of build_maps.py
as well as the sponge-frame grid of deform.py: positions are given in the coordinates of the grid.

    tc, info   = contact_travel(travel_mm, load_N, time_s)          # once per session
    where      = locate(D_before_contact, x, y, "A1", prior=(70, -78))   # once per session: centre, angle
    D2, source = fill(D, x, y, "A1", where["centre"], where["angle"], travel_mm - tc, blocked=where["silhouette"])

x, y are the cell-centre coordinates (2-D arrays, mm), D is one map [ny, nx] or a stack [n, ny, nx], and the
last argument the indentation of each frame (mm; zero or negative = not touching). `source` says where every
value of D2 comes from: MEASURED (camera), WRITTEN (indenter geometry), JOINED (interpolated between the two)
or NONE (still unknown). Keep it next to the labels, so a model can weight or leave out what was not measured.

What is written, and what is not:
  - flat indenters (A*, B*, D*): every cell of the footprint gets -indentation;
  - the hemisphere (C1): the sphere, as far up as it is below the surface around it (the contact patch grows
    with the depth); the rest of its footprint is joined;
  - a `margin` around the footprint is never taken from the cameras: those cells see the indenter's sides;
    nor is any cell near it that stands above the unpressed surface (the holder is wider than some tips);
  - frames in which the indenter does not touch get nothing written. The cells under it are joined from the
    surface around, which is right for a sample that has recovered and slightly too shallow just after a press.

How good it is depends on two numbers. The travel at contact carries over one to one into the written depth
(contact_travel reports the spread of its estimates; expect a few tenths of a mm). The position decides which
cells are written: locate() fits the footprint to what the cameras see of the indenter just before it
touches, and returns how well the two overlap -- look at that number, and at check_picture().

Needs numpy and scipy only (matplotlib for check_picture and the demo):
    python indenter_fill.py --maps <maps dir of build_maps.py> --sessions <.../press_20261214/sessions> --out <dir> [session ...]
"""
import numpy as np
from scipy import ndimage

NONE, MEASURED, WRITTEN, JOINED = 0, 1, 2, 3

# Nominal shapes (README of the dataset), mm. "period" is the rotation that maps the shape onto itself.
SHAPES = {
    "A1": dict(kind="rect", size=(35.0, 10.0), period=180),
    "A2": dict(kind="rect", size=(18.7, 18.7), period=90),
    "A3": dict(kind="triangle", side=28.4, period=120),
    "B1": dict(kind="circles", d=15.0, offsets=(0.0,), period=0),
    "B2": dict(kind="circles", d=21.1, offsets=(0.0,), period=0),
    "B3": dict(kind="circles", d=30.0, offsets=(0.0,), period=0),
    "B4": dict(kind="circles", d=45.0, offsets=(0.0,), period=0),
    "C1": dict(kind="sphere", d=21.1, period=0),
    "D1": dict(kind="circles", d=15.0, offsets=(-10.75, 10.75), period=180),     # two circles of 353 mm2 together
    "D2": dict(kind="circles", d=15.0, offsets=(-21.5, 21.5), period=180),
    "D3": dict(kind="circles", d=15.0, offsets=(-32.25, 32.25), period=180),
}


def footprint(indenter, x, y, centre=(0.0, 0.0), angle=0.0, grow=0.0):
    """Height of the indenter's underside above its lowest point (mm) at every cell; NaN outside the footprint.

    angle (degrees, counter-clockwise from the grid's x axis) turns the indenter's own x axis: the long side of
    the rectangle, the line through the two circles, the direction from the triangle's centre to one corner.
    grow > 0 widens the outline by that many mm (for the margin and for fitting).
    """
    shape = SHAPES[indenter]
    a = np.deg2rad(angle)
    dx, dy = np.asarray(x, float) - centre[0], np.asarray(y, float) - centre[1]
    u, v = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
    rise = np.zeros(u.shape)
    if shape["kind"] == "rect":
        inside = (np.abs(u) <= shape["size"][0] / 2 + grow) & (np.abs(v) <= shape["size"][1] / 2 + grow)
    elif shape["kind"] == "triangle":                       # equilateral, one corner on the +u axis
        inradius = shape["side"] / (2 * np.sqrt(3)) + grow
        inside = np.ones(u.shape, bool)
        for normal in np.deg2rad([60.0, 180.0, 300.0]):     # outward normals of the three sides
            inside &= u * np.cos(normal) + v * np.sin(normal) <= inradius
    elif shape["kind"] == "circles":
        inside = np.zeros(u.shape, bool)
        for offset in shape["offsets"]:
            inside |= (u - offset) ** 2 + v ** 2 <= (shape["d"] / 2 + grow) ** 2
    else:                                                   # sphere: z = R - sqrt(R^2 - r^2) above its lowest point
        radius = shape["d"] / 2
        r2 = u ** 2 + v ** 2
        inside = r2 <= (radius + grow) ** 2
        rise = radius - np.sqrt(np.clip(radius ** 2 - r2, 0.0, None))
    return np.where(inside, rise, np.nan)


def shadow(indenter, x, y, centre=(0.0, 0.0), angle=0.0, grow=0.0):
    """Cells the indenter hides from above: its footprint, and for the twin circles also the bar that joins them
    (the sample between the circles is free, but it is the bar the cameras see there)."""
    hidden = np.isfinite(footprint(indenter, x, y, centre, angle, grow))
    shape = SHAPES[indenter]
    if shape["kind"] == "circles" and len(shape["offsets"]) > 1:
        a = np.deg2rad(angle)
        dx, dy = np.asarray(x, float) - centre[0], np.asarray(y, float) - centre[1]
        u, v = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        hidden |= (u >= min(shape["offsets"])) & (u <= max(shape["offsets"])) & (np.abs(v) <= shape["d"] / 2 + grow)
    return hidden


def contact_travel(travel, load, time=None, threshold=0.3, slow_mm_s=2.0, fit_to=1.5, press_n=2.0, retracted_mm=1.0):
    """Crosshead travel (mm) at which the indenter touches the sample, and how sure that is.

    The load cell is not zeroed the same in every session (offsets of -1 to +1.2 N were seen), so the load is
    first taken relative to its median with the crosshead retracted (travel below retracted_mm). On every
    loading ramp that goes on to at least press_n newtons, the load is then extrapolated back to zero along a
    line through the samples between `threshold` and `fit_to` (the threshold alone would be late by
    threshold / stiffness). Slow ramps (below slow_mm_s; needs `time`) are preferred: on the fast ones the
    crosshead moves 1.5-3 mm per frame and the load label is an average over 0.33 s.
    Returns (travel at contact, dict with the load offset, every estimate, their spread and the ramps used).
    """
    travel, load = np.asarray(travel, float), np.asarray(load, float)
    ok = np.isfinite(travel) & np.isfinite(load)
    idle = ok & (travel < retracted_mm)
    offset = float(np.median(load[idle])) if idle.any() else 0.0
    load = np.where(ok, load - offset, 0.0)
    speed = np.full(len(travel), np.nan)
    if time is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            speed[1:] = np.diff(travel) / np.diff(np.asarray(time, float))
    estimates, speeds = [], []
    rising = np.flatnonzero(ok[1:] & ok[:-1] & (load[1:] > threshold) & (load[:-1] <= threshold) & (np.diff(travel) > 0)) + 1
    for start in rising:
        stop = start
        while stop + 1 < len(load) and ok[stop + 1] and travel[stop + 1] > travel[stop] and load[stop + 1] > threshold:
            stop += 1
        if load[stop] < press_n:                            # noise, not a press
            continue
        seg = np.arange(start - 1, stop + 1)
        seg = seg[load[seg] <= fit_to] if (load[seg] <= fit_to).sum() >= 2 else seg[:2]
        t, f = travel[seg], load[seg]
        slope = np.polyfit(t, f, 1)[0] if np.ptp(t) > 0 else np.nan
        if not np.isfinite(slope) or slope <= 0:
            continue
        estimates.append(float(np.mean(t) - np.mean(f) / slope))
        speeds.append(float(np.nanmedian(speed[seg])) if np.isfinite(speed[seg]).any() else np.nan)
    estimates, speeds = np.array(estimates), np.array(speeds)
    if not len(estimates):
        return np.nan, dict(load_offset_n=offset, estimates=[], used="none", n_used=0, spread=np.nan)
    slow = np.isfinite(speeds) & (speeds < slow_mm_s)
    used = estimates[slow] if slow.any() else estimates
    return float(np.median(used)), dict(load_offset_n=offset, estimates=estimates.round(2).tolist(),
                                        speeds_mm_s=np.round(speeds, 1).tolist(),
                                        used="slow ramps" if slow.any() else "all ramps", n_used=int(len(used)),
                                        spread=float(np.std(used)) if len(used) > 1 else np.nan,
                                        all_median=float(np.median(estimates)))


def silhouette(D_before, x, y, prior, radius=45.0, raise_mm=3.0):
    """The indenter as the cameras see it from above just before contact: cells standing above the sample."""
    cell = float(abs(x[0, 1] - x[0, 0]))
    near = (x - prior[0]) ** 2 + (y - prior[1]) ** 2 <= radius ** 2
    up = np.nan_to_num(D_before, nan=0.0) > raise_mm
    solid = ndimage.binary_fill_holes(ndimage.binary_closing(up & near, iterations=max(1, int(round(3.0 / cell)))))
    solid = ndimage.binary_opening(solid, iterations=max(1, int(round(3.0 / cell))))    # drops cables and stray cells
    labels, n = ndimage.label(solid)
    if n == 0:
        return solid
    sizes = ndimage.sum(solid, labels, range(1, n + 1))
    return labels == 1 + int(np.argmax(sizes))


def locate(D_before, x, y, indenter, prior, search=14.0, grow=1.0, raise_mm=3.0):
    """Centre and angle of the indenter in the grid, fitted to its silhouette just before contact.

    D_before: deformation map (median of the frames in which the indenter is a few mm above the sample -- it
    then shows as cells that stand above the surface). prior: where to look (the indenter axis is fixed in
    the world; in deform.py that is IND). Returns centre, angle, iou (overlap of footprint and silhouette,
    1 = identical), the silhouette's own centroid and the silhouette itself (a mask of the grid: pass it to
    fill() as `blocked`). An iou below about 0.6 means: do not trust it, look, or use consensus().
    """
    seen = silhouette(D_before, x, y, prior, raise_mm=raise_mm)
    if seen.sum() < 4:
        return dict(centre=tuple(prior), angle=0.0, iou=0.0, silhouette_cells=int(seen.sum()), centroid=None, silhouette=seen)
    centroid = (float(x[seen].mean()), float(y[seen].mean()))
    cell = float(abs(x[0, 1] - x[0, 0]))
    period = SHAPES[indenter]["period"]
    best = (-1.0, centroid, 0.0)

    def scan(centres, angles):
        nonlocal best
        for cx, cy in centres:
            for angle in angles:
                inside = np.isfinite(footprint(indenter, x, y, (cx, cy), angle, grow))
                union = (inside | seen).sum()
                iou = (inside & seen).sum() / union if union else 0.0
                if iou > best[0]:
                    best = (float(iou), (float(cx), float(cy)), float(angle))

    span = np.arange(-search, search + 1e-6, cell)
    scan([(centroid[0] + dx, centroid[1] + dy) for dx in span for dy in span if dx * dx + dy * dy <= search ** 2],
         np.arange(0, period, 10.0) if period else [0.0])
    fine = np.arange(-cell, cell + 1e-6, cell / 4)
    scan([(best[1][0] + dx, best[1][1] + dy) for dx in fine for dy in fine],
         best[2] + np.arange(-10, 10.1, 2.0) if period else [0.0])
    angle = best[2] % period if period else 0.0
    return dict(centre=best[1], angle=float(angle), iou=best[0], silhouette_cells=int(seen.sum()), centroid=centroid,
                silhouette=seen)


def fill(D, x, y, indenter, centre, angle, indentation, margin=3.0, reach=14.0, ring=6.0, bulge=1.5, blocked=None):
    """Write the indenter's shape into D where it presses; returns (filled D, source).

    D: [ny, nx] or [n, ny, nx] deformation, NaN where unseen. indentation: mm per frame (travel - contact travel).
    margin: cells this close to the footprint are not taken from the cameras. reach: unseen cells within this
    distance of the footprint are joined between the written and the measured surface. ring: width of the band
    around the margin whose measured level decides how far up a curved indenter is in contact. bulge: a cell
    within reach that stands more than this above the unpressed surface shows the indenter, not the sample.
    blocked: mask of cells never to take from the cameras, e.g. locate()'s silhouette (parts of the holder that
    end up below the unpressed surface in a deep press, such as the bar between the twin circles).
    """
    single = np.ndim(D) == 2
    stack = np.array(D, np.float32, copy=True, ndmin=3)
    depth = np.broadcast_to(np.atleast_1d(np.asarray(indentation, float)), (len(stack),))
    rise = footprint(indenter, x, y, centre, angle)
    under = np.isfinite(rise)
    hidden = shadow(indenter, x, y, centre, angle, margin)
    around = shadow(indenter, x, y, centre, angle, margin + ring) & ~hidden
    cell = float(abs(x[0, 1] - x[0, 0]))
    to_under = ndimage.distance_transform_edt(~under) * cell
    source = np.where(np.isfinite(stack), MEASURED, NONE).astype(np.uint8)
    with np.errstate(invalid="ignore"):
        drop = hidden | ((to_under <= reach) & (stack > bulge))
    if blocked is not None:
        drop = drop | ndimage.binary_dilation(np.asarray(blocked, bool))
    source[drop] = NONE
    stack[drop] = np.nan
    flat = np.nanmax(rise) == 0
    for k in range(len(stack)):
        frame, src = stack[k], source[k]
        if np.isfinite(depth[k]) and depth[k] > 0:
            target = rise - depth[k]
            touching = under.copy()
            if not flat:                                    # as far up the sphere as the surface around it stands
                level = np.nanmedian(frame[around]) if np.isfinite(frame[around]).any() else 0.0
                touching &= target <= min(level, 0.0)
            frame[touching] = target[touching]
            src[touching] = WRITTEN
        known = np.isfinite(frame)
        if not known.any():
            continue
        measured = src == MEASURED
        gap = ~known & (to_under <= reach)
        if not gap.any():
            continue
        if measured.any():
            d_m, (iy, ix) = ndimage.distance_transform_edt(~measured, return_indices=True)
            value_m = frame[iy, ix]
        else:
            d_m, value_m = np.full(frame.shape, np.inf), np.zeros(frame.shape, np.float32)
        written = src == WRITTEN
        if written.any():                                   # between the indenter's edge and the measured surface
            d_w, (jy, jx) = ndimage.distance_transform_edt(~written, return_indices=True)
            weight = np.where(np.isfinite(d_m), d_m / np.maximum(d_w + d_m, 1e-6), 1.0)
            joined = weight * frame[jy, jx] + (1 - weight) * value_m
        elif measured.any():                                # not touching: the surface around, carried inwards
            joined = value_m
        else:
            continue
        frame[gap] = joined[gap]
        src[gap] = JOINED
    return (stack[0], source[0]) if single else (stack, source)


def consensus(found, min_iou=0.6):
    """One centre and angle per indenter from several sessions' locate() results.

    found: {session name "<sponge>_<indenter>_<position>": result of locate()}. The indenter is mounted on the
    test frame, so it sits at the same place in the world in every session it was used in; a session in which
    the fit failed can take the median of the sessions in which it worked. Returns {indenter: dict(centre,
    angle, sessions used)}; an indenter with no fit of at least min_iou is left out.
    """
    out = {}
    for indenter in sorted({name.split("_")[1] for name in found}):
        good = [r for name, r in found.items() if name.split("_")[1] == indenter and r["iou"] >= min_iou]
        if not good:
            continue
        period = SHAPES[indenter]["period"]
        angle = 0.0
        if period:                                          # circular median: angles repeat every `period`
            phase = np.exp(2j * np.pi * np.array([r["angle"] for r in good]) / period)
            mean = np.angle(phase.mean()) * period / (2 * np.pi)
            angle = float((mean + np.median((np.array([r["angle"] for r in good]) - mean + period / 2) % period - period / 2)) % period)
        out[indenter] = dict(centre=(float(np.median([r["centre"][0] for r in good])), float(np.median([r["centre"][1] for r in good]))),
                             angle=angle, sessions=len(good))
    return out


def grid_xy(roi, cell, shape):
    """Cell-centre coordinates of a build_maps.py map: roi = (x0, x1, y0, y1)."""
    ny, nx = shape
    return np.meshgrid(roi[0] + (np.arange(nx) + 0.5) * cell, roi[2] + (np.arange(ny) + 0.5) * cell)


def check_picture(path, title, D_before, D, D_filled, source, x, y, where, indenter, half=45.0):
    """Before contact with the fitted outline, one pressed frame as measured and as filled, and the sources."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cx, cy = where["centre"]
    outline = np.isfinite(footprint(indenter, x, y, where["centre"], where["angle"]))
    extent = [x.min(), x.max(), y.min(), y.max()]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    panels = [("just before contact: what the cameras see of the indenter", D_before, dict(cmap="RdBu_r", vmin=-8, vmax=8)),
              ("pressed, as measured", D, dict(cmap="turbo", vmin=-25, vmax=5)),
              ("pressed, indenter written in", D_filled, dict(cmap="turbo", vmin=-25, vmax=5)),
              ("source: 0 none, 1 measured, 2 written, 3 joined", source.astype(float), dict(cmap="viridis", vmin=0, vmax=3))]
    for ax, (name, image, style) in zip(axes, panels):
        shown = ax.imshow(image, origin="lower", extent=extent, interpolation="nearest", **style)
        ax.contour(x, y, outline.astype(float), levels=[0.5], colors="k", linewidths=1.2)
        ax.set_xlim(cx - half, cx + half)
        ax.set_ylim(cy - half, cy + half)
        ax.set_title(name, fontsize=9)
        fig.colorbar(shown, ax=ax, fraction=0.046)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import csv, glob, json, os, sys

    def arg(name, default=None):
        return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

    maps, sessions, out = arg("--maps"), arg("--sessions"), arg("--out")
    prior = tuple(float(v) for v in arg("--prior", "70,-78").split(","))
    os.makedirs(out, exist_ok=True)
    flags = {"--maps", "--sessions", "--out", "--prior"}
    wanted = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in flags]
    names = wanted or sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{maps}/*.npz") if ".tmp" not in f)
    table, loaded = {}, {}
    for name in names:
        indenter = name.split("_")[1]
        z = np.load(f"{maps}/{name}.npz")
        H, frames, cell = z["H"].astype(np.float32), z["frames"], float(z["cell"])
        x, y = grid_xy(z["roi"], cell, H.shape[1:])
        with open(f"{sessions}/{name}/force_alignment/force_labels.csv", newline="") as handle:
            rows = {int(r["frame_index"]): r for r in csv.DictReader(handle)}
        number = lambda frame, key: float(rows[frame][key]) if frame in rows and rows[frame][key] else np.nan
        travel = np.array([number(f, "travel_mm") for f in frames])
        load = np.array([number(f, "load_N") for f in frames])
        time = np.array([number(f, "time_s") for f in frames])
        tc, info = contact_travel(travel, load, time)
        pressed = np.nan_to_num(load - info["load_offset_n"]) > 0.3
        first = int(np.argmax(pressed)) if pressed.any() else len(load)
        with np.errstate(all="ignore"):
            H0 = np.nanmedian(H[:max(first - 3, 5)], 0)
            before = np.flatnonzero((travel > tc - 4) & (travel < tc - 0.5))
            D_before = np.nanmedian(H[before], 0) - H0 if len(before) else np.full(H0.shape, np.nan)
            deepest = int(np.nanargmax(np.where(np.isfinite(travel), travel, -np.inf)))
            hold = np.flatnonzero(np.nan_to_num(travel) > travel[deepest] - 0.3)
            D = np.nanmedian(H[hold], 0) - H0
        loaded[name] = dict(x=x, y=y, D_before=D_before, D=D, depth=float(np.nanmedian(travel[hold]) - tc), tc=tc, info=info)
        table[name] = locate(D_before, x, y, indenter, prior)
    agreed = consensus(table)
    print("per indenter (median of the fits with iou >= 0.6):")
    for indenter, c in agreed.items():
        print(f"  {indenter}: centre ({c['centre'][0]:.1f}, {c['centre'][1]:.1f}), angle {c['angle']:.0f}, from {c['sessions']} session(s)")
    print(f"{'session':24s} load0  contact  fast-ramp   own fit: centre x, y  angle   iou  used       indentation  measured next to it")
    for name in names:
        indenter, d, own = name.split("_")[1], loaded[name], table[name]
        fitted = own["iou"] >= 0.6 or indenter not in agreed
        where = own if fitted else dict(own, **{k: agreed[indenter][k] for k in ("centre", "angle")})
        D_filled, source = fill(d["D"], d["x"], d["y"], indenter, where["centre"], where["angle"], d["depth"],
                                blocked=own["silhouette"])
        own = {k: v for k, v in own.items() if k != "silhouette"}
        band = np.isfinite(footprint(indenter, d["x"], d["y"], where["centre"], where["angle"], 9.0)) & (source == MEASURED)
        beside = float(np.nanpercentile(d["D"][band], 10)) if band.any() else np.nan
        table[name] = dict(indenter=indenter, contact_travel=d["tc"], contact=d["info"], own_fit=own, centre=where["centre"],
                           angle=where["angle"], from_consensus=not fitted, indentation_at_deepest=d["depth"],
                           measured_beside_p10=beside, written_cells=int((source == WRITTEN).sum()),
                           joined_cells=int((source == JOINED).sum()))
        print(f"{name:24s} {d['info']['load_offset_n']:+5.2f}  {d['tc']:6.2f}  {d['info'].get('all_median', np.nan):8.2f}   "
              f"({own['centre'][0]:6.1f}, {own['centre'][1]:6.1f})  {own['angle']:5.0f}  {own['iou']:.2f}  "
              f"{'own fit  ' if fitted else 'consensus'}  {d['depth']:6.1f} mm  {beside:8.1f} mm", flush=True)
        check_picture(f"{out}/{name}.png", f"{name}: contact at {d['tc']:.2f} mm travel, deepest hold = {d['depth']:.1f} mm indentation, "
                      f"own fit iou {own['iou']:.2f}" + ("" if fitted else ", position from the other sessions of this indenter"),
                      d["D_before"], d["D"], D_filled, source, d["x"], d["y"], where, indenter)
    with open(f"{out}/indenter_fill.json", "w") as handle:
        json.dump(table, handle, indent=1)
    print(f"wrote {len(table)} pictures and indenter_fill.json in {out}")
