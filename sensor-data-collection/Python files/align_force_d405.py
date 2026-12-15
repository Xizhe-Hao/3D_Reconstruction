#!/usr/bin/env python3
"""Put a Mark-10 / IntelliMESUR export on the clock of a D405 + tactile capture.

    python align_force_d405.py <capture session> <export.csv>

The test frame does not stream to the capture PC and its export clock runs
slow by a varying amount (5-13 % in the runs so far), so the two recordings
are tied together by something both see: the crosshead pushing the sample
down. The export has the crosshead travel; the D405s see how far the sample
surface has sunk next to the indenter.

  1. Depth signal: every tactile frame's D405 depth maps are fused
     (reconstruction/scripts/fuse_d405s.py) into a 2 mm height map; minus the
     unpressed reference (the first --reference-s seconds) the deepest 2 % of
     the sample surface is the "sink" in mm. Cached in the session.
  2. Coarse clock: the single rate and offset at which travel and sink
     correlate best.
  3. The holds of the program give the static curve sink = G(travel).
  4. Anchors: on every ramp of the crosshead, the moment the travel passes a
     level in the export and the moment the sink passes G(level) in the
     capture. A slow ramp gives an anchor per level, a fast one a single
     anchor. The clock is the straight-line interpolation through them.
  5. Labels: for every tactile frame the load averaged over --average-s
     (default 0.33 s: the frame's load ripples at ~9 Hz) and the travel.

Written to <session>/force_alignment/:
    force_labels.csv    frame_index, host_received_ns, time_s, load_N, load_instant_N,
                        travel_mm, export_time_s, sink_mm, clock (anchored / extrapolated)
    alignment.json      anchors, clock rates, residuals and the checks below
    alignment.png       load, sink and travel-predicted sink on the capture clock
    the export itself, copied

Checks printed at the end -- read them before using the labels:
  * loading vs unloading anchors: if the sink lagged the crosshead, anchors on
    loading ramps would sit late and on unloading ramps early; their mean
    difference is the timing uncertainty of the method.
  * sink predicted from the aligned travel vs the measured sink.

Leave the indenter off the sample for the first seconds of a capture (the
reference) and start/end the program with a quick press: it pins the offset.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "reconstruction" / "scripts"))
from fuse_d405s import camera_points, cell_heights, load_worlds  # noqa: E402

ROI, CELL = [-100.0, 300.0, -235.0, 100.0], 2.0


# ------------------------------------------------------------------ inputs
def read_export(path: Path):
    rows, started = [], False
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.strip().split("\t")
            if started and len(parts) >= 4:
                try:
                    rows.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    pass
            elif line.startswith("Reading"):
                started = True
    if len(rows) < 100:
        sys.exit(f"{path} does not look like an IntelliMESUR export (Reading / Load / Distance / Time)")
    load, distance, t = np.array(rows).T
    return t, load, distance[0] - distance          # travel: mm of crosshead descent from the start


def read_tactile(session: Path):
    with (session / "sensor_raw.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        data = np.array([[float(v) for v in row] for row in reader])
    return data[:, 0].astype(np.int64), data[:, 1].astype(int), data[:, 3:], header[3:]


def frame_dt_s(session: Path, serials, frames) -> np.ndarray:
    """Mean offset of the matched D405 frames from each tactile frame, seconds."""
    total, count = np.zeros(len(frames)), np.zeros(len(frames))
    index = {int(f): i for i, f in enumerate(frames)}
    for serial in serials:
        path = session / f"d405_{serial}" / "frames.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                i = index.get(int(row["capture_sequence_index"]))
                if i is not None:
                    total[i] += float(row["dt_ms"]) / 1000.0
                    count[i] += 1
    return total / np.maximum(count, 1)


# ------------------------------------------------------------------ depth signal
def fused_height(session: Path, worlds: dict, frame: int, stride: int):
    maps = []
    for serial, world in worlds.items():
        depth = cv2.imread(str(session / f"d405_{serial}" / "depth" / f"{frame:09d}.png"),
                           cv2.IMREAD_UNCHANGED)
        if depth is None:
            continue
        points, _ = camera_points(depth, None, world, True, 2.0, stride)
        keep = (points[:, 2] > -30) & (points[:, 2] < 150)
        maps.append(cell_heights(points[keep], ROI, CELL, 3))
    if not maps:
        return None
    stack = np.stack(maps)
    seen = np.isfinite(stack).sum(0)
    with np.errstate(invalid="ignore"):
        return np.where(seen > 0, np.nansum(stack, 0) / np.maximum(seen, 1), np.nan)


_WORKER: dict = {}


def _worker_setup(session, worlds, reference, sample, surface) -> None:
    _WORKER.update(session=session, worlds=worlds, reference=reference, sample=sample, surface=surface)


def _frame_change(frame: int):
    """Height change (mm) of every sample cell in one frame; None if the frame has no depth."""
    height = fused_height(_WORKER["session"], _WORKER["worlds"], frame, 2)
    if height is None:
        return None
    sample = _WORKER["sample"]
    values = (height - _WORKER["reference"])[sample].astype(np.float32)
    values[~(height[sample] < _WORKER["surface"] + 4.0)] = np.nan              # the indenter, not the sample
    return values


def depth_signal(session: Path, worlds: dict, frames, times_s, reference_s: float, out: Path,
                 workers: int = 1):
    cache = out / "depth_signal.npz"
    if cache.exists():
        z = np.load(cache)
        if len(z["sink"]) == len(frames) and "version" in z and int(z["version"]) == 2:
            return z["sink"], float(z["surface_mm"])
    reference_frames = [int(f) for f, t in zip(frames, times_s) if t <= reference_s][::3]
    stack = np.stack([fused_height(session, worlds, f, 2) for f in reference_frames])
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            reference = np.nanmedian(stack, 0)
    values = reference[np.isfinite(reference)]
    counts, edges = np.histogram(values, bins=np.arange(values.min(), values.max() + 2.0, 1.0))
    surface = float(edges[np.argmax(np.convolve(counts, np.ones(3), "same"))] + 0.5)
    sample = np.isfinite(reference) & (np.abs(reference - surface) < 8.0)   # the sample's top face
    print(f"reference: {len(reference_frames)} frames, sample surface at {surface:.0f} mm in the world, "
          f"{int(sample.sum())} cells of {CELL:g} mm")
    import warnings
    change = np.full((len(frames), int(sample.sum())), np.nan, np.float32)      # frame x sample cell, mm
    # Fusing three 1280x720 depth maps takes ~0.25 s a frame, 10 minutes for a 6-minute
    # capture on one core; the frames are independent, so spread them over several.
    setup = (session, worlds, reference, sample, surface)
    if workers > 1:
        with multiprocessing.Pool(workers, initializer=_worker_setup, initargs=setup) as pool:
            for i, values in enumerate(pool.imap(_frame_change, [int(f) for f in frames], chunksize=8)):
                if values is not None:
                    change[i] = values
                if i % 400 == 0:
                    print(f"  depth signal {i}/{len(frames)}", flush=True)
    else:
        _worker_setup(*setup)
        for i, frame in enumerate(frames):
            values = _frame_change(int(frame))
            if values is not None:
                change[i] = values
            if i % 200 == 0:
                print(f"  depth signal {i}/{len(frames)}", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # Where does the sample sink? The cells that are lowest at the deepest moment: a ring
        # round the indenter. Their median is far quieter than a percentile of the whole face
        # (0.1 mm against 0.7 mm) and reads 0 when nothing is pressed.
        rough = -np.nanpercentile(change, 2, axis=1)
        peak = int(np.nanargmax(np.convolve(np.nan_to_num(rough), np.ones(5) / 5, "same")))
        deepest = np.nanmedian(change[max(0, peak - 2):peak + 3], axis=0)
        seen = np.isfinite(change).mean(axis=0)
        ring = (deepest <= np.nanpercentile(deepest[seen > 0.8], 10)) & (seen > 0.8)
        sink = -np.nanmedian(change[:, ring], axis=1)
    sink[np.isfinite(change[:, ring]).sum(axis=1) < 20] = np.nan
    print(f"sink = median of the {int(ring.sum())} cells that go lowest (deepest at frame {int(frames[peak])})")
    np.savez(cache, sink=sink, surface_mm=surface, frames=np.asarray(frames), version=2)
    return sink, surface


# ------------------------------------------------------------------ export structure
def segments(t, travel):
    """Stationary stretches (holds) and the monotonic ramps between them."""
    step = max(1, int(round(0.1 / np.median(np.diff(t)))))
    smooth = np.convolve(travel, np.ones(step) / step, "same")
    still = np.abs(np.gradient(smooth, t)) < 0.05
    edges = np.flatnonzero(np.diff(np.concatenate([[0], still.astype(int), [0]])))
    holds = [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if t[b - 1] - t[a] >= 1.0]
    ramps = []
    bounds = [0] + [i for hold in holds for i in hold] + [len(t) - 1]
    for a, b in zip(bounds[::2], bounds[1::2]):                 # the gaps between holds
        if b - a < 3:
            continue
        piece = travel[a:b + 1]
        peak = int(np.argmax(piece))
        if piece[peak] - piece[0] > 3 and piece[peak] - piece[-1] > 3:      # down and up without a hold
            ramps += [(a, a + peak), (a + peak, b)]
        elif abs(piece[-1] - piece[0]) > 3:
            ramps.append((a, b))
    return holds, ramps


def crossing(x, y, level, rising, near):
    """x at which y passes `level` in the given direction, nearest to `near`."""
    above = y >= level
    index = np.flatnonzero((~above[:-1] & above[1:]) if rising else (above[:-1] & ~above[1:]))
    index = index[np.isfinite(y[index]) & np.isfinite(y[index + 1])]
    if len(index) == 0:
        return None
    at = x[index] + (level - y[index]) / (y[index + 1] - y[index]) * (x[index + 1] - x[index])
    return float(at[np.argmin(np.abs(at - near))])


# ------------------------------------------------------------------ picture
def picture(path: Path, t, series, marks):
    width, height, pad = 1700, 250, 55
    canvas = np.full((len(series) * height + 15, width, 3), 255, np.uint8)
    span = t[-1] - t[0]
    for row, (label, curves, low, high) in enumerate(series):
        top = row * height + 10
        cv2.rectangle(canvas, (pad, top), (width - 10, top + height - 30), (205, 205, 205), 1)
        for x in marks:
            px = pad + int((x - t[0]) / span * (width - 10 - pad))
            cv2.line(canvas, (px, top), (px, top + height - 30), (225, 225, 225), 1)
        for values, colour in curves:
            ok = np.isfinite(values)
            px = pad + ((t[ok] - t[0]) / span * (width - 10 - pad)).astype(int)
            py = top + height - 30 - ((np.clip(values[ok], low, high) - low) / (high - low) * (height - 30)).astype(int)
            cv2.polylines(canvas, [np.stack([px, py], 1).astype(np.int32)], False, colour, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{label}   [{low:g} .. {high:g}]", (pad + 6, top + 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (40, 40, 40), 1, cv2.LINE_AA)
    for second in range(0, int(span) + 1, 20):
        px = pad + int(second / span * (width - 10 - pad))
        cv2.putText(canvas, f"{second}s", (px - 10, canvas.shape[0] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (90, 90, 90), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), canvas)


# ------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("export", type=Path)
    parser.add_argument("--calibration", type=Path, default=None,
                        help="default: the session's own calibration/ folder, else the repository's")
    parser.add_argument("--reference-s", type=float, default=4.0,
                        help="seconds at the start of the capture with the indenter off the sample")
    parser.add_argument("--average-s", type=float, default=0.33, help="window of the load label")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                        help="processes fusing the depth frames (1 = no multiprocessing)")
    args = parser.parse_args()

    session = args.session.expanduser().resolve()
    out = session / "force_alignment"
    out.mkdir(exist_ok=True)
    if args.calibration is None:
        own = session / "calibration"
        args.calibration = own if any(own.glob("d405_world_*.json")) else REPO_ROOT / "calibration"
    print(f"calibration: {args.calibration}")
    worlds = {s: w for s, w in load_worlds(args.calibration).items() if (session / f"d405_{s}").is_dir()}
    if not worlds:
        sys.exit("the session has no d405_<serial> folder of a calibrated camera")
    host_ns, frames, adc, _ = read_tactile(session)
    t_tactile = (host_ns - host_ns[0]) / 1e9
    t_depth = t_tactile + frame_dt_s(session, worlds, frames)       # when the depth frames were taken
    t_e, load, travel = read_export(args.export)
    sink, surface = depth_signal(session, worlds, frames, t_tactile, args.reference_s, out, args.workers)
    ok = np.isfinite(sink)
    print(f"depth signal: {int(ok.sum())}/{len(sink)} frames, sink up to {np.nanmax(sink):.1f} mm; "
          f"export: {t_e[-1]:.1f} s, travel up to {travel.max():.1f} mm, load up to {load.max():.1f} N")

    # ---- 2. coarse clock
    grid = np.arange(0.0, t_tactile[-1], 0.1)
    s_grid = np.interp(grid, t_depth[ok], sink[ok])
    s_grid = s_grid - s_grid.mean()
    best = (-np.inf, 1.0, 0.0)
    for rate in np.arange(0.98, 1.2001, 0.004):
        x = np.interp(np.arange(0.0, t_e[-1] * rate, 0.1), t_e * rate, travel)
        x = x - x.mean()
        corr = np.correlate(s_grid, x, "full") / (np.linalg.norm(s_grid) * np.linalg.norm(x) + 1e-12)
        k = int(np.argmax(corr))
        if corr[k] > best[0]:
            best = (float(corr[k]), float(rate), (k - (len(x) - 1)) * 0.1)
    corr, rate, offset = best
    print(f"coarse clock: capture = {rate:.3f} x export {offset:+.1f} s (correlation {corr:.3f})")
    if corr < 0.6:
        print("WARNING: travel and sink barely correlate; is this the export of this capture?")
    coarse = lambda te: rate * te + offset                          # noqa: E731

    # ---- 3. static curve sink = G(travel) from the holds
    holds, ramps = segments(t_e, travel)
    levels = {}
    for a, b in holds:
        level = float(np.median(travel[a:b + 1]))
        if level < 3.0 or t_e[b] - t_e[a] < 4.0:
            continue
        window = ok & (t_depth > coarse(t_e[a]) - 3.0) & (t_depth < coarse(t_e[b]) + 3.0)
        if window.sum() < 6:
            continue
        values = sink[window]
        plateau = values[values >= 0.9 * np.percentile(values, 95)]    # robust to the coarse clock
        levels.setdefault(round(level, 1), []).append(float(np.median(plateau)))
    if len(levels) < 2:
        sys.exit("fewer than two hold levels in the export: the static curve cannot be built")
    xs = np.array(sorted(levels))
    ys = np.maximum.accumulate(np.array([np.mean(levels[x]) for x in xs]))
    contact = float(np.clip(xs[0] - ys[0] * (xs[1] - xs[0]) / max(ys[1] - ys[0], 1e-6), 0.0, xs[0] - 0.2))
    curve_x, curve_y = np.concatenate([[0.0, contact], xs]), np.concatenate([[0.0, 0.0], ys])
    slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    curve_x, curve_y = np.append(curve_x, xs[-1] + 20.0), np.append(curve_y, ys[-1] + 20.0 * slope)
    G = lambda x: np.interp(x, curve_x, curve_y)                    # noqa: E731
    print("static curve (travel mm -> sink mm): " + "  ".join(f"{x:g}->{y:.2f}" for x, y in zip(xs, ys))
          + f"   (contact extrapolated at {contact:.1f} mm travel)")

    # ---- 4. anchors on every ramp
    anchors = []                                                    # export s, capture s, 'load'/'unload', level
    for a, b in ramps:
        rising = travel[b] > travel[a]
        low, high = sorted((travel[a], travel[b]))
        low = max(low, contact + 1.0)
        if high - low < 2.0:
            continue
        slow = t_e[b] - t_e[a] > 6.0
        if slow:
            targets = [x for x in np.arange(np.ceil(low) + 1, high - 0.5, 1.0)]
        else:
            targets = [np.interp(f * G(high), curve_y[1:], curve_x[1:]) for f in (0.35, 0.5, 0.65)]
            targets = [x for x in targets if low < x < high]
        found = []
        for target in targets:
            te = crossing(t_e[a:b + 1], travel[a:b + 1], target, rising, t_e[(a + b) // 2])
            if te is None:
                continue
            window = ok & (t_depth > coarse(t_e[a]) - 4.0) & (t_depth < coarse(t_e[b]) + 4.0)
            th = crossing(t_depth[window], sink[window], float(G(target)), rising, coarse(te))
            if th is not None:
                found.append((te, th, target))
        if not found:
            continue
        kind = "load" if rising else "unload"
        if slow:
            anchors += [(te, th, kind, float(target)) for te, th, target in found]
        else:                                                       # one anchor per fast ramp
            lag = float(np.median([th - coarse(te) for te, th, _ in found]))
            te = float(np.median([te for te, _, _ in found]))
            anchors.append((te, coarse(te) + lag, kind, float(np.median([x for *_, x in found]))))
    anchors.sort()
    if len(anchors) < 2:
        sys.exit("fewer than two anchors found; the capture and the export may not belong together")
    lags = np.array([th - coarse(te) for te, th, _, _ in anchors])
    # A mis-hit stands alone; a real step of the export clock (it happens between program
    # steps) is confirmed by the next ramp. Keep an anchor that some neighbour within 30
    # export seconds agrees with to 0.8 s (a fast press's two ramps differ by 0.2-0.6 s).
    times = np.array([te for te, *_ in anchors])
    keep = np.array([np.any((np.abs(times - times[i]) < 30.0) & (np.abs(lags - lags[i]) < 0.8)
                            & (np.arange(len(anchors)) != i)) for i in range(len(anchors))])
    for (te, th, kind, level), lag, k in zip(anchors, lags, keep):
        if not k:
            print(f"  rejected anchor: export {te:.1f} s, {kind} at {level:.1f} mm, {lag:+.2f} s off the coarse clock")
    dropped = int((~keep).sum())
    anchors = [anchor for anchor, k in zip(anchors, keep) if k]
    a_e, a_h = np.array([x[0] for x in anchors]), np.array([x[1] for x in anchors])
    order = np.argsort(a_e)
    a_e, a_h = a_e[order], np.maximum.accumulate(a_h[order])
    overall = np.polyfit(a_e, a_h, 1)

    def to_capture(te):
        inside = np.interp(te, a_e, a_h)
        before = a_h[0] + overall[0] * (te - a_e[0])
        after = a_h[-1] + overall[0] * (te - a_e[-1])
        return np.where(te < a_e[0], before, np.where(te > a_e[-1], after, inside))

    t_e_capture = to_capture(t_e)
    local = np.diff(a_h) / np.maximum(np.diff(a_e), 1e-9)
    local = local[np.diff(a_e) > 5.0]
    print(f"{len(anchors)} anchors ({dropped} rejected): capture = {overall[0]:.4f} x export {overall[1]:+.2f} s overall; "
          f"local rate {local.min():.3f}..{local.max():.3f}; deviation from one straight clock up to "
          f"{np.abs(a_h - np.polyval(overall, a_e)).max():.2f} s")

    # ---- 5. labels on the tactile frames
    half = args.average_s / 2.0
    cumulative = np.concatenate([[0.0], np.cumsum(load)])
    lo = np.searchsorted(t_e_capture, t_tactile - half)
    hi = np.maximum(np.searchsorted(t_e_capture, t_tactile + half), lo + 1)
    hi = np.minimum(hi, len(load))
    lo = np.minimum(lo, len(load) - 1)
    load_mean = (cumulative[hi] - cumulative[lo]) / np.maximum(hi - lo, 1)
    covered = (t_tactile >= t_e_capture[0]) & (t_tactile <= t_e_capture[-1])
    load_now = np.interp(t_tactile, t_e_capture, load)
    travel_now = np.interp(t_tactile, t_e_capture, travel)
    export_now = np.interp(t_tactile, t_e_capture, t_e)
    anchored = (t_tactile >= a_h[0]) & (t_tactile <= a_h[-1])
    with (out / "force_labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_index", "host_received_ns", "time_s", "load_N", "load_instant_N", "travel_mm",
                         "export_time_s", "sink_mm", "clock"])
        for i in range(len(frames)):
            if covered[i]:
                writer.writerow([int(frames[i]), int(host_ns[i]), f"{t_tactile[i]:.3f}", f"{load_mean[i]:.3f}",
                                 f"{load_now[i]:.3f}", f"{travel_now[i]:.3f}", f"{export_now[i]:.3f}",
                                 "" if not ok[i] else f"{sink[i]:.3f}", "anchored" if anchored[i] else "extrapolated"])
            else:
                writer.writerow([int(frames[i]), int(host_ns[i]), f"{t_tactile[i]:.3f}", "", "", "", "",
                                 "" if not ok[i] else f"{sink[i]:.3f}", "outside"])

    # ---- checks
    by_kind = {k: np.array([th - np.polyval(overall, te) for te, th, kind, _ in anchors if kind == k])
               for k in ("load", "unload")}
    # Neighbouring load/unload anchors of the same press: their lag difference is free of clock drift.
    pair_gaps = [(h2 - np.polyval(overall, e2)) - (h1 - np.polyval(overall, e1))
                 for (e1, h1, k1, _), (e2, h2, k2, _) in zip(anchors[:-1], anchors[1:])
                 if k1 == "load" and k2 == "unload" and e2 - e1 < 25.0]
    predicted = G(np.interp(t_depth, t_e_capture, travel, left=np.nan, right=np.nan))
    residual = (sink - predicted)[ok & covered & np.isfinite(predicted)]
    moving = np.isfinite(predicted) & (np.abs(np.gradient(np.interp(t_depth, t_e_capture, travel), t_depth)) > 0.3)
    response = np.median(adc[t_tactile <= args.reference_s], 0) - adc     # pressure lowers the ADC
    strongest = np.sort(response, 1)[:, -4:].sum(1)
    use = covered & (load_mean > 0.5)
    tactile_corr = float(np.corrcoef(strongest[use], load_mean[use])[0, 1]) if use.sum() > 20 else float("nan")
    gaps = np.flatnonzero(np.diff(t_tactile) > 0.4)
    print("\nchecks")
    if pair_gaps:
        print(f"  unloading minus loading anchor of the same press: {np.mean(pair_gaps):+.2f} s mean, "
              f"{np.std(pair_gaps):.2f} s spread over {len(pair_gaps)} presses "
              "(0 = the sink follows the crosshead with no lag either way)")
    print(f"  sink predicted from the aligned travel vs measured: rms {np.sqrt(np.mean(residual ** 2)):.2f} mm overall, "
          f"{np.sqrt(np.mean((sink - predicted)[ok & covered & moving] ** 2)):.2f} mm while the crosshead moves")
    print(f"  tactile (4 strongest pads) vs load: correlation {tactile_corr:.3f}")
    # A harder press must not give a weaker tactile image. On 2026-12-07 (capture 192656) the
    # wires of two columns made intermittent contact: three holds at 15-19 N read a quarter of
    # what the 13 N hold before them did, with a spiky trace. Nothing else in a capture shows it.
    hold_stats = []
    for a, b in holds:
        level, span = float(np.median(travel[a:b + 1])), (float(to_capture(t_e[a])), float(to_capture(t_e[b])))
        if level < 3.0 or span[1] - span[0] < 5.0:
            continue
        inside = (t_tactile > span[0] + 1.5) & (t_tactile < span[1] - 1.0)
        # Baseline: the last seconds the crosshead was up before this hold (not a fixed
        # offset -- a hold can follow a slow ramp, or be split in two by a blip of creep).
        # Frames from before the export starts count too: the program's first hold follows
        # the opening quick press without the crosshead going fully back up.
        unloaded = (covered & (travel_now < 0.3)) | (t_tactile < t_e_capture[0] - 0.5)
        rest = np.flatnonzero(unloaded & (t_tactile < span[0]))[-30:-3]
        if inside.sum() < 10 or len(rest) < 6:
            continue
        pads_now = np.median(adc[rest], 0) - adc[inside]                   # frame x pad, counts of drop
        total = np.clip(pads_now, 0, None).sum(1)
        hold_stats.append({"capture_s": span[0], "travel_mm": level, "load_N": float(np.median(load[a:b + 1])),
                           "tactile_sum": float(np.median(total)),
                           "tactile_jitter": float(np.std(np.diff(total)) / max(np.median(total), 1.0))})
    suspect_holds = []
    for k, hold in enumerate(hold_stats):
        # Any lighter hold of the capture, earlier or later: on capture 195459 the contact was
        # bad from the start and only came back for the slow ramp at the end.
        stronger = [h["tactile_sum"] for j, h in enumerate(hold_stats)
                    if j != k and h["load_N"] < hold["load_N"] - 1.0]
        if stronger and hold["tactile_sum"] < 0.5 * max(stronger):
            suspect_holds.append(hold)
            print(f"  WARNING: hold at {hold['capture_s']:.0f} s ({hold['travel_mm']:.0f} mm, {hold['load_N']:.1f} N) reads "
                  f"{hold['tactile_sum']:.0f} counts, less than half of a lighter hold of this capture "
                  f"({max(stronger):.0f}) -- a tactile line was probably losing contact; check the wiring")
    for i in gaps:
        print(f"  NOTE: no tactile frame for {t_tactile[i + 1] - t_tactile[i]:.1f} s at {t_tactile[i]:.1f} s into the capture")
    labelled = int(covered.sum())
    print(f"\n{labelled}/{len(frames)} tactile frames labelled ({int((covered & anchored).sum())} between anchors); "
          f"the export covers {t_e_capture[0]:.1f}..{t_e_capture[-1]:.1f} s of the {t_tactile[-1]:.1f} s capture")

    shutil.copyfile(args.export, out / args.export.name)
    (out / "alignment.json").write_text(json.dumps({
        "schema": "force-alignment-d405/1", "export": args.export.name, "method": "D405 sink vs crosshead travel",
        "coarse": {"rate": rate, "offset_s": offset, "correlation": corr},
        "clock_overall": {"rate": float(overall[0]), "offset_s": float(overall[1])},
        "clock_local_rate": [float(local.min()), float(local.max())],
        "anchors": [{"export_s": te, "capture_s": th, "ramp": kind, "travel_mm": level}
                    for te, th, kind, level in anchors],
        "anchors_rejected": dropped, "static_curve": {"travel_mm": xs.tolist(), "sink_mm": ys.tolist(),
                                                      "contact_travel_mm": contact},
        "sample_surface_world_mm": surface, "average_s": args.average_s,
        "checks": {"unload_minus_load_s": [float(v) for v in pair_gaps],
                   "sink_residual_rms_mm": float(np.sqrt(np.mean(residual ** 2))),
                   "tactile_load_correlation": tactile_corr,
                   "holds": hold_stats, "holds_with_lost_tactile_signal": suspect_holds,
                   "tactile_gaps_s": [[float(t_tactile[i]), float(t_tactile[i + 1] - t_tactile[i])] for i in gaps]},
        "frames_labelled": labelled}, indent=2), encoding="utf-8")
    top = max(5.0, float(np.nanmax(sink)) * 1.1)
    picture(out / "alignment.png", t_tactile, [
        ("Mark-10 load on the capture clock, N (red: 0.33 s mean)", [(np.where(covered, load_mean, np.nan), (40, 40, 220))],
         -3.0, float(load.max()) * 1.1),
        ("sample sink next to the indenter, mm (blue: D405, orange: predicted from the aligned travel)",
         [(predicted, (0, 140, 255)), (sink, (200, 90, 0))], -0.5, top),
        ("tactile, sum of the 4 strongest pads, ADC counts", [(strongest, (0, 140, 0))],
         float(np.percentile(strongest, 1)) - 20, float(strongest.max()) * 1.1)], a_h)
    print(f"wrote force_labels.csv, alignment.json, alignment.png in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
