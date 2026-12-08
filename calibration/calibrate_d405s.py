#!/usr/bin/env python3
"""Calibrate the D405s against each other with a ChArUco board (no Blackflys).

    python calibrate_d405s.py                    capture poses live, then solve
    python calibrate_d405s.py --solve <session>  solve an earlier capture again
    python calibrate_d405s.py --selftest         check the solver on synthetic data

RUN WITH THE CAPTURE ENVIRONMENT ("sensor-data-collection/Python files/.venv"):
it has both pyrealsense2 and OpenCV's ChArUco detector.

What to do in front of the cameras: lay the board FLAT ON THE PLATFORM first --
that first pose defines the world frame -- then prop it in 8-12 other places
and tilts (15-40 degrees, towards different cameras). Take your hands away:
a pose is captured automatically once the board has been still for about a
second (beep), or with SPACE. Every pose needs at least two cameras on the
board; it does not have to be all three every time. q / Esc finishes and solves.

How it works: the factory intrinsics of each camera are kept. In every pose,
each camera's colour image gives the board pose by PnP; poses shared by two
cameras chain the cameras together, and a bundle adjustment over all camera
poses and board poses minimises the corner re-projection error. No depth is
used for that, so depth checks it independently afterwards: the depth each
camera measures at the board corners, and how far each camera's depth points
lie from the board plane.

World frame: origin at the board's first corner in the first pose, X and Y
along the board, Z UP out of the board (towards the cameras), millimetres.

Output in the session folder: d405_world_<serial>.json per camera (the same
layout calibrate_d455.py writes), d405_rig.json (summary) and
fused_pose_000.ply (the three depth maps in the world frame, one colour per
camera, to look at). --install also copies the per-camera files into
calibration/. calibration/d455_world.json is never touched: it belongs to the
Blackfly world frame.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import warnings
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2 as cv
import numpy as np

from calibrate_d455 import (depth_check, depth_to_color, detect, realsense_K_dist)
from charuco_board import BoardSpec, make_detector

HERE = Path(__file__).resolve().parent
BOARD_CANDIDATES = [HERE / "board" / "board.json", HERE / "board_18mm" / "board.json"]
WINDOW = "D405 calibration  -  SPACE: capture   q: finish and solve"
MIN_CORNERS = 10
TINTS = [(60, 60, 235), (60, 200, 60), (235, 140, 40), (40, 200, 235)]   # BGR, one per camera


# ------------------------------------------------------------------ small maths
def to_T(rvec, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = cv.Rodrigues(np.asarray(rvec, float).reshape(3))[0]
    T[:3, 3] = np.asarray(t, float).reshape(3)
    return T


def to_rt(T: np.ndarray) -> np.ndarray:
    return np.concatenate([cv.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3]])


def project(T, points, K, dist) -> np.ndarray:
    camera = points @ T[:3, :3].T + T[:3, 3]
    out, _ = cv.projectPoints(camera.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    return out.reshape(-1, 2)


def pnp_board(obj: np.ndarray, pix: np.ndarray, K, dist):
    """Board pose in one camera from its own corners. A planar target has two
    candidate poses; IPPE returns both and the better one is refined."""
    _, rvecs, tvecs, errors = cv.solvePnPGeneric(obj, pix, K, dist, flags=cv.SOLVEPNP_IPPE)
    best = int(np.argmin(np.asarray(errors).ravel()))
    rvec, tvec = cv.solvePnPRefineLM(obj, pix, K, dist, rvecs[best], tvecs[best])
    error = np.linalg.norm(project(to_T(rvec, tvec), obj, K, dist) - pix, axis=1)
    keep = error < max(3.0, 4.0 * np.median(error))     # a mis-decoded corner is far off
    if 6 <= keep.sum() < len(keep):
        rvec, tvec = cv.solvePnPRefineLM(obj[keep], pix[keep], K, dist, rvec, tvec)
    T = to_T(rvec, tvec)
    rms = float(np.sqrt(np.mean(np.sum((project(T, obj[keep], K, dist) - pix[keep]) ** 2, axis=1))))
    return T, rms, keep


# ------------------------------------------------------------------ solver
def solve_rig(observations: dict, cameras: dict, obj: np.ndarray, log=print) -> dict:
    """observations[pose][serial] = (corner ids, pixels); cameras[serial] = (K, dist).

    Returns the reference camera, T_cam_ref per camera, T_ref_board per pose and
    the per-camera re-projection RMS after bundle adjustment.
    """
    single, dropped = {}, 0                       # (pose, serial) -> T_cam_board
    observations = {pose: dict(views) for pose, views in observations.items()}
    for pose, views in observations.items():
        for serial, (ids, pix) in list(views.items()):
            if len(ids) < MIN_CORNERS:
                continue
            ids, pix = np.asarray(ids), np.asarray(pix, float)
            T, rms, keep = pnp_board(obj[ids], pix, *cameras[serial])
            if rms < 2.0 and keep.sum() >= MIN_CORNERS:
                single[pose, serial] = T
                views[serial] = (ids[keep], pix[keep])
                dropped += int((~keep).sum())
    seen = {s: [p for (p, c) in single if c == s] for s in cameras}
    usable = {p for p in observations if sum((p, s) in single for s in cameras) >= 2}
    if not usable:
        raise SystemExit("no pose has the board in two cameras at once; nothing links the cameras")
    reference = max(cameras, key=lambda s: len(set(seen[s]) & usable))

    cam_T = {reference: np.eye(4)}                # T_cam_ref
    while True:                                   # chain cameras through shared poses
        added = False
        for serial in cameras:
            if serial in cam_T:
                continue
            links = [(min(len(observations[p][serial][0]), len(observations[p][s][0])), p, s)
                     for p in seen[serial] for s in cam_T if (p, s) in single]
            if links:
                _, pose, via = max(links)
                cam_T[serial] = single[pose, serial] @ np.linalg.inv(single[pose, via]) @ cam_T[via]
                added = True
        if not added:
            break
    missing = [s for s in cameras if s not in cam_T]
    for serial in missing:
        log(f"WARNING: {serial} never saw the board together with another camera; left out")

    board_T = {}                                  # T_ref_board
    for pose in sorted(usable):
        views = [(len(observations[pose][s][0]), s) for s in cam_T if (pose, s) in single]
        if len(views) >= 2:
            _, serial = max(views)
            board_T[pose] = np.linalg.inv(cam_T[serial]) @ single[pose, serial]

    free_cams = [s for s in cam_T if s != reference]
    poses = sorted(board_T)
    blocks = [(p, s, obj[observations[p][s][0]], np.asarray(observations[p][s][1], float))
              for p in poses for s in cam_T if (p, s) in single]

    def unpack(x):
        cams = {reference: np.eye(4)}
        for i, serial in enumerate(free_cams):
            cams[serial] = to_T(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6])
        base = 6 * len(free_cams)
        boards = {p: to_T(x[base + 6 * i:base + 6 * i + 3], x[base + 6 * i + 3:base + 6 * i + 6])
                  for i, p in enumerate(poses)}
        return cams, boards

    def block_residual(x, block):
        pose, serial, points, pix = block
        cams, boards = unpack(x)
        return (project(cams[serial] @ boards[pose], points, *cameras[serial]) - pix).ravel()

    def bundle(x, blocks):
        sizes = [2 * len(b[2]) for b in blocks]
        starts = np.concatenate([[0], np.cumsum(sizes)])
        # Which residual blocks each parameter touches: a camera's six move only
        # its own images, a board pose's six only the images of that pose.
        touches = []
        for serial in free_cams:
            touches += [[i for i, b in enumerate(blocks) if b[1] == serial]] * 6
        for pose in poses:
            touches += [[i for i, b in enumerate(blocks) if b[0] == pose]] * 6

        def residual(x):
            return np.concatenate([block_residual(x, b) for b in blocks])

        def jacobian(x, r0):
            J = np.zeros((len(r0), len(x)))
            for k in range(len(x)):
                step = np.zeros(len(x))
                step[k] = 1e-6
                for i in touches[k]:
                    rows = slice(starts[i], starts[i + 1])
                    J[rows, k] = (block_residual(x + step, blocks[i]) - r0[rows]) / 1e-6
            return J

        r, damping = residual(x), 1e-3
        for _ in range(60):
            J = jacobian(x, r)
            A, g = J.T @ J, J.T @ r
            improved = False
            while damping < 1e8:
                step = np.linalg.solve(A + damping * np.diag(np.diag(A) + 1e-12), -g)
                trial = residual(x + step)
                if trial @ trial < r @ r:
                    gain = 1.0 - (trial @ trial) / (r @ r)
                    x, r, damping, improved = x + step, trial, damping / 3.0, True
                    break
                damping *= 5.0
            if not improved or gain < 1e-10:
                break
        return x, r

    x = np.concatenate([to_rt(cam_T[s]) for s in free_cams] + [to_rt(board_T[p]) for p in poses])
    x, r = bundle(x, blocks)
    # One pass of outlier rejection: a mis-decoded corner is tens of pixels off.
    kept, offset = [], 0
    for block in blocks:
        n = len(block[2])
        error = np.linalg.norm(r[offset:offset + 2 * n].reshape(-1, 2), axis=1)
        good = error < max(3.0, 4.0 * np.median(error))
        dropped += int((~good).sum())
        if good.sum() >= 6:
            kept.append((block[0], block[1], block[2][good], block[3][good]))
        offset += 2 * n
    blocks = kept
    x, r = bundle(x, blocks)
    cams, boards = unpack(x)

    per_camera, offset = {}, 0
    for block in blocks:
        n = len(block[2])
        per_camera.setdefault(block[1], []).append(r[offset:offset + 2 * n].reshape(-1, 2))
        offset += 2 * n
    rms = {s: float(np.sqrt(np.mean(np.sum(np.concatenate(v) ** 2, axis=1))))
           for s, v in per_camera.items()}
    corners = {s: int(sum(len(e) for e in v)) for s, v in per_camera.items()}
    poses_used = {s: sorted(b[0] for b in blocks if b[1] == s) for s in per_camera}
    return {"reference": reference, "cameras": cams, "boards": boards, "rms_px": rms,
            "corners": corners, "poses": poses_used, "dropped_corners": dropped,
            "blocks": blocks}


# ------------------------------------------------------------------ session
def detect_best(detector, gray) -> dict:
    """2x upscaling usually finds a few more corners, but on 2026-12-06 it found
    none at all in two sharp close-up views that decode fully at 1x; take the better."""
    if gray is None:
        return {}
    upscaled, native = detect(detector, gray, upscale=2), detect(detector, gray)
    return upscaled if len(upscaled) >= len(native) else native


def choose_board(session: Path, serials, requested: Path | None) -> BoardSpec:
    if requested is not None:
        return BoardSpec.load(requested)
    stored = session / "board.json"
    if stored.exists():
        return BoardSpec.load(stored)
    best = None
    for path in BOARD_CANDIDATES:                 # the board that decodes best in the first pose
        spec = BoardSpec.load(path)
        detector = make_detector(spec.build())
        count = 0
        for serial in serials:
            gray = cv.imread(str(session / "pose_000" / f"{serial}_color.png"), cv.IMREAD_GRAYSCALE)
            count += len(detect_best(detector, gray))
        if best is None or count > best[0]:
            best = (count, spec)
    return best[1]


def board_plane_heights(session, pose, meta, T_depth_board, spec) -> np.ndarray:
    """Height (mm) above the board plane of this camera's depth points that
    fall on the board. 0 everywhere would be a perfect camera and calibration."""
    depth = cv.imread(str(session / f"pose_{pose:03d}" / f"{meta['serial']}_depth.png"),
                      cv.IMREAD_UNCHANGED)
    if depth is None:
        return np.empty(0)
    i = meta["depth_intrinsics"]
    v, u = np.mgrid[0:depth.shape[0]:3, 0:depth.shape[1]:3]
    z = depth[::3, ::3].astype(float) * meta["depth_scale_m"] * 1000.0
    ok = z > 0
    points = np.stack([(u[ok] - i["ppx"]) / i["fx"] * z[ok], (v[ok] - i["ppy"]) / i["fy"] * z[ok],
                       z[ok]], 1)
    T_board_depth = np.linalg.inv(T_depth_board)
    board = points @ T_board_depth[:3, :3].T + T_board_depth[:3, 3]
    width, height = spec.size_mm
    on = ((board[:, 0] > 6) & (board[:, 0] < width - 6) & (board[:, 1] > 6)
          & (board[:, 1] < height - 6) & (np.abs(board[:, 2]) < 15))
    return -board[on, 2]                          # board Z points away from the camera


def write_ply(path: Path, points: np.ndarray, colours: np.ndarray) -> None:
    vertex = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                          ("r", "u1"), ("g", "u1"), ("b", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points.T.astype(np.float32)
    vertex["r"], vertex["g"], vertex["b"] = colours.T
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(vertex.tobytes())


def solve_session(session: Path, board: Path | None, install: bool) -> int:
    metas = json.loads((session / "cameras.json").read_text(encoding="utf-8"))
    serials = sorted(metas)
    pose_dirs = sorted(p for p in session.glob("pose_*") if p.is_dir())
    if not pose_dirs:
        raise SystemExit(f"no captured poses in {session}")
    spec = choose_board(session, serials, board)
    spec.save(session / "board.json")
    print(f"board: {spec.describe()}")
    obj = spec.object_points().astype(np.float64)
    detector = make_detector(spec.build())

    observations = {}
    for folder in pose_dirs:
        pose = int(folder.name.split("_")[1])
        counts = []
        for serial in serials:
            gray = cv.imread(str(folder / f"{serial}_color.png"), cv.IMREAD_GRAYSCALE)
            found = detect_best(detector, gray)
            counts.append(f"{serial[-4:]}: {len(found):3d}")
            if len(found) >= MIN_CORNERS:
                ids = np.array(sorted(found))
                observations.setdefault(pose, {})[serial] = (ids, np.stack([found[i] for i in ids]))
        print(f"  pose {pose:03d}   corners  " + "   ".join(counts))
    cameras = {s: realsense_K_dist(metas[s]["color_intrinsics"]) for s in serials}
    rig = solve_rig(observations, cameras, obj)
    if len(rig["cameras"]) < 2:
        raise SystemExit("fewer than two cameras could be linked")

    world_pose = min(rig["boards"])               # the first usable pose is the world frame
    flip = np.diag([1.0, -1.0, -1.0, 1.0])        # board Z points into the table; world Z is up
    T_ref_world = rig["boards"][world_pose] @ flip
    if world_pose != 0:
        print(f"NOTE: pose 000 was not seen by two cameras; the world frame is pose {world_pose:03d}")

    print(f"\n{len(rig['boards'])} poses linked the cameras, reference {rig['reference']}, "
          f"{rig['dropped_corners']} outlier corners dropped")
    summary = {"schema": "d405-rig/1", "created_utc": datetime.now(timezone.utc).isoformat(),
               "session": str(session), "board": spec.__dict__, "world_pose": world_pose,
               "world": "origin = first board corner in world_pose, X/Y along the board, Z up, mm",
               "reference": rig["reference"], "cameras": {}}
    cloud_points, cloud_colours, written = [], [], []
    for index, serial in enumerate(serials):
        if serial not in rig["cameras"] or serial not in rig["rms_px"]:
            continue
        meta = metas[serial]
        T_color_world = rig["cameras"][serial] @ T_ref_world
        R_wc, t_wc = T_color_world[:3, :3], T_color_world[:3, 3]
        R_dc, t_dc = depth_to_color(meta)
        R_wd, t_wd = R_dc.T @ R_wc, R_dc.T @ (t_wc - t_dc)
        T_depth_color = np.eye(4)
        T_depth_color[:3, :3], T_depth_color[:3, 3] = R_dc.T, -R_dc.T @ t_dc
        centre = -R_wc.T @ t_wc
        K_d, _ = realsense_K_dist(meta["depth_intrinsics"])

        world_points, depths, heights = [], [], []
        T_world_ref = np.linalg.inv(T_ref_world)
        for pose, block_serial, points, _ in rig["blocks"]:
            if block_serial != serial:
                continue
            T_world_board = T_world_ref @ rig["boards"][pose]
            world_points.append(points @ T_world_board[:3, :3].T + T_world_board[:3, 3])
            depths.append(cv.imread(str(session / f"pose_{pose:03d}" / f"{serial}_depth.png"),
                                    cv.IMREAD_UNCHANGED))
            T_depth_board = T_depth_color @ rig["cameras"][serial] @ rig["boards"][pose]
            heights.append(board_plane_heights(session, pose, meta, T_depth_board, spec))
        check = depth_check(world_points, depths, R_wd, t_wd, K_d, float(meta["depth_scale_m"]))
        heights = np.concatenate(heights) if heights else np.empty(0)
        plane = ({"n": int(len(heights)), "median_mm": float(np.median(heights)),
                  "std_mm": float(heights.std()),
                  "p90_abs_mm": float(np.percentile(np.abs(heights), 90))}
                 if len(heights) >= 50 else {"n": int(len(heights))})

        print(f"\nD405 {serial}: {len(rig['poses'][serial])} poses, {rig['corners'][serial]} corners, "
              f"re-projection RMS {rig['rms_px'][serial]:.2f} px")
        print(f"  colour camera at ({centre[0]:.1f}, {centre[1]:.1f}, {centre[2]:.1f}) mm in the world")
        if check.get("n", 0) >= 5:
            print(f"  depth at board corners vs the calibrated board: median {check['median_mm']:+.2f} mm, "
                  f"|err| p90 {check['p90_abs_mm']:.2f} mm over {check['n']} corners at "
                  f"{check['range_mm'][0]:.0f}-{check['range_mm'][1]:.0f} mm")
        if "median_mm" in plane:
            print(f"  depth points on the board lie {plane['median_mm']:+.2f} mm from its plane "
                  f"(std {plane['std_mm']:.2f} mm, {plane['n']} points)")

        result = {
            "schema": "d455-world/1", "created_utc": summary["created_utc"],
            "units": "millimetre",
            "pose_convention": "X_cam = R_world_to_cam @ X_world + t_world_to_cam",
            "calibration": "d405-only (calibrate_d405s.py): " + summary["world"],
            "session": str(session), "board": spec.__dict__,
            "serial": serial, "firmware": meta.get("firmware"),
            "R_world_to_color": R_wc.tolist(), "t_world_to_color": t_wc.tolist(),
            "R_world_to_depth": R_wd.tolist(), "t_world_to_depth": t_wd.tolist(),
            "color_position_world": centre.tolist(),
            "color_intrinsics": meta["color_intrinsics"],
            "depth_intrinsics": meta["depth_intrinsics"],
            "depth_scale_m": meta["depth_scale_m"], "depth_to_color": meta["depth_to_color"],
            "blackflys_used": [],
            "pnp": {"poses": len(rig["poses"][serial]), "corners": rig["corners"][serial],
                    "rms_px": rig["rms_px"][serial], "frame_sets": rig["poses"][serial]},
            "depth_check": check, "board_plane_check": plane,
            "depth_correction": ({"scale_error": check["linear_fit"]["scale_error"],
                                  "offset_mm": check["linear_fit"]["offset_mm"]}
                                 if "linear_fit" in check else None),
        }
        out = session / f"d405_world_{serial}.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        written.append(out)
        summary["cameras"][serial] = {"rms_px": rig["rms_px"][serial], "position_world_mm": centre.tolist(),
                                      "depth_check": check, "board_plane_check": plane}

        depth = cv.imread(str(session / f"pose_{world_pose:03d}" / f"{serial}_depth.png"),
                          cv.IMREAD_UNCHANGED)
        if depth is not None:
            i = meta["depth_intrinsics"]
            v, u = np.mgrid[0:depth.shape[0]:2, 0:depth.shape[1]:2]
            z = depth[::2, ::2].astype(float) * meta["depth_scale_m"] * 1000.0
            ok = (z > 50) & (z < 600)
            points = np.stack([(u[ok] - i["ppx"]) / i["fx"] * z[ok],
                               (v[ok] - i["ppy"]) / i["fy"] * z[ok], z[ok]], 1)
            world = (points - t_wd) @ R_wd
            near = np.linalg.norm(world[:, :2] - np.array(spec.size_mm) * [0.5, -0.5], axis=1) < 250
            cloud_points.append(world[near])
            cloud_colours.append(np.tile(np.array(TINTS[index % len(TINTS)][::-1], np.uint8),
                                         (int(near.sum()), 1)))

    positions = {s: np.array(c["position_world_mm"]) for s, c in summary["cameras"].items()}
    names = sorted(positions)
    print()
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            print(f"distance {names[a]} <-> {names[b]}: "
                  f"{np.linalg.norm(positions[names[a]] - positions[names[b]]):.1f} mm")
    medians = [c["board_plane_check"]["median_mm"] for c in summary["cameras"].values()
               if "median_mm" in c["board_plane_check"]]
    if len(medians) >= 2:
        summary["plane_disagreement_mm"] = float(max(medians) - min(medians))
        print(f"cameras disagree about the board plane by {summary['plane_disagreement_mm']:.2f} mm "
              "(largest difference of their median heights)")
    worst = max(rig["rms_px"].values())
    print("re-projection: " + ("GOOD" if worst < 0.5 else "ACCEPTABLE" if worst < 1.0 else
                               "POOR - recapture with the board held stiller / better lit")
          + f" (worst camera {worst:.2f} px)")

    (session / "d405_rig.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if cloud_points:
        ply = session / f"fused_pose_{world_pose:03d}.ply"
        write_ply(ply, np.concatenate(cloud_points), np.concatenate(cloud_colours))
        print(f"wrote {ply}")
    print(f"wrote {session / 'd405_rig.json'} and {len(written)} d405_world_<serial>.json")
    if install:
        for path in written:
            shutil.copyfile(path, HERE / path.name)
            print(f"installed {HERE / path.name}")
    return 0


# ------------------------------------------------------------------ capture
def capture(session: Path, size: str, fps: int, board: Path | None) -> int:
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        sys.exit(f"{exc}; run with the capture environment (sensor-data-collection/Python files/.venv)")
    try:
        import winsound
    except ImportError:
        winsound = None
    width, height = (int(v) for v in size.lower().split("x"))
    serials = sorted(d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices())
    if len(serials) < 2:
        sys.exit(f"found {len(serials)} RealSense camera(s); need at least two")
    specs = [BoardSpec.load(board)] if board else [BoardSpec.load(p) for p in BOARD_CANDIDATES]
    detectors = [make_detector(s.build()) for s in specs]
    locked = 0 if len(specs) == 1 else None      # index of the board that is in view

    def start(camera) -> bool:
        config = rs.config()
        config.enable_device(camera["serial"])
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        pipeline = rs.pipeline()
        try:
            profile = pipeline.start(config)
        except RuntimeError as exc:
            camera["problem"] = str(exc).splitlines()[0][:80]
            return False
        device = profile.get_device()
        depth_profile, colour_profile = profile.get_stream(rs.stream.depth), profile.get_stream(rs.stream.color)

        def intrinsics(p):
            i = p.as_video_stream_profile().get_intrinsics()
            return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx,
                    "ppy": i.ppy, "model": str(i.model), "coeffs": list(i.coeffs)}

        extrinsics = depth_profile.get_extrinsics_to(colour_profile)
        camera["meta"] = {
            "serial": camera["serial"], "firmware": device.get_info(rs.camera_info.firmware_version),
            "usb": device.get_info(rs.camera_info.usb_type_descriptor),
            "depth_scale_m": device.first_depth_sensor().get_depth_scale(),
            "depth_intrinsics": intrinsics(depth_profile), "color_intrinsics": intrinsics(colour_profile),
            "depth_to_color": {"rotation_col_major": list(extrinsics.rotation),
                               "translation_m": list(extrinsics.translation)}}
        camera["pipeline"], camera["last_frame"] = pipeline, time.perf_counter()
        print(f"{camera['serial']}: streaming {width}x{height} @ {fps} fps, USB {camera['meta']['usb']}",
              flush=True)
        return True

    def lost(camera, why) -> None:
        print(f"{camera['serial']}: lost ({why}); retrying", flush=True)
        if camera["pipeline"] is not None:
            try:
                camera["pipeline"].stop()
            except RuntimeError:
                pass
        camera["pipeline"], camera["retry_at"] = None, time.perf_counter() + 2.0
        camera["colour"], camera["found"] = None, {}
        camera["depths"].clear()

    cameras = []
    for serial in serials:
        camera = {"serial": serial, "pipeline": None, "retry_at": 0.0, "last_frame": 0.0, "meta": None,
                  "colour": None, "depths": deque(maxlen=5), "fresh": False, "found": {},
                  "moved": 99.0, "at_capture": None, "problem": ""}
        if not start(camera):
            print(f"{serial}: could not start ({camera['problem']})", flush=True)
            camera["retry_at"] = time.perf_counter() + 2.0
        cameras.append(camera)

    def displacement(a: dict, b: dict) -> float:
        shared = set(a) & set(b)
        if len(shared) < 4:
            return 99.0
        return float(np.median([np.linalg.norm(a[i] - b[i]) for i in shared]))

    session.mkdir(parents=True, exist_ok=True)
    cv.namedWindow(WINDOW, cv.WINDOW_NORMAL)
    cv.resizeWindow(WINDOW, min(640 * len(cameras), 1900), 400)
    captured, turn, still_since, message, flash_until = 0, 0, time.perf_counter(), "", 0.0
    try:
        while True:
            now = time.perf_counter()
            for camera in cameras:
                if camera["pipeline"] is None:
                    if now >= camera["retry_at"] and not start(camera):
                        camera["retry_at"] = now + 2.0
                    continue
                try:
                    ok, frames = camera["pipeline"].try_wait_for_frames(5)
                except RuntimeError as exc:
                    lost(camera, str(exc).splitlines()[0])
                    continue
                if not ok:
                    if now - camera["last_frame"] > 3.0:
                        lost(camera, "no frames for 3 s")
                    continue
                depth_frame, colour_frame = frames.get_depth_frame(), frames.get_color_frame()
                if not depth_frame or not colour_frame:
                    continue
                camera["last_frame"] = now
                camera["colour"] = np.asanyarray(colour_frame.get_data()).copy()
                camera["depths"].append(np.asanyarray(depth_frame.get_data()).copy())
                camera["fresh"] = True

            camera = cameras[turn % len(cameras)]  # detecting is the slow part: one camera per loop
            turn += 1
            if camera["fresh"] and camera["colour"] is not None:
                camera["fresh"] = False
                gray = cv.cvtColor(camera["colour"], cv.COLOR_BGR2GRAY)
                if locked is None:
                    counts = [len(detect(d, gray)) for d in detectors]
                    order = np.argsort(counts)
                    if counts[order[-1]] >= 12 and counts[order[-1]] >= 2 * counts[order[-2]]:
                        locked = int(order[-1])
                        print(f"board in view: {specs[locked].describe()}", flush=True)
                found = detect(detectors[locked], gray) if locked is not None else {}
                camera["moved"] = displacement(found, camera["found"])
                camera["found"] = found

            alive = [c for c in cameras if c["pipeline"] is not None and now - c["last_frame"] < 1.0
                     and c["colour"] is not None]
            seeing = [c for c in alive if len(c["found"]) >= MIN_CORNERS]
            if len(seeing) < 2 or any(c["moved"] > 1.0 for c in seeing):
                still_since = now
            compared = [displacement(c["found"], c["at_capture"]) for c in seeing if c["at_capture"]]
            new_pose = not compared or max(compared) > 25.0
            key = cv.waitKey(1) & 0xFF
            wanted = key == ord(" ") or (now - still_since > 1.2 and new_pose)
            if wanted and len(alive) < len(cameras):
                message = "waiting for " + ", ".join(c["serial"] for c in cameras if c not in alive)
            elif wanted and len(seeing) < 2:
                message = "the board must be visible in at least two cameras"
            elif wanted:
                folder = session / f"pose_{captured:03d}"
                folder.mkdir(exist_ok=True)
                for c in alive:
                    stack = np.stack(list(c["depths"])).astype(np.float32)
                    stack[stack == 0] = np.nan       # median of the valid readings only
                    with warnings.catch_warnings():  # pixels with no depth at all stay 0
                        warnings.simplefilter("ignore", RuntimeWarning)
                        depth = np.nan_to_num(np.nanmedian(stack, axis=0)).round().astype(np.uint16)
                    cv.imwrite(str(folder / f"{c['serial']}_color.png"), c["colour"])
                    cv.imwrite(str(folder / f"{c['serial']}_depth.png"), depth)
                    c["at_capture"] = dict(c["found"])
                (session / "cameras.json").write_text(
                    json.dumps({c["serial"]: c["meta"] for c in cameras if c["meta"]}, indent=2),
                    encoding="utf-8")
                if locked is not None:
                    specs[locked].save(session / "board.json")
                print(f"pose {captured:03d}: " + "   ".join(
                    f"{c['serial'][-4:]}: {len(c['found']):3d}" for c in cameras), flush=True)
                captured += 1
                message = f"captured pose {captured - 1:03d} - move the board"
                still_since, flash_until = now, now + 0.25
                if winsound:
                    winsound.MessageBeep()

            tiles = []
            for index, c in enumerate(cameras):
                if c["colour"] is None:
                    tile = np.zeros((360, 640, 3), np.uint8)
                    cv.putText(tile, f"{c['serial']}: no frames", (20, 180), cv.FONT_HERSHEY_SIMPLEX,
                               0.7, (0, 200, 255), 2)
                else:
                    tile = cv.resize(c["colour"], (640, 360), interpolation=cv.INTER_AREA)
                    scale = 640.0 / c["colour"].shape[1]
                    for point in c["found"].values():
                        cv.circle(tile, (int(point[0] * scale), int(point[1] * scale)), 3, (0, 255, 0), -1)
                    enough = len(c["found"]) >= MIN_CORNERS
                    label = f"{c['serial']}   {len(c['found'])} corners"
                    cv.putText(tile, label, (10, 26), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
                    cv.putText(tile, label, (10, 26), cv.FONT_HERSHEY_SIMPLEX, 0.65,
                               (0, 255, 0) if enough else (0, 200, 255), 2)
                cv.rectangle(tile, (0, 0), (639, 359), TINTS[index % len(TINTS)], 3)
                tiles.append(tile)
            view = np.hstack(tiles)
            if now < flash_until:
                view = cv.addWeighted(view, 0.4, np.full_like(view, 255), 0.6, 0)
            bar = np.zeros((40, view.shape[1], 3), np.uint8)
            status = f"poses: {captured}   " + (message or "lay the board FLAT on the platform first")
            cv.putText(bar, status, (10, 27), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv.imshow(WINDOW, np.vstack([view, bar]))
            if key in (ord("q"), 27) or cv.getWindowProperty(WINDOW, cv.WND_PROP_VISIBLE) < 1:
                break
    finally:
        for camera in cameras:
            if camera["pipeline"] is not None:
                try:
                    camera["pipeline"].stop()
                except RuntimeError:
                    pass
        cv.destroyAllWindows()
    print(f"{captured} poses in {session}", flush=True)
    return captured


# ------------------------------------------------------------------ selftest
def selftest() -> int:
    rng = np.random.default_rng(0)
    spec = BoardSpec.load(BOARD_CANDIDATES[0])
    obj = spec.object_points().astype(np.float64)
    centre = np.array([*np.array(spec.size_mm) / 2, 0.0])
    K = np.array([[650.0, 0, 640], [0, 650.0, 360], [0, 0, 1]])
    dist = np.array([-0.05, 0.05, 0.0005, -0.0005, -0.02])

    def look_at(position):
        z = centre - position
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, -1.0], z)
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.stack([x, np.cross(z, x), z])
        T[:3, 3] = -T[:3, :3] @ position
        return T

    truth = {"A": look_at(centre + [20, 10, -230.0]), "B": look_at(centre + [150, -30, -170.0]),
             "C": look_at(centre + [-120, 110, -180.0])}
    cameras = {s: (K, dist) for s in truth}
    observations = {}
    for pose in range(9):
        rvec = rng.normal(0, 0.25 if pose else 0.0, 3)
        T_board = to_T(rvec, rng.normal(0, 12 if pose else 0.0, 3))
        T_board[:3, 3] += centre - T_board[:3, :3] @ centre
        for serial, T in truth.items():
            pix = project(T @ T_board, obj, K, dist)
            inside = (pix[:, 0] > 0) & (pix[:, 0] < 1280) & (pix[:, 1] > 0) & (pix[:, 1] < 720)
            if pose == 3 and serial == "C":
                continue                          # a pose one camera misses
            ids = np.flatnonzero(inside)
            noisy = pix[ids] + rng.normal(0, 0.2, (len(ids), 2))
            if pose == 5 and serial == "B":
                noisy[0] += 40.0                  # a mis-decoded corner
            observations.setdefault(pose, {})[serial] = (ids, noisy)
    rig = solve_rig(observations, cameras, obj, log=lambda *_: None)
    reference, failed = rig["reference"], False
    for serial, T in truth.items():
        expected = T @ np.linalg.inv(truth[reference])
        got = rig["cameras"][serial]
        angle = np.degrees(np.linalg.norm(cv.Rodrigues(got[:3, :3] @ expected[:3, :3].T)[0]))
        shift = np.linalg.norm(-got[:3, :3].T @ got[:3, 3] + expected[:3, :3].T @ expected[:3, 3])
        print(f"{serial}: position error {shift:.3f} mm, rotation error {angle:.4f} deg, "
              f"re-projection RMS {rig['rms_px'].get(serial, float('nan')):.3f} px")
        failed |= shift > 0.3 or angle > 0.05 or not rig["rms_px"].get(serial, 9) < 0.4
    failed |= rig["dropped_corners"] < 1
    print("selftest FAILED" if failed else "selftest passed")
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solve", type=Path, default=None, metavar="SESSION",
                        help="skip the capture and solve this session folder")
    parser.add_argument("--out", type=Path, default=Path("C:/tactile_calib"),
                        help="where a new session folder is created")
    parser.add_argument("--board", type=Path, default=None,
                        help="board.json; default: whichever of board/ (9 mm, 11x15) and "
                             "board_18mm/ (18 mm, 8x11) is in view")
    parser.add_argument("--size", default="1280x720", help="colour and depth size (equal on a D405)")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--install", action="store_true",
                        help="also copy d405_world_<serial>.json into calibration/")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        return selftest()
    if args.solve is not None:
        return solve_session(args.solve.expanduser().resolve(), args.board, args.install)
    session = args.out / time.strftime("d405s_cal_%Y%m%d_%H%M%S")
    if capture(session, args.size, args.fps, args.board) < 3:
        print("fewer than 3 poses captured; not solving")
        return 1
    return solve_session(session, args.board, args.install)


if __name__ == "__main__":
    raise SystemExit(main())
