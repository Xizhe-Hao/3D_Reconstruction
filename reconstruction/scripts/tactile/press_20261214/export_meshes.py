"""Key frames of press_20261214 as meshes, two ways, to look at and compare.

  heightmap mesh: the fusion the labels use (per-camera median height per cell, mean over cameras), here on a 1 mm
                  grid, cells joined into triangles. One height per (x, y): no side walls, no overhangs.
  TSDF mesh:      the four depth maps integrated into a truncated signed distance volume (Open3D), surface from
                  marching cubes. A full 3-D surface, side walls included.

  python -I export_meshes.py --disk <folder of unpacked sessions> --data <.../press_20261214> --out <dir> [session ...]
Per session two key frames: before the first press and the middle of the deepest hold. Writes
<session>_<rest|deep>_heightmap.ply / _tsdf.ply (mm, world frame, vertex colours), <session>_compare.png and
summary.json (height of the TSDF surface seen from above minus the height map).
Needs numpy, opencv, open3d, pandas, matplotlib.
"""
import os, sys, json, glob
import numpy as np, cv2, pandas as pd, open3d as o3d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import presslib as L

def arg(n, d=None): return sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
DISK, DATA, OUT = arg("--disk"), arg("--data"), arg("--out")
ROI = (-10.0, 170.0, -175.0, 60.0); ZR = (20.0, 110.0)      # x0, x1, y0, y1 and z range kept, mm
CELL = 1.0; VOXEL = 1.0; TRUNC = 4.0; JUMP = 6.0            # JUMP: height step (mm) across which the height map is not joined

def read(s, serial, frame):
    d = cv2.imread(f"{DISK}/{s}/d405_{serial}/depth/{frame:09d}.png", cv2.IMREAD_UNCHANGED)
    c = cv2.imread(f"{DISK}/{s}/d405_{serial}/color/{frame:09d}.jpg", cv2.IMREAD_COLOR)
    return d, c

def prepared(raw, colour, w, edge_mm=2.0):
    """Corrected depth image (mm, 0 = dropped) and the colour image resampled onto the depth pixels (RGB)."""
    i = w["depth_intrinsics"]; z = raw.astype(np.float32) * float(w["depth_scale_m"]) * 1000.0; ok = z > 0
    g = np.where(ok, z, np.nan)
    with np.errstate(invalid="ignore"):
        step = np.max([np.abs(g - np.roll(g, sh, a)) for a in (0, 1) for sh in (1, -1)], 0)
        ok &= np.nan_to_num(step, nan=np.inf) < edge_mm * np.maximum(z, 1.0) / 200.0
    c = w.get("depth_correction") or {"offset_mm": 0.0, "scale_error": 0.0}
    z = np.where(ok, (z - c["offset_mm"]) / (1.0 + c["scale_error"]), 0).astype(np.float32)
    v, u = np.mgrid[0:i["height"], 0:i["width"]]
    zz = np.where(ok, z, 300.0)
    P = np.stack([(u - i["ppx"]) / i["fx"] * zz, (v - i["ppy"]) / i["fy"] * zz, zz], -1).reshape(-1, 3)
    e = w["depth_to_color"]; R = np.asarray(e["rotation_col_major"], float).reshape(3, 3).T; t = np.asarray(e["translation_m"], float) * 1000.0
    ci = w["color_intrinsics"]; K = np.array([[ci["fx"], 0, ci["ppx"]], [0, ci["fy"], ci["ppy"]], [0, 0, 1.0]])
    px, _ = cv2.projectPoints((P @ R.T + t).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, np.asarray(ci["coeffs"], float))
    px = px.reshape(i["height"], i["width"], 2).astype(np.float32)
    rgb = cv2.remap(colour, px[..., 0], px[..., 1], cv2.INTER_LINEAR)[..., ::-1] if colour is not None else np.full(z.shape + (3,), 128, np.uint8)
    return z, np.ascontiguousarray(rgb)

def world_points(z, rgb, w):
    i = w["depth_intrinsics"]; v, u = np.nonzero(z > 0); zz = z[v, u]
    P = np.stack([(u - i["ppx"]) / i["fx"] * zz, (v - i["ppy"]) / i["fy"] * zz, zz], 1)
    R, t = np.asarray(w["R_world_to_depth"], float), np.asarray(w["t_world_to_depth"], float)
    return (P - t) @ R, rgb[v, u]

def heightmap_mesh(views, W):
    nx, ny = int((ROI[1] - ROI[0]) / CELL), int((ROI[3] - ROI[2]) / CELL)
    hs, csum, cn = [], np.zeros((ny * nx, 3)), np.zeros(ny * nx)
    for serial, (z, rgb) in views.items():
        P, C = world_points(z, rgb, W[serial]); m = (P[:, 2] > ZR[0] - 50) & (P[:, 2] < ZR[1] + 40); P, C = P[m], C[m]
        hs.append(L.cell_median(P, ROI, CELL))
        ix = np.floor((P[:, 0] - ROI[0]) / CELL).astype(int); iy = np.floor((P[:, 1] - ROI[2]) / CELL).astype(int)
        m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny); f = iy[m] * nx + ix[m]
        for k in range(3): csum[:, k] += np.bincount(f, C[m, k], ny * nx)
        cn += np.bincount(f, minlength=ny * nx)
    st = np.stack(hs); n = np.isfinite(st).sum(0)
    with np.errstate(invalid="ignore"): H = np.where(n > 0, np.nansum(st, 0) / np.maximum(n, 1), np.nan)
    H[(H < ZR[0]) | (H > ZR[1])] = np.nan
    col = (csum / np.maximum(cn, 1)[:, None] / 255.0)
    yy, xx = np.mgrid[:ny, :nx]; V = np.stack([ROI[0] + (xx + 0.5) * CELL, ROI[2] + (yy + 0.5) * CELL, np.nan_to_num(H)], -1).reshape(-1, 3)
    idx = np.arange(ny * nx).reshape(ny, nx); a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    q = np.stack([H[:-1, :-1], H[:-1, 1:], H[1:, :-1], H[1:, 1:]])
    good = np.isfinite(q).all(0) & (q.max(0) - q.min(0) < JUMP)
    T = np.vstack([np.stack([a[good], b[good], d[good]], 1), np.stack([a[good], d[good], c[good]], 1)])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(T))
    m.vertex_colors = o3d.utility.Vector3dVector(col); m.remove_unreferenced_vertices(); m.compute_vertex_normals()
    return m, H

def tsdf_mesh(views, W):
    vol = o3d.pipelines.integration.ScalableTSDFVolume(voxel_length=VOXEL, sdf_trunc=TRUNC, color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    for serial, (z, rgb) in views.items():
        w = W[serial]; i = w["depth_intrinsics"]
        K = o3d.camera.PinholeCameraIntrinsic(i["width"], i["height"], i["fx"], i["fy"], i["ppx"], i["ppy"])
        E = np.eye(4); E[:3, :3] = np.asarray(w["R_world_to_depth"], float); E[:3, 3] = np.asarray(w["t_world_to_depth"], float)
        im = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(rgb), o3d.geometry.Image(z), depth_scale=1.0, depth_trunc=400.0,
                                                                convert_rgb_to_intensity=False)
        vol.integrate(im, K, E)
    m = vol.extract_triangle_mesh()
    m = m.crop(o3d.geometry.AxisAlignedBoundingBox([ROI[0], ROI[2], ZR[0]], [ROI[1], ROI[3], ZR[1]]))
    lab, cnt, _ = m.cluster_connected_triangles(); lab, cnt = np.asarray(lab), np.asarray(cnt)
    m.remove_triangles_by_mask(cnt[lab] < 400); m.remove_unreferenced_vertices(); m.compute_vertex_normals()
    return m

def scene_of(m):
    sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(m)); return sc

def render(m, eye, target, up=(0, 0, 1), fov=38.0, size=(900, 700), colour=False):
    """Ray-cast picture (no display needed): grey Lambert shading, or the vertex colours shaded."""
    sc = scene_of(m)
    rays = sc.create_rays_pinhole(fov_deg=fov, center=list(target), eye=list(eye), up=list(up), width_px=size[0], height_px=size[1])
    hit = sc.cast_rays(rays); t = hit["t_hit"].numpy(); n = hit["primitive_normals"].numpy(); ok = np.isfinite(t)
    d = rays.numpy()[..., 3:]; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    n = np.where((n * d).sum(-1, keepdims=True) > 0, -n, n)
    light = np.array([0.35, -0.45, 0.82]); light /= np.linalg.norm(light)
    sh = 0.25 + 0.75 * np.clip((n * light).sum(-1), 0, 1)
    if colour:
        tri = np.asarray(m.triangles)[np.where(ok, hit["primitive_ids"].numpy(), 0)]; uv = hit["primitive_uvs"].numpy()
        vc = np.asarray(m.vertex_colors); bw = np.stack([1 - uv[..., 0] - uv[..., 1], uv[..., 0], uv[..., 1]], -1)
        base = (vc[tri] * bw[..., None]).sum(-2) * (0.55 + 0.45 * sh[..., None])
    else: base = np.repeat(sh[..., None], 3, -1) * np.array([0.78, 0.8, 0.86])
    return np.where(ok[..., None], np.clip(base, 0, 1), 1.0)

def top_height(m):
    """Height of the mesh seen from straight above, on the height-map grid."""
    nx, ny = int((ROI[1] - ROI[0]) / CELL), int((ROI[3] - ROI[2]) / CELL); yy, xx = np.mgrid[:ny, :nx]
    r = np.zeros((ny, nx, 6), np.float32); r[..., 0] = ROI[0] + (xx + 0.5) * CELL; r[..., 1] = ROI[2] + (yy + 0.5) * CELL; r[..., 2] = 300.0; r[..., 5] = -1.0
    t = scene_of(m).cast_rays(o3d.core.Tensor(r))["t_hit"].numpy()
    return np.where(np.isfinite(t), 300.0 - t, np.nan)

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(OUT, exist_ok=True); W = L.load_worlds(DATA + "/calibration"); flags = {"--disk", "--data", "--out"}
    names = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in flags] or ["B_B2_r3-on-pads", "B_A1_r3-left", "B_C1_r3-on-pads"]
    summary = {}
    for s in names:
        fl = pd.read_csv(glob.glob(f"{DATA}/sessions/{s}/**/force_labels.csv", recursive=True)[0]); tr = fl.travel_mm.values
        deep = fl.frame_index.values[np.nan_to_num(tr) > np.nanmax(tr) - 0.3]; first = fl.frame_index.values[np.argmax(np.nan_to_num(tr) > 2.0)]
        keys = {"rest": int(max(first - 12, 0)), "deep": int(deep[len(deep) // 2])}
        fig, ax = plt.subplots(len(keys), 5, figsize=(26, 5.6 * len(keys))); summary[s] = {}
        for r, (kn, frame) in enumerate(keys.items()):
            views = {}
            for serial in L.SERIALS:
                d, c = read(s, serial, frame)
                if d is not None: views[serial] = prepared(d, c, W[serial])
            mh, H = heightmap_mesh(views, W); mt = tsdf_mesh(views, W)
            o3d.io.write_triangle_mesh(f"{OUT}/{s}_{kn}_heightmap.ply", mh); o3d.io.write_triangle_mesh(f"{OUT}/{s}_{kn}_tsdf.ply", mt)
            T = top_height(mt); diff = T - H; both = np.isfinite(diff); flatd = diff[both & (np.abs(diff) < 3)]
            summary[s][kn] = dict(frame=frame, cameras=len(views), heightmap_triangles=len(mh.triangles), tsdf_triangles=len(mt.triangles),
                                  heightmap_cells=int(np.isfinite(H).sum()), tsdf_cells_from_above=int(np.isfinite(T).sum()), cells_both=int(both.sum()),
                                  tsdf_minus_heightmap_median_mm=float(np.median(diff[both])), within_0p5mm=float((np.abs(diff[both]) < 0.5).mean()),
                                  within_1mm=float((np.abs(diff[both]) < 1).mean()), spread_std_mm_where_within_3mm=float(flatd.std()))
            c0 = np.array([(ROI[0] + ROI[1]) / 2, (ROI[2] + ROI[3]) / 2, 45.0]); eye = c0 + np.array([105.0, -235.0, 215.0])
            pics = [(render(mh, eye, c0), "height-map mesh"), (render(mt, eye, c0), "TSDF mesh"), (render(mh, eye, c0, colour=True), "height-map mesh, colour"),
                    (render(mt, eye, c0, colour=True), "TSDF mesh, colour")]
            for a, (im, t) in zip(ax[r], pics): a.imshow(im); a.set_title(f"{s}  {kn} (frame {frame}): {t}", fontsize=10); a.axis("off")
            q = ax[r][4].imshow(diff, origin="lower", extent=ROI, vmin=-2, vmax=2, cmap="RdBu"); plt.colorbar(q, ax=ax[r][4], fraction=0.046)
            ax[r][4].set_title("TSDF surface from above minus height map (mm)", fontsize=10)
            print(s, kn, summary[s][kn], flush=True)
        plt.tight_layout(); plt.savefig(f"{OUT}/{s}_compare.png", dpi=60); plt.close(fig)
    json.dump(dict(settings=dict(cell_mm=CELL, voxel_mm=VOXEL, trunc_mm=TRUNC, join_limit_mm=JUMP, roi=ROI, z=ZR), sessions=summary), open(f"{OUT}/summary.json", "w"), indent=1)
    print("wrote", OUT)
