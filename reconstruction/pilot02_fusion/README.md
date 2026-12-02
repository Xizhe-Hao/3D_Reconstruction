# pilot02 surface reconstruction (2 × D405 + 3 RGB via DA3 + punch from force gauge)

Time-resolved height map of the sponge top for the pilot02 session (2026-11-23, 2140 frames @ 6 Hz, 12 presses),
aligned frame-by-frame with the 4×4 Velostat readings and the Mark-10 load/indentation.

## Pipeline (`recon/`)
| step | script | output |
|---|---|---|
| sponge frame + punch geometry from D405-754 rest frames | `geom.py`, `punch_*.py` | `geometry.json` |
| RGB view poses relative to D405-754 | `poses*.py` | `poses.json` |
| per-frame DA3 (D405-754 colour + RGB 0/1/2), affine depth fit to D405, height maps on a 2 mm grid | `run_recon.py SHARD NSHARD` (1 GPU per shard) | `cache/shard_*.npz` (HD = D405-754, HV = per-view DA3) |
| D405-845 → D405-754 registration: SIFT matches between the two colour images, lifted to 3D with each camera's depth, RANSAC Kabsch | `d405b_feat.py` | `d405b_reg.json` (rest-frame height diff vs 754: median −0.36 mm, p90 1.3 mm) |
| D405-845 height maps for all frames | `d405b.py heights` | `cache/hd845.npz` |
| fusion + export for the viewer | `fuse.py` | `viewer_data/{heights.bin,source.bin,meta.json,mask.npy,texture.jpg}` |
| seek-friendly per-view videos for the viewer | `make_videos.sh` | `viewer_data/video/*.mp4` |

`fuse.py` priority per cell and frame: both D405 (mean if they agree within 3 mm) → one D405 → RGB/DA3 (plane-corrected to D405 per frame,
view closest to the median) → punch footprint clamped to the punch bottom (surface + force-gauge travel − contact distance) → Laplace fill.
The sponge mask is the convex hull of the flat top seen by the D405s at rest. Source codes are stored per cell in `source.bin`
(`meta.json → source_codes`): 1 D405-754, 2 D405-845, 3 both, 4 punch bottom, 5 interpolated, 6/7/8 RGB cam 0/1/2.

Note: the strip of sponge directly in front of the punch (camera 0/2 side) is occluded by the punch shaft for both D405s. It is RGB/interpolated
only and unreliable (the viewer greys it out). A third depth camera aimed at that strip would fix it.

## Checks (all 2140 frames)
- surface drop next to the punch vs force-gauge indentation: r = 0.953, median |diff| 2.7 mm
- dent volume vs load r = 0.944, vs tactile response r = 0.959; tactile response vs load r = 0.982
- per-view DA3 residual to D405 after plane correction: 0.9 / 5.1 / 1.4 mm (view 1 rarely passes the 4 mm gate and is effectively unused)

## Viewer (`viewer/index.html`)
Copy `viewer_data/*` next to `index.html`, then run `python3 -m http.server 8765` → `http://127.0.0.1:8765/`
(`?f=<frame>` opens at a frame, `?c=src` opens in data-source colouring).
It has a 3D surface (colour by drop / texture / data source / height), synced videos of all six cameras,
load/indentation/drop/tactile time series, a profile through the punch and the 4×4 pad map.

## `analysis/`
Earlier checks: tactile ↔ force (`analysis_tactile_force.py`), D405-only deformation field (`d405_field.py`),
DA3-vs-D405 metric check (`eval_rgb_vs_d405.py`), session builder for the repo pipeline (`make_session_pilot02.py`), env setup on the 5090 box.
Paths point at the rsi-5090 layout (`/mnt/afs_engine/linrui/sensor_recon`).

## Tactile → surface model (tac2surf, 2026-12-02)

- `recon/tac2surf.py prep` builds the grid-Laplacian eigenbasis and FPS nodes. `recon/tac2surf.py run GPU variant:fold ...` trains one leave-one-press-out fold (presses 3–12), about 30 s per fold on an RTX 5090.
- `EXPORT=1 python recon/tac2surf_eval.py` aggregates the runs into `viewer_data/model/{results.json, pred_*.bin}`.
- Variants:
  - B0 zero displacement;
  - B1 per-vertex ridge;
  - B2 single-frame nodes+diffusion;
  - B3 temporal + dense decoder;
  - **M**: temporal (GRU per pad, 6 s causal window) → 64 nodes → heat-kernel diffusion;
  - ablations: fixed τ, K=16/128, W=6.
- Results, test folds, dent cells (drop > 1 mm), median / p90 error in mm:

| variant | dent median / p90 | unloading dent median |
|---|---|---|
| B0 | 2.50 / 7.88 | — |
| B1 | 0.33 / 1.06 | 0.64 |
| B2 | 0.62 / 2.08 | 1.09 |
| B3 | 0.32 / 1.27 | 0.41 |
| M | 0.56 / 1.96 | 0.56 |
| A_K128 | 0.48 / 1.68 | 0.49 |

  - Temporal context helps: B2 → M halves the unloading error.
  - More nodes help.
  - With a single press location, the node/diffusion structure does not beat the dense decoder or ridge. Testing its value needs multi-location data (pilot03).

## Viewer

- `viewer/serve.py 8765` is a static server with HTTP Range support, needed for video seeking and sync.
- Pages:
  - `index.html`: 3D reconstruction, per-camera source colouring with an isolate selector, and the 6 source videos;
  - `method.html`: how the reconstruction works;
  - `compare3d.html`: 3D overlay of the model prediction (wireframe coloured by error, M control nodes as spheres) on the translucent measured surface, per test frame;
  - `model.html`: model design and results. Summary data is embedded; the per-frame comparison needs `heights.bin` and `model/pred_*.bin` next to it. Rebuild it from `model_template.html` by replacing `__DATA__`.
