# Four-view tactile reconstruction

Run these commands from this directory. Python 3.10+, NumPy, OpenCV and PyTorch 2.6+ are sufficient. No video, capture metadata or weights are committed. The HTML export embeds test data and should be kept with the dataset.

## Reproduce the fixed-position control

Use the existing pilot02 viewer's meta.json, heights.bin and source.bin. Set W to a separate output folder.

```sh
python pilot.py "$PILOT02_VIEWER_DATA" "$W/clips"
python train.py "$W/clips" "$W/run" --by press --test press04 press08 press12 --val press07 press10
python export.py "$W/clips" "$W/run" "$W/replay.html"
python -m unittest -v test_tactile4
```

The pilot is cropped around the fixed punch. There is no independent position label. Its sensor frame was never registered, so any learned kernel centres here are latent coordinates. Disable position scoring and output for this control. Seven whole presses train, two select checkpoints, three test. Six surrounding frames on each side are included. Source codes 1–3 count as depth supervision. Code 4 (travel-based punch bottom) is auxiliary training supervision only. Interpolated cells and RGB-only estimates do not enter the scores. The original rest, geometry and synchronization were computed upstream for the recording. This is a within-recording development benchmark, not an independent validation dataset.

## Four cameras

The adapter targets the PNG layout in dataset/package_d405_sessions.py on main at 8f1b47d. Check actual recordings before training. The adapter expects calibration/d405_world_SERIAL.json and sessions/NAME/{sensor_raw.csv,force_alignment/force_labels.csv,d405_SERIAL/{frames.csv,d455.json,depth/NNNNNNNNN.png}}. Use a different output folder from pilot02.

```sh
python reconstruct.py "$DATA" registration.json "$W/four"
python train.py "$W/four" "$W/position" --by position --test 0,0 --val 21.5,10.75
python export.py "$W/four" "$W/position" "$W/position.html"
python infer.py sensor_raw.csv "$W/position/field.pt" prediction.npz
```

The validation and test coordinates above are examples. Use --test=-21.5,10.75 for a negative leading value. Repeat with held-out coordinates across all sponges and tips, then with --by indenter and --by sponge. Separate interpolation from edge extrapolation. Report individual held-out groups including weak signals between pads. Check whether a tip occurs at only one position before attributing an error to position alone. A training job may use --device cuda when appropriate. The default runs on CPU.

Registration file example for a hypothetical aligned film, in millimetres. Replace every value with session measurements. Annotate at least three non-collinear pad centres from unloaded images projected into world XY. The film can move between sessions. Confirm row/column orientation and inspect the residuals. Use a z range that includes the sponge throughout compression while excluding the platform. xy is the planned centre relative to the film centre (+x along columns, +y along rows). It is only a proxy for contact location, especially for a twin tip. Do not infer target locations from the sensor responses.

```json
{"NAME":{"pad_world_xy":{"r1c1":[-32.25,-32.25],"r1c4":[32.25,-32.25],"r4c1":[-32.25,32.25]},
         "z_bounds":[10,55],"xy":[0,0],"sponge":"A","indenter":"B1","rest_s":3}}
```

Each view uses its own depth scale and offset correction. Reject depth edges and matches beyond 40 ms. Estimate an unloaded reference per view, fuse differences within 1.5 mm of the median, keep single-view cells marked in the source bit mask, and leave unresolved cells unknown. Verify coverage, registration, inter-view disagreement and whether the punch is visible in the depth range before treating the maps as supervision. This adapter does not segment a moving indenter explicitly. Never count completed surfaces as measured geometry.

## Prediction and evaluation

The input is the last 24 samples of the 4×4 array at roughly 6 Hz. Reset at clip boundaries and gaps above 0.4 s. The standalone inference command requires an initial hands-off period. It only reads timestamps, frame index and ADC channels. Output is normal force in N, centre in mm above 1 N when position training is enabled, and a 45×45 vertical displacement field on a 2 mm grid (positive down). It does not estimate shear or lateral displacement.

The dense baseline uses a GRU and a coarse field upsampled bilinearly. The kernel variants learn nonnegative shares of the total force, offsets from the 16 pads, positive effective compliances and anisotropic widths. Their weighted centroid gives the contact centre. Each local force times compliance sets the amplitude of a Gaussian depression. These are modelling assumptions. The shares are non-unique and have no independent pressure supervision. At near-zero load the kernel model cannot represent persistent dents well. Compare a single frame to the temporal variant to assess hysteresis. The spatial second-difference penalty discourages sharp artifacts in missing regions.

Choose checkpoints by validation force MAE / 5 plus weighted shape MAE (7× for measured drops over 1 mm) and, for multi-position data, mean contact L1 position error / 20. Test position uses Euclidean distance on frames over 1 N. Dent metrics pool visible cells with measured depression over 1 mm. The viewer displays per-frame visible MAE separately from pooled dent MAE and p90. Display quantization is 0.05 mm. Unmeasured regions remain unverified even when the prediction looks smooth.
