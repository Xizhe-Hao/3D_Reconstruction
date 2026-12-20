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

## Four-D405 campaign

The campaign scripts operate on the two package layouts described in [transfer/DRIVE.md](transfer/DRIVE.md). Keep the private dataset and generated pages outside the source tree. Dependencies include Python 3.10+, NumPy, SciPy, OpenCV and PyTorch 2.6+. Run from this directory.

```sh
python -m unittest -v
(cd transfer && python -m unittest -v)
# DATA has the current package README, sessions.csv, calibration, signals and samples.
python campaign.py "$DATA" "$OUT/signals"
python report.py "$DATA" "$OUT/signals.html" "$OUT/signals"
python generalization.py "$DATA" "$OUT/heldout"
python surface.py "$DATA" "$OUT/maps"
python campaign.py "$DATA" "$OUT/joint" --surface "$OUT/maps"
python report.py "$DATA" "$OUT/joint.html" "$OUT/joint" --surface "$OUT/maps"
python predict_campaign.py "$OUT/joint/shared.pt" sensor_raw.csv "$OUT/inference.npz"
```

When new samples are still arriving, run the optional CPU controller instead of running surface and joint training manually. Only give it a directory where completed archives are published atomically.

```sh
python build_live.py "$DATA" "$OUT/live" "$OUT/maps" --minutes 55
```

Check latest.json and the selected snapshot's summary.json. The signal-only run and joint runs are different fits. Never compare pooled surface metrics across snapshots with different test coverage. The validation criterion is loaded-frame force MAE divided by 5, local sink MAE divided by 3, centre error divided by 10, plus visible dent MAE if available. When zero validation sessions have maps the selected model has **not** been selected on surface performance. Only snapshots with both train and test maps are published. Sample selection by measured force biases the surface benchmark toward holds.

Registration uses the measured unloaded top plane, paired black pad components, the 21.5 mm pitch, and a rigid lattice fit for each view. The board and array orientations are specific to this rig. Array columns follow rotated world +x and rows follow rotated world -y. At least two pose estimates must agree. Inspect fits on new rigs and re-evaluate this convention when the camera board or film rotates. Per-cell displacement is the median of agreeing camera-specific height differences relative to three unloaded frames. The joint benchmark requires multiple views and excludes the nominal loaded punch footprint with a 5 mm safety margin. Round and twin footprints use declared diameters, the triangle and hemisphere use conservative bounding circles. The mask cannot guarantee that every occlusion has been removed.

Each sample uses before-contact baseline subtraction and histories ending at the current frame. The dense network and both convolutional comparators learn absolute or local features. The shared model encodes each pad with the same weights. Sorted readings and pooled features predict force and local sink without pad identifiers. Positive normalized response weights determine the centre, and position-dependent kernel superposition gives the displacement field. The spatial weights are latent and do not constitute a calibrated pressure map. The structural tests include reflection symmetry, temporal causality, registration with missing pads, and reconstruction from viewer parameters.

The primary split holds out exact planned xy coordinates across materials, shapes and repeats. The pilot for each sponge is excluded. Stress tests in generalization.py hold out hemispherical and twin tips together, or one sponge at a time. Changes in tip, position and sponge are partly confounded by the original design. Position is the nominal centre, not independently measured centre of pressure. Use raw sensor input only for inference. The first three seconds must be unloaded. Results have 45×45 normal drops, predicted force, local sink and one contact centre per frame. Positions below the 1 N gate are undefined. Multiple contacts are not individually localized.

## Four-camera replay with tactile control points

Use the sensor campaign paths from above. Install FFmpeg with libx264. Prepare a private copy of the pilot02 viewer with a local Three.js r160 module and its OrbitControls under vendor/build and vendor/examples/jsm respectively. The web directory should stay outside Git.

```sh
mkdir -p "$VIEWER/campaign"
python controller.py "$CAMPAIGN" "$MAPS" "$SHARED_CHECKPOINT" "$VIEWER/campaign"
python rig_media.py "$CAMPAIGN" "$VIEWER/campaign"
cp rig_view.html "$VIEWER/campaign/index.html"
cp rig.js "$VIEWER/campaign/"
python "$VIEWER/serve.py" 8765
```

Open http://127.0.0.1:8765/campaign/ and choose a held-out position. Use the video range for an RGB clip, the full timeline for signals or the keyframe buttons for synchronized depth. An optional progress.json, generated by transfer/status.py, holds only aggregate transfer counters and a timestamp. Its total size extrapolates bytes per tactile frame for loose folders. No keyframe or signal bytes are added to the original archive total.

The shared force and centre checkpoint must come from the matching signal-only training split. The control head operates on local tactile history, predicted sink and relative offsets to the predicted centre. It predicts independent downward amplitudes at 64 knots and fits a shared Gaussian diffusion width. The comparison uses 16 knots with the same head and loss. Validation chooses the step independently for each model. If no validation maps exist the step count is fixed. The display always uses 64 knots. Measured maps use the registration and visibility gates in mask.py. A reference with a known load over 1 N or sink over 0.25 mm is discarded. Missing references and masked cells are never rendered as measured. The planned centre is approximate and multi-tip conditions give a single aggregate centre. Test scores are pooled over visible cells, including unloaded frames. Dent scores use only cells exceeding 1 mm observed displacement.

All frame joins use the capture index. Clip MP4 time is an encoding index at 6 fps. The signal clock controls playback. A missing camera frame leaves a blank tile. Depth tiles are pseudocoloured raw camera depth. The reconstructed surface is in millimetres. Transfer tools read only complete ZIP members, validate CRCs, and keep incomplete archives separate. Run both test suites before publishing changes.

```sh
python -m unittest -q
(cd transfer && python -m unittest -q)
```

### Continuous depth and live clip updates

After rig_media.py, run `python continuous.py "$CAMPAIGN" "$MAPS" "$VIEWER/campaign"` to append measured clip surfaces. Only sessions with accepted calibration, reference and map supervision are eligible. All four indexed streams must be present within 40 ms of the tactile sample. At each visible cell require two agreeing views. Overlaps with the original keyframes must reproduce the same quantized measurements and mask. The additional clip labels are only used for display. The benchmark still uses the original stratified keyframes.

The optional refresh_clips.py helper polls the Mac relay receipts during an active download. It expects the analysis-clip directory and runs/controls-v3/site in the supplied destination workspace. It exports previews on the CPU, copies only derived files to the loopback viewer, and rebuilds the control comparison when all 62 sample packs arrive. The progress monitor supports --while-active for the lifetime of the local OAuth process. Reload the viewer to load newly published clips and weights.

Run clip_tiles.py with the same campaign and output arguments as rig_media.py after continuous.py. It exports depth previews from the existing clip archives, enforcing the same 40 ms time threshold. Reload the loopback viewer to pick up the new previews. Raw millimetre reconstruction continues to use the original depth PNGs. Registration uses the retained initial RGB reference, and no additional RGB stream is needed for producing the visible-surface targets.
