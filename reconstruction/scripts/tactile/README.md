# Tactile-only prediction of force and deformation

Analysis scripts and replay pages for the two press datasets recorded with the 4x4 Velostat film on a
sponge. The film is the only model input. The Mark-10 (force, crosshead travel) and the RealSense D405
depth cameras (surface height) provide the training labels.

| folder | dataset | question it answers |
|---|---|---|
| `pilot02/` | `pilot02_20261123_share` (one position, 12 presses, 4 Blackfly + 2 D405) | Can the film predict force, indentation depth and the deformation map at one fixed position? |
| `d405_4x4/` | `share_d405_4x4` (9 sessions, a different pad pair in each, 3 D405) | How much worse is the prediction at a position the model has never seen? |

The datasets are not in the repository (a single session is several GB). Download them from the shared
Drive folder and unzip them anywhere.

## Setup

Any Python 3.10+ with these packages works; `reconstruction/.venv-mvtracker` already has them.

```
pip install numpy pandas scipy scikit-learn opencv-python
```

No GPU is needed. Every script here runs in seconds to a few minutes on a laptop.

## How the scripts find files

Each script takes `--work <folder>`: the working folder where results are written (default: the current
folder). `reconstruction/outputs/` is ignored by git and is a good place for it. Results of one step
are read by the next step from the same working folder.

## `d405_4x4/`: nine positions

`--data` is either the `share_d405_4x4` folder itself or a folder that holds the unzipped download
parts (`<part>/share_d405_4x4/...`); files are looked up across all parts.

Run in this order (shown with `W=reconstruction/outputs/d405_4x4`, `D=<where the data is>`):

| step | command | writes |
|---|---|---|
| 1 | `python d405_4x4/survey.py --work W --data D` | prints a summary per session (frames, labels, 4x4 response at the deepest press) |
| 2 | `python d405_4x4/analyze.py --work W --data D` | `analysis.npz`, `analysis.json`: force and sink predictions, seen and unseen position |
| 3 | `python d405_4x4/build_maps.py group7_row4_right 262122272754,427622273990 --work W --data D` | `maps_group7_row4_right.npz`: fused height maps (2 mm cells) for every frame |
| 4 | `python d405_4x4/train_maps.py --work W --data D` | `maps_pred_group7.npz`: measured and tactile-predicted surface-drop maps |
| 5 | `python d405_4x4/export_page.py --work W --data D` | `page/`: the replay page and its data |

Step 3 takes a session name and a comma-separated list of camera serials, and needs the depth images
of those cameras. Steps 4 and 5 are written for `group7_row4_right`, the only session whose depth
images from two cameras were available when this was made; change the session name in `train_maps.py`
and `export_page.py` to use another one. The map error numbers shown on the page are set by hand in
`export_page.py` (`out["map"]`) from the output of step 4.

How the two tests in step 2 differ:

- **Position seen**: one press is held out; the other presses of that session and all other sessions
  are in training. Features are the 16 pad responses.
- **Position never seen**: the whole session is held out. Features are the sorted pad responses and
  summaries (sum, sum of squares, number of active pads), so the model does not depend on which pad
  is which.

## `pilot02/`: one position

The working folder must contain the dataset as `share/` (the merged download parts, with
`frames_aligned.csv`, `d405_<serial>/`, `calibration/`, `video/` directly inside).

| step | command | writes |
|---|---|---|
| 1 | `python pilot02/build_heightmaps.py --work W` | `heightmaps.npz`: D405 height maps for every frame |
| 2 | `python pilot02/train_predict.py --work W` | `predictions.npz`, `summary.json`: force, depth and deformation map, leave one press out |
| 3 | `python pilot02/test_v4_calibration.py --work W --v4-model <pad_calibration/model.json>` | `v4_force.json`: the same force test using the v4 dead-weight calibration |
| 4 | `python pilot02/export_viewer.py --work W` | `viewer/`: local page, reads images and videos from `../share/` |
| 5 | `python pilot02/export_share.py --work W` then `python pilot02/make_share_page.py --work W` | `share_page/`: self-contained page that can be hosted |

Optional steps:

- `align_d405.py` fits a pose correction for D405 `...754` against `...845` (`d405_754_correction.json`).
  The result is not used: only `...845` provides the deformation ground truth in this dataset.
- `eval_rgb.py` and `register_rgb.py` compare a DA3 reconstruction from the four RGB cameras with the
  D405. They need the output of `scripts/run_test_session.py` in the working folder
  (`seconds_*_da3/depths_da3_m.npz`) and a `session/calibration.json` copied from
  `share/calibration/blackfly_calibration.json`. If `rgb_compare.json` is missing, the pages are built
  without the RGB series.

Note on this dataset: the depth intrinsics stored in `calibration/d405_world_*.json` are for
1280x720 but the recording is 848x480, so `d405_lib.py` takes the intrinsics from
`d405_<serial>/d455.json`.

## Viewing a page

`page/` and `share_page/` load their data with `fetch`, so open them through a local web server, not by
double-click (the pilot02 `viewer/` page also opens by double-click):

```
cd <work>/page          # or <work>/share_page
python -m http.server 8000
```

Then open `http://localhost:8000/`. `page_template.html` and `viewer_template.html` in this folder are
the page sources; the export scripts copy them next to the data they generate.

## Limits of the current results

- One sponge and one indenter in both datasets; in `pilot02` also one position and one day.
- Forces were stepped in increasing order in both datasets, so the tests interpolate.
- The surface under the indenter is hidden from the cameras. Depth under the indenter comes from the
  crosshead travel; the deformation maps cover the surface around it.
- The deformation-map prediction has only been tested within one session, not at an unseen position.
