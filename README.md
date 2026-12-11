# CutSealant inspection

Python application for inspecting sealant on cases carried on a carrier. It reads a camera or video, locates the carrier and cases with YOLO, evaluates the detected case crops with OpenCV, and sends commands to a PATLITE USB signal tower. The retrained model's classes are `case` (0), `cover` (1), `base` (2), and `carrier` (3). Each `case` supplies the crop for sealant inspection. `base` represents the empty station: observing **base -> carrier** starts a new cycle. Neither `cover` nor `base` contributes inspection results or position counts. Configure IDs in `[CLASSES]`; older configurations using `sealant` instead of `case` remain supported. Models without a configured `base` class retain the legacy carrier stability/absence workflow.

## YOLO inference area

YOLO receives only the crop configured in [`config/inference_roi.json`](config/inference_roi.json):

```json
{
  "version": 1,
  "reference_size": [1344, 756],
  "roi_xyxy": [454, 312, 850, 670]
}
```

`reference_size` is `[width, height]`; `roi_xyxy` is `[left, top, right, bottom]` with exclusive right/bottom bounds. At the reference resolution this is a **396 × 358** crop. Coordinates scale independently with the actual frame width and height: left/top round down, right/bottom round up. The model's normal internal resizing still applies to this crop; the whole frame is never passed to YOLO.

A thick yellow rectangle shows this same area on the full-frame display and annotated recordings. It guides carrier placement. Crop-relative detections are clipped to the crop and translated back to full-frame coordinates before case assignment, sealant judgment, review and drawing. Detected bases have a cyan box labeled **Base**, including when no carrier is present. Sealant quality still uses original-resolution pixels; raw recording remains unannotated. The camera-alignment ROI remains a separate check in full-frame coordinates.

The JSON is loaded beside the active INI at startup; restart after editing it. Missing or invalid crop configuration stops initialization instead of falling back to whole-frame inference. Creating a new default INI also creates the default ROI JSON if it is absent; it never overwrites an existing ROI file.

## How detection works

Each carrier cycle remembers up to four case positions relative to the selected carrier bounding box:

```text
01 top-left      02 top-right
03 bottom-left   04 bottom-right
```

1. Start in yellow Standby and show **Waiting for base in ROI**. Seeing a base without a carrier arms the next arrival; the panel shows **Base ready - waiting for carrier**. Unknown/blocked frames preserve this observation. A carrier seen at startup without a preceding base does not start a cycle.
2. On **base -> carrier**, start a new cycle immediately and inspect visible cases after checking the carrier center against the camera-alignment ROI. The base does not need to remain visible. The panel marks **Base detected in ROI** and **Base -> Carrier: new cycle** done.
3. Discover occupied quadrants throughout the cycle. Retain the initial carrier outline at the fixed station, so hands or heads hiding or shrinking carrier detections do not change position assignments. A detected case center assigns its position; detections outside the remembered carrier are ignored. If several detections occupy the same quadrant, use the highest confidence, then the smaller area.
4. For each unfinished automatic case, require 10 consecutive passing observations. Five consecutive NG observations mark the case as requiring manual check; press **M** to open review. Both thresholds are configurable in `[DETECTION_SETTINGS]`:

   ```ini
   case_pass_consecutive_frames = 10
   case_fail_consecutive_frames = 5
   ```

5. Missing case detections or unusable crops reset that unfinished case's streaks. They do not create a new NG decision. Case-only detections can continue inspection against the remembered carrier outline. Missing carrier/base detections never end the cycle or start another one. Passed cases remain passed when covered by hands or metal, and are no longer judged.
6. Failed positions keep receiving K-means analysis whenever the case is detected, including while review is open and after a confirmed manual NG. Ten consecutive OK observations change that position to Automatic Pass; the panel shows its recovery count. **M** remains available for manual review using the saved failure image: agreeing confirms NG, while disagreeing and confirming immediately produces Manual Pass. Cancel, Escape, or closing review leaves live analysis running. Automatic and manual Pass both lock the position for the rest of the cycle and skip all further K-means analysis. A review window opened before automatic recovery cannot overwrite the recovered Pass. Review never opens automatically. The floating **[M] Manual Review** hint sits below the workflow panel after display resizing; very short displays retain M in the bottom shortcut bar.
7. When at least one case has been discovered and every discovered case passes, request green and show **All cases passed - waiting for base**. Discovery continues: a newly revealed case withdraws readiness until it passes.
8. A returning base without a carrier confirms the empty station after `absent_tolerance_frames` consecutive processed results (default 5). Close a ready cycle as Completed and mark **Carrier -> Base: cycle ended** done. Clear case memory and arm the next **base -> carrier** transition. If both base and carrier are detected, carrier takes precedence; this cannot rearm or finish a cycle. Base-return confirmation is independent of `result_hold_min_seconds`.
9. If the base returns before every case passes, record the old cycle as Incomplete and prepare for the next carrier without counting it as completed production. Unknown/blocked frames keep the current cycle. Press **X** to terminate without confirmation, save partial results, clear review and case memory, and wait for another **base -> carrier** transition. Quit/shutdown records an active cycle as Interrupted.

The 10/5 streaks count distinct processed inference results, not display refreshes or a fixed duration. Each case has its own counter; passing cases at different times is allowed, and the carrier passes once every discovered case passes. The four-step panel shows base, new carrier, inspection, and base return, plus each case's progress. Review and application controls share one keyboard handler, including when inference is idle. Legacy models without `base` retain the lower-half stop/stability check, movement resets, absence tolerance, and minimum result-hold time.

YOLO supplies carrier and sealant locations; it does not classify sealant quality. Each original-resolution crop is converted to HLS and its lightness values are grouped into three clusters. Optional screw removal excludes small bright corner disks. The largest sealant contour must enclose a substantial case interior. Its inner boundary supplies the shape check, avoiding false failures from external screw branches. The polygon uses the existing 2% perimeter simplification; a convex polygon passes, and shallow concavity is tolerated when its area is at least 98% of its convex hull. A separate thickness check measures the original mask along the inner edge and rejects sustained local thinning, including a one-pixel bridge across a visible break. The effective width threshold adapts to the median width of this same loop. Pass requires both checks. A usable crop without a contour is NG; invalid crops and calculation errors are Unavailable and reset the streak. Width is measured in image pixels, without physical camera calibration. YOLO inference sizing is unchanged.

Before inspection starts, the carrier center must be inside the `[CAMERA_HEALTH]` ROI. By default this is the central 50% of the frame (`x=0.25`, `y=0.25`, `width=0.50`, `height=0.50`). An outside center latches `CAMERA_ERROR`, requests steady yellow, and shows a blinking red warning. Correct alignment and press **C**; another base -> carrier transition and ROI check are required (legacy models require fresh stability). **X does not clear this error.** This check infers possible misalignment; it does not measure camera angle.

### Loading assumptions and limits

There is one case per quadrant, the carrier orientation stays consistent, and cases are not replaced during a cycle. Position IDs are quadrant IDs, so a carrier with cases only at 02 and 04 keeps those numbers. Centers exactly on a dividing line belong to the right/bottom quadrant. `expected_case_count` and the older `expected_module_count` are accepted for the legacy aggregate inspection API; active cycles discover occupied positions and do not require four cases.

A case hidden for the entire cycle cannot be known to the system. `base` must represent the empty station and be detected before a new carrier; it is expected to disappear under the carrier. The carrier stays in the same position, orientation and scale during a cycle. A false base-only detection sustained for the return threshold can end a cycle. Independent physical departure verification is outside this implementation. One oversized detection still analyzes only its largest contour and represents only its center's quadrant.

## Install and run

Python **3.12** is the development/test baseline. The active configuration is [`config/config.ini`](config/config.ini), with the inference crop in [`config/inference_roi.json`](config/inference_roi.json). Run commands from the repository root: configuration and relative paths are resolved against the current working directory. Paths inside the INI remain relative to the repository root, not the `config/` folder. If the configuration is missing, the application creates the folder and a default INI file.

### Windows PowerShell

```powershell
git clone https://github.com/dreyhsu/NK_PM_CutSealant.git
cd NK_PM_CutSealant
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Edit config/config.ini and supply the model/video or camera before starting.
.\.venv\Scripts\python.exe main.py
```

### macOS / Linux (video mode)

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Edit config/config.ini and supply the model/video before starting.
.venv/bin/python main.py
```

With the intended Python environment activated, the common launch command is:

```bash
python main.py
```

The existing launcher remains supported:

```bash
python yoloVideoMain_V6.0.7.py
```

### Required local setup

1. Obtain the trained `.pt` model from the original developer. This repository does not include it. Set `[PATHS] model_path` to that file.
2. Choose `[VIDEO_SOURCE] mode`: `video`, `camera`, or `dfk_camera`. Supply `video_path` for video mode or the correct camera settings for a live source. Video files play at their recorded FPS automatically, independent of how quickly inspection runs. If FPS metadata is missing or invalid, playback uses `[DETECTION_SETTINGS] fps` (30 FPS if that is invalid too). Processing that cannot keep up slows playback while retaining frames; it does not skip ahead or race to catch up.
3. Replace the original developer's absolute model/video paths. For example, use `./models/yolo11s_20251223.pt` and your own video path.
4. Select `[DEVICE_SETTINGS] device` for the host. The checked-in configuration uses `cuda:0`; use `mps` on a supported Mac. For a CPU configuration, use `cpu` and set `[YOLO_SETTINGS] use_half_precision = false`. CUDA requires an appropriate local PyTorch/CUDA installation.
5. TIS industrial-camera mode requires the matching vendor camera software and x64 DLLs, including the configured `tisgrabber_x64.dll`, installed locally. These binaries are excluded from Git. General camera mode currently uses OpenCV DirectShow, so its existing implementation targets Windows.
6. Set `[LIGHT_TOWER] mode = mock` to simulate tower transport without accessing USB. Set `mode = usb` to control the physical PATLITE; this requires PyUSB and the appropriate working USB backend/driver setup for the Windows installation. Preserve a known-working driver setup; installing Python packages alone does not establish it. USB commands run in serialized background child processes using the application's Python interpreter. Activate the environment when using the physical tower:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

Tkinter is used for screen sizing. Use a Python installation with Tk support; on Linux it may require the OS package for Tk. Optional memory metrics can be enabled with `python -m pip install psutil`.

The only `.exe` in the original delivery is a camera installer; it is not a compiled inspection application containing the model. No EXE, DLL, model weights, input videos or runtime output are committed. Existing small requirement PDFs and the UI mockup are retained.

## What each script does

| Script / module | Responsibility |
| --- | --- |
| `main.py` | Recommended application launcher. |
| `yoloVideoMain_V6.0.7.py` | Compatibility launcher; re-exports the original public classes. |
| `cutsealant/app.py` | Creates the components, owns bounded queues, runs the main/UI loop and performs shutdown. |
| `cutsealant/config.py` | Reads the existing INI file and default values. |
| `cutsealant/camera.py` | Opens the source, captures frames and attempts camera reconnection. |
| `cutsealant/detector.py` | Lazily loads YOLO, predicts object boxes/classes/confidence and runs the inference worker. |
| `cutsealant/inspection.py` | Evaluates crops using lightness clustering, inner-boundary shape and local thickness. |
| `inspect_case_images.py` | Rejudges saved case images without YOLO or hardware; saves contour overlays and JSON beside the originals. |
| `cutsealant/workflow.py` | Owns carrier state and controls inspection triggers and result hold. |
| `cutsealant/tower.py` | Schedules serialized PATLITE processes, timeouts, LED recovery and independent buzzer outcomes. |
| `cutsealant/display.py` | Draws overlays, matches boxes, displays frames and handles screenshots/window sizing. |
| `cutsealant/review.py` | Displays sealant crops, handles agreement choices and writes pending review records. |
| `cutsealant/recording.py` | Records raw or annotated frames. |
| `cutsealant/logs.py` | Writes system JSON, error text, inspection statistics and review CSV. |
| `cutsealant/monitoring.py` | Reports heartbeat/statistics and saves validation images. |
| `LR6main.py` | Existing low-level PATLITE USB command-line controller. |
| `tis_camera_wrapper.py` | Adapts a TIS camera to an OpenCV-style interface. |
| `TIS_API.py`, `tisgrabber.py` | Existing vendor camera SDK bindings. |

There is one application, not one process per module. Background capture and inference communicate through queues of capacity two. Video mode paces capture with a monotonic clock at the file's FPS and retries full queues to preserve every frame/result. Live camera modes drop new items after the existing write timeout to keep latency bounded. Video timing and queue waits respond to shutdown. All GUI and carrier-state decisions stay on the main thread.

`SafeVideoProcessor` retains its compatibility methods. It composes services rather than inheriting mixins. Carrier fields delegate to `workflow.state`; capture/model handles belong to the camera/detector services. Services receive an explicit application context. The constructor accepts `model_factory`, `capture_factory`, `command_runner`, and `clock` for isolated tests; importing modules does not open devices or load a model.

## Controls and outputs

| Key | Action |
| --- | --- |
| `Q` / `q` | Quit; record an active cycle as Interrupted. |
| Close main window | Quit and stop tower retries. |
| `T` / `t` | Retry the latest desired tower state after recovery exhaustion. |
| `S` / `s` | Save screenshot. |
| `F` / `f` | Toggle fit-to-screen. |
| `G` / `g` | Toggle fullscreen. |
| `P` / `p` | Print and log statistics. |
| `r` | Reset processing counters. |
| `V` / `v` | Toggle video recording. |
| `M` / `m` | Reopen manual check for unresolved failed positions. |
| `X` / `x` | Terminate the cycle; wait for another base -> carrier transition (legacy models use a fresh stability period). |
| `C` / `c` | Reset a latched camera alignment error after correcting alignment. |
| Enter / ESC | Confirm / cancel in the review window. |

Review borders: green = agree with Pass, red = agree with NG, yellow = disagree. Confirmation stores choices for the rejudge CSV. Cancellation restores agreement with the original result. Confirmed manual Pass changes the case result and can make the carrier ready. Confirmed NG continues automatic checking and can recover after ten consecutive OK observations or a manual Pass. Pending edits cannot overwrite a position that has already passed.

With the supplied paths, outputs are:

| Location | Contents |
| --- | --- |
| `logs/detection.log` | JSON lines: configuration, state changes, inspection results, health and review events. |
| `logs/detection_errors.log` | Errors explicitly reported by the application logger. |
| `logs/statistics_<session>.csv` | Completed cycles only: final case counts, cycle time and closing summary. |
| `logs/cycles_<session>.jsonl` | One terminal Completed, Incomplete, Terminated or Interrupted record per cycle, with per-position state and decision source. |
| `logs/rejudge/rejudge_YYYYMMDD.csv` | Per-sealant AI result, agreement, confidence and final `Pass`, `NG`, `REPASS` or `REFAIL`. |
| `validation/` | Legacy validation-image helper output; active cycles keep evidence crops in memory for review. |
| `screenshots/`, `recordings/` | User screenshots and optional recordings. |
| `case_crops/ok/`, `case_crops/ng/` | Optional original-resolution case PNGs at automatic Pass / manual-check threshold. |

Setting `save_detection_log = false` also disables creation of statistics and rejudge writers. Cycle audit records remain enabled in the configured log directory. Review CSV `sealant_index` is the zero-based quadrant index (0–3); display labels are 01–04. Partial cases are recorded as Pending or Manual check required, never as Pass based on a short streak. Heartbeats are emitted every 60 seconds. Missing frames produce warnings; video end does not automatically exit the main loop in the current monitoring implementation.

## Saving and rejudging case images

The supplied `config/config.ini` enables case crop saving. Turn it on or off here,
then restart `main.py`:

```ini
[CASE_CROP_SAVING]
enabled = true
output_path = ./case_crops/
```

Saving is independent of detection logging and video recording. Older INIs without
this section and newly generated default INIs leave it disabled. `output_path`
is relative to the working directory, like other INI paths.

Each case saves **one unannotated, original-resolution PNG per automatic decision**:
the first Manual check required threshold goes to `ng/` (default 5 NG observations),
and Automatic Pass goes to `ok/` (default 10 passing observations). A failed case
that later recovers automatically saves both its original NG example and its
recovery Pass example, once each. The saved image is the exact threshold crop;
failure evidence remains available for review until recovery. Short streaks and
Unavailable observations produce no saved crops. Names contain the session,
carrier number, position 01–04 and frame number. Saving errors are reported
without stopping inspection.

The folders describe the automatic decision. A later manual Pass keeps its
original evidence in `ng/`; it does not create an `ok/` example. Continued frames,
reopening review and manual confirmation do not save duplicate crops.

### Excluding corner screw circles

The supplied and newly generated INIs disable screw removal. Some labeled OK
images lose part of the sealant loop when a fitted screw disk overlaps it. The
inner-boundary shape check already ignores external screw branches. Enable this
optional step only after validating its masks on the deployed case layout:

```ini
[DETECTION_SETTINGS]
screw_removal_enabled = true
screw_min_radius_ratio = 0.025
screw_max_radius_ratio = 0.10
screw_corner_width_ratio = 0.23
screw_corner_height_ratio = 0.17
```

Set `screw_removal_enabled = false` to retain corner disks in the mask.
Older INIs without this key also leave removal disabled. Restart `main.py` after
editing settings; the offline script reads them on each run.

This detector assumes four mounting screws near the crop corners. It looks for
compact, thick bright regions inside the corner windows and fits at most one
circle per corner, preferring the largest candidate. Radius limits scale with the
crop's shorter side; corner window sizes scale with its width and height.
Morphological opening is used only to locate screw heads. The fitted disks are
then excluded from the original segmentation mask, without enlarging them with
extra padding or filling gaps in the case edge. Interior bright circles remain.
Crops smaller than 24 pixels on their shorter side skip this step.

Saved original crops are preserved. This removes a source of contour distortion;
the final judgment uses inner-boundary shape and thickness. Cases with a different screw layout or
screws overlapping the sealant edge need separate validation, including real
defective samples.

### Sealant thickness

Thickness checking is enabled by default, including for older INIs without these
options. The supplied configurations make the defaults explicit:

```ini
[DETECTION_SETTINGS]
sealant_thickness_enabled = true
sealant_min_width_ratio = 0.015
sealant_relative_width_ratio = 0.5
sealant_thin_run_ratio = 0.05
sealant_min_polygon_solidity = 0.98
```

`sealant_min_width_ratio` and `sealant_thin_run_ratio` use the crop's shorter
side. The effective minimum width is:

```text
max(1 pixel, min(short_side * sealant_min_width_ratio,
                 median_measured_width * sealant_relative_width_ratio))
```

The median measures the majority of this same sealant loop. This cap lets
uniformly narrow healthy sealant pass at small resolutions; it still rejects a
local break in a normally thicker loop. A segment is NG when it remains below
the effective width for at least `max(1, short_side * sealant_thin_run_ratio)`
pixels along the edge. Short isolated thin spots are tolerated. For the
113 x 188 NG sample, the effective width is 1.5 pixels and the run threshold is
5.65 pixels. Its lower-left edge has a one-pixel connection over about nine
pixels, so it remains NG. The 16 supplied OK samples all pass.

Higher `sealant_min_width_ratio` or `sealant_relative_width_ratio` makes local
thickness checking stricter; a lower `sealant_thin_run_ratio` catches shorter
defects. Set `sealant_relative_width_ratio = 0` to disable adaptation and enforce
the configured absolute width instead. Adaptive mode detects local thinning;
it does not reject a uniformly narrow loop solely for being uniformly narrow.

`sealant_min_polygon_solidity` is polygon area divided by convex hull area.
The default 0.98 tolerates up to 2% shallow missing area, preventing rasterization
from making an intact edge fail because of a single concave vertex. Raise it
toward 1 for stricter shape checking. Deep notches and open loops still fail.

The algorithm measures Euclidean distance from the sealant's inner-boundary
pixels to the exterior of its unsimplified outer contour. It requires an
enclosed interior of at least 25% of the selected contour area, preventing tiny
screw holes from standing in for the case interior. An open loop or missing
interior is NG. Measurement uses a separate filled reference contour; the
segmentation mask is never closed, filled or smoothed to repair defects.

The offline JSON records configured/effective thresholds, median reference
width, minimum observed width and failing segment coordinates under
`thickness_check`; overlays mark those segments in red. `shape_source`,
`polygon_solidity` and `shape_passed` describe the shape check. A green polygon
indicates an acceptable shape and can accompany an overall NG thickness result. Set
`sealant_thickness_enabled = false` only to compare with the previous convexity
judgment of the outer contour. Restart `main.py` after changing settings. These
settings match the supplied 16 OK and one NG crops across eight random seeds,
and four exposure/resize variants at seed 42. These are calibration checks on
four OK carrier captures and one defect, not independent production accuracy.
Further representative OK/NG validation is required; these ratios do not
specify a physical sealant thickness in millimeters.

### Rejudging saved crops

Run the standalone script from the repository root with the Python environment
activated:

```bash
# Process all images under the configured output_path, including ok/ and ng/.
python inspect_case_images.py

# Or process a folder or individual case crops.
python inspect_case_images.py case_crops/ng
python inspect_case_images.py case_crops/ok/example.png --config config/config.ini
```

This needs only NumPy and OpenCV; no model, camera, tower or display is opened.
It uses the active INI's `kmeans_clusters` and `kmeans_rounds` and the same crop
analysis as live inspection. For each `example.png`, it prints the before/after
judgments (Pass, NG or Unavailable) and writes two images beside the original:

- `example.png.before_screw_removal.inspection.png`: **before** removal, with the
  original brightest-cluster mask and its contour/judgment.
- `example.png.inspection.png`: **after** removal, with the cleaned mask and its
  contour/judgment; this keeps the existing final-output filename.
- `example.png.inspection.json`: result, error if any, cluster centers, contour
  area, crop-local polygon coordinates, screw exclusion circles `[x, y, radius]`,
  algorithm settings and overlay paths. `before_screw_removal` contains the
  baseline result, polygon, area and image path; top-level fields describe after.

Both images show the original crop with contour overlays on the left and the
actual segmentation mask on the right, labeled Before or After in the footer.
Cyan is the largest external contour, green/red is the judged polygon, and yellow
marks excluded screw disks. The two judgments use the **same K-means segmentation**,
so the comparison isolates the screw removal step. When removal is disabled in
the INI, both masks/judgments match and the after image is labeled disabled.

The originals are preserved. Rerunning replaces the corresponding reports and
overlays, and skips generated overlay images. Unreadable images get an Unavailable
JSON report without an overlay; processing continues with other inputs. Exit code
0 means processing succeeded, including evaluated NG images; 1 means an input
could not be analyzed or written; 2 indicates invalid arguments/configuration.

Offline runs reset OpenCV's random seed to 42 for each image for repeatable
comparisons (`--seed` changes it). Live K-means uses random initial centers without
this reset, so ambiguous images can differ from their original automatic result.
Shape and local thickness checks depend on the brightest-cluster mask;
reflections, blur and segmentation errors can still obscure real defects.

## Tests

Full development environment:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest test/ -q
```

For model-free tests without installing Ultralytics/PyTorch:

```bash
python -m pip install -r requirements-test.txt
python -m pytest test/ -q
```

The suite uses real OpenCV calculations with simulated camera, YOLO, GUI and USB interfaces. It does not download a model or operate devices. See [ranked test conditions and manual acceptance procedures](doc/testing.md). Tests marked `known_issue` deliberately characterize existing limitations; they are not production acceptance criteria.

The original extraction was checked against 38 historical characterization cases. The active workflow now intentionally differs from that baseline; the current suite covers position memory, streaks, manual decisions, lifecycle records, module boundaries and simulated integration flows. Real-model accuracy and Windows hardware stability require the manual procedures.

## Tower recovery and remaining hardware checks

Tower commands run outside the UI thread, with a 3-second command timeout and
5 total attempts per recovery batch by default. A newer requested color replaces
queued work. Successful LED states refresh every 30 seconds, including during
result hold; recovery never triggers another inspection/statistics row. After
recovery exhaustion, `USB: UNAVAILABLE` remains visible. Press **T** or request
a different state to begin another batch.

The overlay distinguishes `REQUEST` from USB transport health. Successful writes
do not physically confirm the lamp. Buzzer delivery is tracked separately and
attempted at most once per carrier; ambiguous/failed delivery shows `BUZZER: ERROR`
without automatically sounding it again. Tower events always append to
`./logs/tower.jsonl` (configurable), even with detection logging disabled.

Stage 1 keeps the official per-command `set_configuration()` and USB reset.
Resources are explicitly released on completion/failure. `reset_after_command = false`
enables controlled no-reset hardware testing; a persistent USB session remains
future work. Closing OpenCV or pressing Q cancels recovery and releases the
controller. Shutdown preserves the existing policy of sending no all-off command.

Windows driver/hardware recovery and 24-hour stability require real-device
validation. See [implementation status and remaining tower work](doc/light_tower_pending_changes.md).
