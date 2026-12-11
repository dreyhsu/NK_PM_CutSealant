# Tests and production acceptance

Run the active suite from the repository root:

```bash
python -m pip install -r requirements-test.txt
python -m pytest test/ -q
```

Tests use real NumPy/OpenCV image calculations with simulated model, capture, USB and GUI interfaces. Fixtures reject unmocked device access and subprocess calls and isolate generated files in temporary directories. No trained model or hardware is required.

## Position-cycle acceptance

| Behavior | Automated coverage |
| --- | --- |
| Crop-only model input at reference/scaled resolutions; original-coordinate box restoration/clipping; unchanged raw frame; thick yellow ROI overlay; invalid/missing ROI prevents inference | `test_inference_roi.py`, `test_camera_detector.py` |
| Video timing follows source FPS (including fractional rates and the initialization frame); missing FPS falls back to configuration; busy queues retain frames/results; lag does not trigger catch-up; waits stop cleanly; live cameras retain frame dropping | `test_camera_detector.py` |
| One to four remembered quadrants; arbitrary discovery order, relative motion/jitter, center boundaries, confidence/area duplicate ranking, outside boxes | `test_workflow.py` |
| Nine Pass observations remain pending; tenth passes; missing/Unavailable/NG/movement reset streaks; five NG observations request review; custom thresholds | `test_workflow.py`, `test_logs_config.py` |
| Passed cases survive covering and skip further judgment; new positions withdraw readiness; zero cases cannot pass | `test_workflow.py` |
| Base -> carrier starts immediately without a simultaneous base; base-only return confirms departure; unknown frames and partial carrier boxes retain the cycle; cases count independently | `test_workflow.py`, `test_application.py` |
| Manual Pass changes readiness; REVIEW/confirmed NG continue analysis and recover after ten OK frames; recovery streaks reset on interruptions; old manual review cannot overwrite recovery; X wins over unconfirmed edits | `test_workflow.py`, `test_review_display_recording.py` |
| Passed positions skip real K-means calls; NG crop stays immutable while checking; recovery saves one OK crop; M hint stays below the card with display resizing | `test_workflow.py`, `test_case_images.py`, `test_workflow_panel.py` |
| One keyboard pump handles both windows and inference-idle periods; X discards queued results; camera reset still requires fresh stability | `test_application.py`, `test_camera_health.py` |
| Confirmed base return records Completed/Incomplete and rearms; transient base and simultaneous base/carrier do not split cycles; legacy absence/hold behavior remains; shutdown is Interrupted | `test_workflow.py` |
| Exactly one terminal audit and review write; production statistics only for completed cycles; logging errors do not block termination | `test_workflow.py`, `test_application.py`, `test_logs_config.py` |
| Base bbox drawn in the ROI without a carrier; four-step panel tracks base, new carrier, case progress and base return; original-resolution observations and Unavailable crops | `test_inference_roi.py`, `test_workflow_panel.py`, `test_inspection.py` |
| Sealant width and sustained thin-run thresholds across scales; short thin spots tolerated; open loops rejected; lower-left transfer defect NG with screw removal on/off and multiple K-means seeds; repairing that segment restores Pass; matching live/aggregate/offline results and red diagnostic segment | `test_sealant_thickness.py` |

Other modules retain coverage for camera setup/reconnection, injected model loading, YOLO prediction arguments and worker failures, recording/screenshots, resource cleanup, heartbeat logging, tower recovery, bounded USB shutdown, and low-level PATLITE protocol handling. Tests of the legacy aggregate inspection API retain its old count requirement; that API is not the active position-cycle decision path.

The original extraction was checked against 38 historical characterization cases. Those historical results do not establish equivalence with the new workflow. Current assertions intentionally reflect position memory and manual decisions rather than immediate carrier-wide Pass/NG.

## Manual acceptance with the production camera and model

1. Verify that the thick yellow outline matches the configured inference crop. Start with the empty station and confirm its cyan **Base** bbox and panel **Base ready - waiting for carrier** (1/4). Place a carrier so the base disappears and verify a new cycle immediately starts checking cases (2/4). Load carriers with one through four cases; verify IDs 01 top-left, 02 top-right, 03 bottom-left and 04 bottom-right, including only 02/04. Keep the carrier fixed during the cycle.
2. Observe each case's own progress to 10 passing processed results. Briefly block an unfinished case: its counter resets, while already passed cases remain passed. Let one case pass before another and verify the carrier waits for every discovered case. With a legacy model lacking base, separately verify motion resets and fresh stability.
3. Produce five consecutive evaluated failures. Verify the case is marked for manual check without opening a window and continues analysis whenever detected. Press M and verify the correct position and its original failure image. Confirm NG, correct the case, and verify nine OK frames remain unresolved, then the tenth becomes Automatic Pass. Interrupt recovery with NG, Unavailable and missing detections and verify the recovery count resets. Repeat with review still open and confirm its old NG cannot overwrite automatic Pass. Separately verify manual Pass, cancel/close, and no repeated automatic popup.
4. Fail another case while the first popup remains open. Confirm or cancel the first review and verify that no new popup opens. Press M again and verify it contains the later case's own evidence. Check keyboard and mouse confirmation and fullscreen restoration.
5. Cover passing cases with metal until none are detected. Cover the whole carrier and base with hands or head for longer than the old absence/hold thresholds. Verify the same cycle and green result remain. Hide only the carrier outline while cases are still checking and confirm visible cases continue their counters without changing quadrants. Reveal an additional case: readiness must be withdrawn until it passes. All cases passed should show 3/4 and **All cases passed - waiting for base**.
6. Remove a ready carrier to expose the empty base. Confirm the base-only return counter reaches 5, then one Completed audit/statistics row and a 4/4 panel. Put the next carrier on the base: verify a fresh ID, cleared case memory and immediate inspection with no base visible. Repeat before every case passes: verify Incomplete audit, no completed-production row, and the next carrier still starts fresh. A short base-only flicker or simultaneous base/carrier must not split the cycle. Starting the app with a carrier already present must wait for a base -> carrier transition.
7. Press X from the main window and from review, including with no new inference frames. Verify immediate Terminated outcome, cleared review/evidence, yellow standby, and waiting for another base -> carrier transition. X must not clear CAMERA_ERROR. After C, verify another base -> carrier transition and alignment check. Quit with an active cycle and verify one Interrupted audit.
8. Verify that popup text, position labels, recovery counters and keyboard hints are readable at the deployed screen scale. Confirm the floating M hint is below the workflow panel with fit mode enabled and disabled; short displays retain M in the bottom shortcut bar. Replay representative videos with real occlusion and retain cycle/review logs for threshold tuning.
9. With the actual PATLITE, verify yellow blink/steady, green, red and the once-per-carrier buzzer, USB disconnect/reconnect, retry, shutdown, and a 24-hour production-like stability run. Check physical lamp behavior independently of software transport success.
10. In video mode, compare a clip with a normal video player: playback should follow the clip's FPS even after cases pass and K-means work decreases. Check that the startup message reports its FPS. Under sustained processing overload, playback may slow while preserving frames. Confirm Q/window close stops playback promptly, including when queues are full. Camera modes must retain their existing capture behavior.

The model is external to this repository. Real detection accuracy, actual camera/GUI behavior and Windows USB reliability are not established by simulated tests. Cases hidden for an entire cycle cannot be discovered. Base must represent the empty station; a sustained false base-only detection can end a cycle. The carrier position, orientation and scale remain fixed during inspection. Sealant judgment combines polygon convexity with pixel thickness along an enclosed inner boundary. The initial thickness/run ratios need acceptance with representative production OK/NG crops; physical width is not calibrated, and segmentation can still confuse reflections with sealant.
