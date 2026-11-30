# Current CutSealant workflow

The historical filename is retained for existing links. `main.py` and the compatibility launcher now use the position-based services in `cutsealant/`; this document describes the active implementation.

## Carrier cycle

```mermaid
flowchart TD
    A[WAITING: yellow standby, waiting for base] --> B[Base detected in ROI: next arrival armed]
    B -- Unknown or blocked --> B
    B -- Carrier appears --> C{Carrier center inside alignment ROI?}
    C -- No --> E[CAMERA_ERROR: correct alignment and press C]
    E --> A
    C -- Yes --> F[New cycle: inspect discovered case positions immediately]
    F -- Case reaches its own 10 Pass frames --> G{Every discovered case passed?}
    G -- No --> F
    G -- Yes --> H[Green: all cases passed, waiting for base]
    H -- New position discovered --> F
    F -- Carrier blocked, no base --> F
    H -- Carrier blocked, no base --> H
    H -- Base-only return confirmed --> I[Completed: save records and clear case memory]
    F -- Base-only return confirmed --> J[Incomplete: save partial records and clear case memory]
    I --> B
    J --> B
    F -- X --> K[Terminated: clear cycle, wait for another base]
    H -- X --> K
    K --> A
```

`base` is the empty station. The base does not need to remain visible once a carrier covers it. An observed base followed by a carrier starts inspection immediately, subject to the camera-alignment ROI check. The four panel steps are **Base detected in ROI**, **Base -> Carrier: new cycle**, **Inspecting cases**, and **Carrier -> Base: cycle ended**. Initial carrier-only detections cannot create a cycle before a base has been observed.

A returning base without a carrier must persist for `absent_tolerance_frames` consecutive distinct results (default 5) to confirm departure. A carrier detection wins when both classes appear, preventing a visible base edge from ending/rearming a loaded cycle. Unknown frames interrupt base-return confirmation but do not end a cycle. Once the base return is confirmed, close a ready cycle as Completed or an unfinished one as Incomplete, then arm the next carrier. This physical image-state transition does not wait for `result_hold_min_seconds`.

Models without a configured `base` retain the legacy carrier workflow: lower-half stability, motion/loss streak resets, absence tolerance and minimum result hold. X and C require a fresh stability period for legacy models; base-aware models require another base -> carrier transition. X never clears a camera-alignment error.

## Position assignment and observations

YOLO runs only on the scaled crop in `config/inference_roi.json`. The version-1 JSON stores `[width, height]` reference dimensions and `[left, top, right, bottom]` crop bounds. A thick yellow outline uses the same scaled bounds for carrier placement. Crop-local output boxes are clipped and offset back into original-frame coordinates; workflow alignment checks and original-resolution sealant crops continue in that coordinate system. The original frame stays in the worker result queue. Missing/invalid ROI configuration blocks startup, with no whole-frame fallback.

Use case center coordinates normalized against the selected (largest detected) carrier bounding box. A carrier outline must be seen at least once for an arrival. During a base-aware cycle, retain that outline at the fixed station instead of replacing it with partial or missing carrier detections. Clear it on cycle closure or termination. Positions are 01 top-left, 02 top-right, 03 bottom-left and 04 bottom-right. Centers on the dividing lines belong to right/bottom; centers outside the carrier are ignored. Duplicate candidates within one quadrant are ranked by descending confidence, then ascending area. Only one observation per position per processed result is allowed.

Each position remembers its relative/absolute box, counters, decision source, latest usable crop, confidence and evidence frame. The inspector receives the original frame and returns an independent Pass, NG or Unavailable observation for one crop. The existing HLS/K-means/convexity heuristic and YOLO sizing are unchanged. No contour in a usable crop is NG; unusable crops and calculation errors are Unavailable.

| Position state | Observation/action | Result |
| --- | --- | --- |
| Checking | Pass | Increment Pass streak; clear NG streak; at configured threshold latch Automatic Pass. |
| Checking | NG | Increment NG streak; clear Pass streak; at threshold latch Manual check required and save failure evidence; press M to review. |
| Checking | Missing/Unavailable case | Reset that case's streaks; retain position membership. |
| Checking | Carrier/base hidden, case visible | Continue the case's own streak using the remembered carrier outline. |
| Manual check required / Confirmed NG | Detected case | Continue analysis; ten consecutive Pass observations recover to Automatic Pass; keep the failure image until recovery. |
| Failed position in review | Agree with NG, then Confirm | Confirmed NG; automatic analysis continues and M remains available. |
| Failed position in review | Disagree with NG, then Confirm | Latch Manual Pass immediately. |
| Failed position in review | Cancel / Escape / close window | Remain unresolved; M reopens review. |
| Automatic Pass / Manual Pass | Any later covering or observation | Preserve Pass and skip further quality judgment. |

Defaults in `[DETECTION_SETTINGS]`: `case_pass_consecutive_frames=10`, `case_fail_consecutive_frames=5`. Each case counts independently and retains Pass once reached; the carrier passes when every discovered case passes. Both thresholds must be positive integers. Missing keys in older INI files receive these defaults. The active cycle ignores the legacy `expected_case_count` requirement and discovers positions until departure; it never treats zero positions as ready.

Missing/Unavailable observations reset recovery streaks on failed positions too. A failed case retains its original NG threshold image during repeated analysis; automatic recovery replaces the in-memory evidence with the passing threshold crop and optionally saves one OK image. Passed positions never run K-means again during that cycle.

## Review and controls

Only one review window is open at a time. It displays immutable crops from each position's failure frame, even if those failures occurred on different frames. Every detected position that has not passed keeps checking, including positions shown in review. If a position recovers automatically while its old review window is open, confirming that old review cannot change its Pass. Review opens only when the operator presses M, showing unresolved failed positions in ascending position order. New failures retain their own evidence for the next M request. Confirming, cancelling or closing review never opens another popup automatically. Review labels use stable Position 01–04 IDs. The floating M hint is placed below the workflow card using its displayed size; on short displays M remains in the bottom shortcut bar.

A single `cv2.waitKey()` call in the main loop supplies all keyboard events. Review receives Enter/Escape events from that handler; X and Q take priority over unconfirmed edits. The handler also runs when no inference result arrives. Termination closes review, clears queued actions and buffered results, resets arrival state, and requests steady yellow. M reopens unresolved failed positions; C resets alignment errors; Q exits. Existing screenshot, recording, display and tower-retry controls remain supported.

## Records and limits

At closure, write one cycle audit to `logs/cycles_<session>.jsonl` with Completed, Incomplete, Terminated or Interrupted outcome, duration, source, discovered position states, streaks, observations and automatic/manual decision sources. Incomplete departure, termination and shutdown preserve partial outcomes but do not count as completed production inspections. Logging errors are reported without preventing operator termination.

Existing rejudge CSV columns are retained: `sealant_index` is the zero-based quadrant index. Automatic Pass is Pass; manual override of NG is REPASS; confirmed NG is NG; unfinished checks remain Pending or Manual check required. Records retain confirmed decisions when a window closes. Statistics are written only at successful carrier departure, using final discovered-case counts. Optional detection/statistics/rejudge logging follows `save_detection_log`; cycle audit remains enabled.

There must be at most one physical case per quadrant, consistent carrier orientation and scale, and no case replacement within a cycle. A case never detected cannot be counted. The base represents the empty station and must be seen before the carrier. Carrier position, orientation and scale stay fixed during a cycle. Sustained false base-only detections can resemble an empty station. A presence sensor is not part of this change. The convexity heuristic and real hardware/model accuracy still require production validation. See [testing and acceptance](testing.md).
