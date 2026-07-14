# WORKSPACE_REPORT: Executive Summary — LeRobot-forked UR5e Workspace

## The Core Problem Solved
Two distinct challenges: (1) recording clean, synchronized VLA training
data during live Pika teleoperation without the recording process
fighting the teleop process for control of the same UR5e, on Wayland
Linux where terminal-based input hooks (`pynput`) don't reliably work;
and (2) deploying the resulting SmolVLA policy back onto the physical arm
in closed-loop inference, safely, at a usable framerate.

## Architectural Decisions

### 1. Observer-Mode Recording — Read-Only by Design
The UR controller permits multiple RTDE **readers** but only one
**writer**. `run_record.py` connects with `observer_mode=True`
(`RTDEReceiveInterface` only), deliberately never opening an
`RTDEControlInterface`, so it can run concurrently with `pika_ws`'s
`vla_arm_complete.py` (which holds the sole write connection during
teleop) without conflict. An earlier, more complex design — a ZMQ/socket
bridge between the two processes — was considered but not needed once
this simpler constraint was understood.

### 2. Reactive Tkinter GUI, Not Global Keyboard Hooks
`run_record_gui.py` uses a locally-bound, event-driven Tkinter loop
instead of global keyboard hooks, specifically because hook-based input
(`pynput` and similar) is unreliable on Wayland. A custom
`_GUILogHandler` lets the backend's own `logging` output drive UI state
transitions, keeping the UI thread from ever blocking on `run_record()`'s
background work.

### 3. Correct Entry Point Matters — Three Ways In, One Is Safe
Three ways exist to start a recording session; only one is correct:
`run_record_gui.py`/`run_record.py` (observer-mode, correct),
`ur5e-record` (stock LeRobot CLI — opens a conflicting
`RTDEControlInterface`), and `ur5e_new.py` (early HDF5-only prototype,
format-incompatible). All three coexist in the same directory, which is
an easy trap for a future session — worth calling out explicitly rather
than relying on memory of which is which.

### 4. Dual-Mode Inference: Joint vs. Cartesian
`run_inference.py` supports both `moveJ`-based joint-space control (7D:
6 joints + gripper) and `speedL`-based Cartesian control (48D: full
sensor suite), because the action/observation space a policy expects
depends on how it was trained. The workspace's own dataset evolved from
an original 48D Cartesian format to the current 7D joint-space format
(confirmed via two commits on the training fork), and the inference
script's dual-mode design means it didn't need rewriting when that
change happened.

### 5. Video Encoder Swap — the Actual Fix for the Recording Delay
Per-episode "PROCESSING" delay was traced through several layers:
- SVT-AV1 encoding (preset 8) was the first-identified cost (~45–60s) —
  switching the framework default to H.264 (`crf=23`) cut this to ~6s
  with no effect on training (still `.mp4`, decoder-agnostic, policies
  only see decoded pixel tensors).
- Remaining ~40–45s traced to `compute_episode_stats()` reading ~100 PNG
  frames per camera for statistics even on short episodes, plus the
  image-writer's PNG queue draining synchronously.
- Final fix: parallelizing the image writer across 2–4 worker processes
  so PNG writes no longer block the main thread, bringing total wait time
  down to ~15–20s.

### 6. Framework Patches, Not Just Plugin Code
Four files inside `lerobot`'s own source tree were edited (camera fps
validation, robot factory registration, keyboard listener, video encoder
defaults), plus a targeted change to `compute_stats.py`'s sample count.
This workspace is a **fork**, not a clean-upstream-plus-plugin setup — a
fresh `pip install lerobot` would silently lose all of these fixes.

## Known Gaps / Future Work

1. **Camera paths not read from `cfg.yaml`** — hardcoded in Python
   instead; deprioritized since the same physical addresses are used
   every session.
2. **Real-Time Chunking (RTC) unsupported** — current `lerobot` version
   doesn't implement it; `rtc_config` is stripped from policy configs to
   avoid a crash on load. No chunk-boundary smoothing currently active.
   Flagged for a future `lerobot` version upgrade.
3. **Gripper threshold fix present but not independently validated on
   hardware** — `run_inference.py` overrides thresholds to match
   recording-time values and implements a debounce/hold veto against
   chunk-boundary gripper flip-flopping, addressing an earlier
   oscillating grasp/drop issue. Treat as unconfirmed until verified on
   a live run.
4. **Multiple duplicate/scratch files remain in the repo**
   (`v2_run_record_gui.py`, `v3_run_record_gui.py`, `ur5e_new.py`,
   `verify_passive_rtde.py`, `test_*.py`) — none required, safe to
   archive or delete to reduce confusion about which entry point is live.

## Summary of Work Completed

1. **Observer-mode recording architecture** — safe concurrent RTDE access
   alongside live Pika teleoperation, no socket bridge needed.
2. **Reactive recording GUI** — Wayland-safe, log-driven state machine,
   reset-freeze bug fixed (wrong event key + `xdotool` failure), binary
   gripper smoothing implemented.
3. **Universal dual-mode inference runtime** — joint and Cartesian
   control from one script, dynamic HuggingFace Hub config patching for
   version compatibility, gripper debounce logic.
4. **Recording-delay fix** — ~90s → ~15–20s per episode via H.264
   encoding, reduced stats sampling, and parallelized image writing.
5. **Framework-level patches tracked** — camera fps validation, robot
   registration, keyboard listener, video encoder defaults, stats
   sampling — documented so a re-clone from clean upstream doesn't
   silently regress.
