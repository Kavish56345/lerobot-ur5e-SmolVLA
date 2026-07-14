# FILE_DICTIONARY — LeRobot-forked UR5e Workspace

`ur_data_collection/lerobot_ur5e_keyteleop/` unless noted. Active vs.
deprecated status confirmed against chat history, not assumed.

## 1. Recording

### `scripts/core/run_record_gui.py` — **ACTIVE**
Tkinter GUI wrapping `run_record.py`'s backend logic. Runs a background
thread for `run_record()`; a custom `_GUILogHandler` intercepts Python
`logging` output to drive UI state transitions (e.g. auto-switching to
"PROCESSING"/"RECORDING" on specific log markers) rather than polling.
Communicates with the recording backend via a shared `events` dict
(`start_recording`, `exit_early`). This is the v4 iteration — built by
directly editing the original `run_record_gui.py`, not by branching to a
new file.

### `scripts/core/run_record.py` — **ACTIVE**
Core recording backend. Connects to the UR5e in `observer_mode=True`
(`RTDEReceiveInterface` only — read-only), since `vla_arm_complete.py` (in
`pika_ws`) already holds the RTDE write connection during teleop
recording. Reads `scripts/config/cfg.yaml` for session parameters.

### `v2_run_record_gui.py`, `v3_run_record_gui.py` — **DEPRECATED**
Earlier GUI iterations, superseded by direct edits to the original
`run_record_gui.py` rather than being carried forward. Both still contain
the reset-freeze bug (wrong event key + `xdotool` failure) that was fixed
in the current file. Not required — safe to remove/archive.

### `ur5e_new.py` — **DEPRECATED**
Early prototype, HDF5-only output, not LeRobot-format compatible. Not
used, not required.

### `verify_passive_rtde.py` — **DEPRECATED**
Debug/verification script for confirming read-only RTDE connections
worked; not part of the operational pipeline.

### `test_full_inference.py`, `test_policy_action.py`, `test_post.py`, `test_processor.py` — **DEPRECATED**
Untracked scratch/debug files from inference development. Not required.

## 2. Configuration

### `scripts/config/cfg.yaml` — **ACTIVE**
Session-level config: HuggingFace dataset repo id, task description,
episode count/fps, robot IP, gripper thresholds
(`close_threshold: 0.7`, `gripper_bin_threshold: 0.98`), camera device
paths, episode/reset time limits.
**Known gap**: the `camera:` section here is not actually read by the
recording code — camera device paths are hardcoded in Python instead. Low
priority since the same physical addresses are used every session.

### `lerobot_robot_ur5e/config_ur5e.py` — **ACTIVE**
Hardware-level `RobotConfig` dataclass (`UR5eConfig`), registered under
`ur5e_robot`. Defines RTDE frequencies, force-mode gains, position-mode
speed/accel, payload mass/CoG, TCP offset (used in `observer_mode` since
no `RTDEControlInterface` is available there to query it), gripper pin
mapping (Pin 0: close/open, Pin 1: motion profile), and default camera
config (currently `/dev/video5` overhead / `/dev/video7` wrist as
dataclass defaults — differs from `cfg.yaml`'s `/dev/video4`/`/dev/video6`;
since camera indices aren't guaranteed stable across reconnects, treat
whichever is actually plugged in as ground truth, not either file).

## 3. Inference

### `scripts/core/run_inference.py` — **ACTIVE**
Universal SmolVLA live-inference runtime, dual-mode:
- `--mode joint` (default): 7D state (6 joint angles + gripper),
  `moveJ`-based positional control.
- `--mode cartesian`: 48D state (full sensor suite), `speedL`-based
  velocity control.

Loads a policy from HuggingFace Hub, strips config keys unsupported by
the installed `lerobot` version (`use_peft`, `pretrained_revision`,
`rtc_config`, `compile_model`, `compile_mode`) before construction.
Explicitly overrides `close_threshold`/`gripper_bin_threshold` to match
`cfg.yaml`'s recording-time values (0.7/0.98) rather than the SDK's
defaults (0.5) — see Known Gaps in README for validation status.
Implements a gripper hold/debounce veto against chunk-boundary
flip-flopping. Owns both RTDE read and write directly — no `pika_ws`
involvement in this mode.

**Note**: `--cam-overhead`/`--cam-wrist` CLI arguments exist but are not
actually passed into `UR5eConfig(...)` — camera source currently falls
back to whatever `config_ur5e.py`'s dataclass defaults resolve to at
runtime. Not a priority fix given camera address volatility across
reconnects.

## 4. Robot Class

### `lerobot_robot_ur5e/ur5e.py` — **ACTIVE**
The `UR5e` class implementing LeRobot's robot interface: `connect()`,
`get_observation()`, `_set_gripper()` (raw RTDE Digital I/O — same Pin
0/Pin 1 protocol as `pika_ws`'s `/control_gripper` ROS service, but
independently implemented, not shared code), `set_episode_reference_pose()`
(Cartesian-mode relative TCP deltas).

## 5. Framework-Level Patches (inside `src/lerobot/`, not this package)

See README for the four confirmed edits: `cameras/opencv/camera_opencv.py`,
`robots/utils.py`, `utils/control_utils.py`, `datasets/video_utils.py`,
plus a targeted sample-count reduction in `datasets/compute_stats.py`
(100→20 sampled images per camera for episode stats) as part of the
recording-delay fix.
