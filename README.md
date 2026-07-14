# LeRobot UR5e Teleoperation & VLA Inference (`lerobot`, forked)

Custom fork of HuggingFace's `lerobot`, adding a UR5e robot integration:
LeRobot-format dataset recording during Pika teleoperation, and closed-loop
SmolVLA inference on the physical arm.

> **This is a modified fork, not a plugin on top of clean upstream LeRobot.**
> Four files inside `src/lerobot/` itself have been patched (see
> [Framework Patches](#framework-patches-not-just-plugin-code) below). A
> fresh `pip install lerobot` would silently lose all of them — always
> install from this fork.

## Relationship to `pika_ws`

Same physical UR5e, same two USB cameras (nominally `/dev/video4`
overhead / `/dev/video6` wrist — indices can shift on reconnect, not a bug
to chase). Two distinct usage modes, never run both control paths at once:

- **Teleop recording**: `pika_ws`'s `vla_arm_complete.py` holds the sole
  RTDE **write** connection (drives the arm from Pika input).
  `run_record.py` here connects in `observer_mode=True`
  (`RTDEReceiveInterface` only) — **read-only**, just logging joint/TCP
  state alongside the two camera feeds. The UR controller permits multiple
  RTDE readers but only one writer, which is what makes this safe.
- **Standalone inference**: `run_inference.py` owns both read *and* write
  RTDE connections itself. `pika_ws` is not involved at all in this mode.

## 🛠 Tech Stack

- HuggingFace LeRobot (this fork), dataset schema v2.1/v3.0 compatible
- UR5e via RTDE — `speedJ`/`moveJ` (joint) or `speedL` (Cartesian)
- Tkinter GUI for recording (event-driven, not global-keyboard-hook based
  — chosen specifically because `pynput`-style hooks don't work on
  Wayland)
- Dual OpenCV camera streams
- PyTorch + HuggingFace Hub for SmolVLA policy loading/inference

## ⚙️ Setup

```bash
git clone <this-fork> /home/adminc/lerobot
cd /home/adminc/lerobot
pip install -e .

cd ur_data_collection/lerobot_ur5e_keyteleop
pip install -e .
```

Ensure the UR5e is reachable at `172.22.22.2` (adjust in `cfg.yaml` if
needed) and both cameras are connected.

## 🚀 Execution

### 1. Dataset recording (correct entry point matters)

```bash
cd /home/adminc/lerobot/ur_data_collection/lerobot_ur5e_keyteleop
python scripts/core/run_record_gui.py
```

**Use this exact command.** Two other ways of starting a recording session
exist in this codebase and must **not** be used:
- `ur5e-record` (the stock LeRobot CLI entry point) opens a full
  `RTDEControlInterface` — this **conflicts** with `vla_arm_complete.py`
  holding the write connection during teleop recording.
- `ur5e_new.py` is an early HDF5-only prototype, not LeRobot-compatible.

Controls in the GUI:
- **Space** — start recording current episode
- **Right (→)** — save episode & advance
- **Left (←)** — discard & re-record
- **Escape** — stop session & finalize dataset

Configuration (fps, task description, camera indices, episode count) is
in `scripts/config/cfg.yaml`.

**Known limitation**: camera device paths are currently hardcoded in
Python rather than read from `cfg.yaml`'s `camera:` section, despite that
section existing and looking authoritative. Not fixed — low priority
since the same physical camera addresses are used every session.

### 2. Live SmolVLA inference

```bash
cd /home/adminc/lerobot/ur_data_collection/lerobot_ur5e_keyteleop/scripts/core

# Default: joint-space control (moveJ), default policy
python run_inference.py

# Cartesian mode with a custom policy/prompt
python run_inference.py --mode cartesian \
  --policy TahsinOP/smolvla_ur5e_insert_policy \
  --task "Pick and Place the pink object"

# Dry-run (no robot movement)
python run_inference.py --dry-run
```

## Framework Patches (not just plugin code)

These are edits inside `src/lerobot/` itself — part of what makes this a
fork rather than an installable extension:

| File | Change | Why |
|---|---|---|
| `cameras/opencv/camera_opencv.py` | Fixed fps-validation float/int comparison bug | Was falsely rejecting valid camera fps values |
| `robots/utils.py` | Registered UR5e in the robot factory dispatch | Needed so `lerobot`'s generic tooling recognizes `ur5e_robot` |
| `utils/control_utils.py` | Added space-bar handling to `init_keyboard_listener()` | Supports the GUI's recording trigger |
| `datasets/video_utils.py` | Encoder defaults changed `libsvtav1`→`h264`, `crf` 30→23, `g` 2→10 | AV1 encoding was the dominant cost in the ~90s inter-episode wait; H.264 cut this to ~15–20s with no training-quality impact (still `.mp4`, decoder-agnostic) |

## Known Gaps / Future Work

1. **Camera paths hardcoded, not read from `cfg.yaml`** — works today
   because the same camera addresses are used every time; would need
   fixing if camera wiring changes.
2. **Real-Time Chunking (RTC)** — the installed `lerobot` version doesn't
   support it; `rtc_config` is stripped from policy configs before
   loading to avoid a crash. Chunk-boundary smoothing is currently absent.
   Flagged for a future `lerobot` version upgrade.
3. **Gripper action threshold** (`close_threshold`/`gripper_bin_threshold`)
   — `run_inference.py` currently hardcodes these to match `cfg.yaml`'s
   recording-time values (0.7 / 0.98) instead of the SDK defaults (0.5),
   and a hold/debounce veto against chunk-boundary flip-flopping is
   implemented. This addresses the oscillating grasp/drop issue seen
   earlier, but **has not yet been independently confirmed fixed on
   hardware** — treat as still-open until validated on a live run.
4. **~15–20s residual recording delay** — down from ~90s after: (a)
   switching to H.264, (b) reducing `compute_episode_stats()`'s PNG
   sample count, (c) parallelizing the image-writer across 2–4 worker
   processes so it no longer blocks the main thread. Considered resolved
   for practical purposes.
