# UR5e LeRobot Integration
This repository integrates a UR5e robotic arm into the [Hugging Face LeRobot](https://github.com/huggingface/lerobot) data collection pipeline. It implements direct RTDE control for the arm, RTDE Digital I/O for the gripper, and supports dual OpenCV camera inputs (wrist and overhead) for Vision-Language Action (VLA) data recording.

## Hardware Setup
- **Robot Arm**: Universal Robots UR5e
- **Controller IP**: `172.22.22.2`
- **Gripper**: Commanded via RTDE Tool Digital I/O (Pin 0 for open/close, Pin 1 for profile)
- **Cameras**: 2x Lenovo USB Cameras (Overhead at `/dev/video4`, Wrist at `/dev/video6`)

## Installation

### 1. Enable LeRobot Workspace
The integration depends on `lerobot` being installed in editable mode from the local workspace (`src/lerobot`) to ensure all dataset feature APIs (like `hw_to_dataset_features`) are available.

```bash
conda activate lerobot
cd ~/lerobot
pip install -e . --no-deps
```

### 2. Install UR5e Plugins
The UR5e integration is split into three companion packages. Install them in editable mode:

```bash
cd ~/lerobot
pip install -e ur_data_collection/lerobot_ur5e_keyteleop/lerobot_robot_ur5e/ \
            -e ur_data_collection/lerobot_ur5e_keyteleop/lerobot_teleoperator_ur5e/ \
            -e ur_data_collection/lerobot_ur5e_keyteleop/
```

This installs the `ur5e_robot` factory endpoints, the custom `ur5e_keyboard` teleoperator, and the backend data collection scripts.

## System Architecture & Fixes Applied

To make the UR5e plugin compliant with the latest LeRobot API and the specific hardware setup, several deep integration modifications were completed:

### Action / Observation Pipeline
- **Factory Registration**: The UR5e robot class is registered in `RobotConfig` as `"ur5e_robot"`, bypassing draccus configuration auto-discovery by injecting it directly into `lerobot/robots/utils.py`.
- **Gripper Rewrite**: Removed all legacy `pyDHgripper` USB serial control. The gripper is now mapped entirely through `RTDEIOInterface.setToolDigitalOut`. The state is tracked locally inside `ur5e.py` without requiring an encoder readback, using an action threshold (`0.5`) to trigger binary open/close states.
- **Camera Configuration**: Legacy RealSense dependency was stripped from `run_record.py`. Instead, dual `OpenCVCameraConfig` objects are instantiated strictly within `config_ur5e.py`, matching the framework's native `make_cameras_from_configs()` paradigm.

### Backend Fixes
- **FFMPEG Property Rejection**: Fixed an OpenCV `RuntimeError` where the FFMPEG backend silently rejected frame rate (`cv2.CAP_PROP_FPS`) and resolution configuration sets (`success=False`). The `camera_opencv.py` validation logic was patched to ignore the boolean success flag and only strictly validate the physical hardware readback value (`actual_fps == 30.0`).
- **Feature Schema Upgrade**: Upgraded `run_record.py` to use `hw_to_dataset_features` instead of the deprecated `make_dataset_features` API, ensuring HF Dataset compatibility.
- **Data Cleanup Guards**: Fixed a segmentation fault triggering when `ur5e-record` terminated early. Wrapped `teleop.disconnect()` behind an `.is_connected` guard.

## How to Record Data

### 1. Safe Dry Run (Validation Mode)
To spin up the script, open cameras, and render the `rerun.io` visualizer **without activating robot motion**, use the debug flag. This also bypasses the gripper IO.

```bash
conda activate lerobot
cd ~/lerobot
ur5e-record --robot.use_gripper=false --robot.debug=true
```

### 2. Live Data Collection
Ensure the UR5e teach pendant is switched into **Remote Control** mode so RTDE can assume command. 

```bash
ur5e-record
```
*(Note: Default configurations are loaded from `ur_data_collection/lerobot_ur5e_keyteleop/scripts/config/cfg.yaml`, which sets the episode times, FPS, and dataset repository).*

### 3. Keyboard Teleoperation
When recording, the following keybinds control the arm in Cartesian space:
- **X-axis**: W (forward) / S (back)
- **Y-axis**: A (left) / D (right)
- **Z-axis**: Q (up) / E (down)
- **Rotation**: R/T (Rx), F/G (Ry), V/B (Rz)
- **Gripper**: L (close) / O (open)

### 4. Saving & Visualizing Episodes
Once an episode completes (or you press the stop key), the pipeline saves the episode to `~/.cache/huggingface/lerobot/<repo_id>`.

To visualize the live streams during recording, open the link printed to your terminal:
`Connect by running rerun --connect rerun+http://127.0.0.1:9876/proxy`

You will see synchronous timelines for TCP actions (`action.delta_x`, etc.), actual joint positions, and dual RGB camera streams (`observation.overhead`, `observation.wrist`).
