#!/usr/bin/env python3
"""
Universal SmolVLA UR5e Live Inference Script
Supports both joint-space (speedJ) and Cartesian-space (speedL) control modes.

Usage examples:
  # Joint control (default)
  python run_inference.py

  # Cartesian control with custom policy and prompt
  python run_inference.py --mode cartesian \
    --policy TahsinOP/smolvla_ur5e_insert_policy \
    --task "Pick and Place the pink object"

  # Dry-run (no robot movement)
  python run_inference.py --dry-run

  # Override scale or fps
  python run_inference.py --scale 2.0 --fps 10
"""
import time
import argparse
import logging
import cv2
import torch
import numpy as np
from pathlib import Path
import sys

# Setup package paths to import local robot definitions
_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
_PKG_DIR     = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_SCRIPTS_DIR))
sys.path.insert(0, str(_PKG_DIR))

from lerobot.policies.factory import make_policy
from lerobot.configs.policies import PreTrainedConfig
from lerobot_robot_ur5e import UR5eConfig, UR5e

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# Defaults  (override at launch with CLI args)
# ---------------------------------------------------------
DEFAULT_POLICY_ID   = "TahsinOP/smolvla_ur5e_joints_policy"
DEFAULT_TASK_PROMPT = "pick and place green cube"
DEFAULT_MODE        = "joint"      # "joint" | "cartesian"
ROBOT_IP            = "172.22.22.2"
IMG_SIZE            = 256


def preprocess_image(frame_bgr: np.ndarray, device: str) -> torch.Tensor:
    """Resize, convert to RGB, normalize and return [1, 3, H, W] tensor."""
    resized = cv2.resize(frame_bgr, (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0).to(device)


def main():
    parser = argparse.ArgumentParser(description="UR5e SmolVLA Universal Live Inference")
    parser.add_argument("--mode",   default=DEFAULT_MODE,
                        choices=["joint", "cartesian"],
                        help="Control mode: 'joint' uses speedJ, 'cartesian' uses speedL (default: joint)")
    parser.add_argument("--policy", default=DEFAULT_POLICY_ID,
                        help=f"HuggingFace policy repo ID (default: {DEFAULT_POLICY_ID})")
    parser.add_argument("--task",   default=DEFAULT_TASK_PROMPT,
                        help=f"Language task prompt sent to the VLA (default: '{DEFAULT_TASK_PROMPT}')")
    parser.add_argument("--fps",    type=float, default=15.0,
                        help="Inference loop rate in Hz (default: 15)")
    parser.add_argument("--scale",  type=float, default=1.0,
                        help="Velocity/speed scale multiplier applied to raw model outputs (default: 1.0)")
    parser.add_argument("--n-action-steps", type=int, default=None,
                        help="Override policy's n_action_steps (default: None = use trained value from config.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print predicted actions without moving the robot")
    parser.add_argument("--cam-overhead", default="/dev/video4",
                        metavar="DEV",
                        help="Overhead camera device path (default: /dev/video4)")
    parser.add_argument("--cam-wrist",    default="/dev/video6",
                        metavar="DEV",
                        help="Wrist camera device path (default: /dev/video6)")
    args = parser.parse_args()
    args = parser.parse_args()

    POLICY_ID   = args.policy
    TASK_PROMPT = args.task
    MODE        = args.mode

    print(f"\n{'='*55}")
    print(f"  Mode     : {MODE.upper()}")
    print(f"  Policy   : {POLICY_ID}")
    print(f"  Task     : '{TASK_PROMPT}'")
    print(f"  FPS      : {args.fps}  |  Scale: {args.scale}")
    print(f"  Dry-run  : {args.dry_run}")
    print(f"{'='*55}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------------------------------------------
    # 1. Load policy (strip unknown config keys for older lerobot builds)
    # ------------------------------------------------------------------
    from huggingface_hub import hf_hub_download
    import json, tempfile, os, shutil

    config_path = hf_hub_download(repo_id=POLICY_ID, filename="config.json")

    model_path = "/tmp/hf_download/model.safetensors"
    if not os.path.exists(model_path):
        logger.info("Local wget cache not found – using python download...")
        model_path = hf_hub_download(repo_id=POLICY_ID, filename="model.safetensors")

    temp_dir = tempfile.mkdtemp()
    with open(config_path, "r") as f:
        config_data = json.load(f)

    for key in ["use_peft", "pretrained_revision", "rtc_config", "compile_model", "compile_mode"]:
        config_data.pop(key, None)

    with open(Path(temp_dir) / "config.json", "w") as f:
        json.dump(config_data, f)

    try:
        os.symlink(model_path, Path(temp_dir) / "model.safetensors")
    except OSError:
        shutil.copy(model_path, Path(temp_dir) / "model.safetensors")

    cfg = PreTrainedConfig.from_pretrained(temp_dir)
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    policy_cls = get_policy_class(cfg.type)
    policy = policy_cls.from_pretrained(temp_dir)

    # Override chunk consumption (no retraining needed): n_action_steps controls
    # how many of the trained chunk_size=50 predicted actions get consumed before
    # a new forward pass runs. Lower = more overlap opportunity, shorter commit
    # horizon per chunk, may reduce boundary flip-flopping (e.g. gripper reopening
    # right after a fresh grasp).
    if args.n_action_steps is not None:
        original_n = policy.config.n_action_steps
        policy.config.n_action_steps = args.n_action_steps
        policy.reset()  # re-creates self._queues deque with new maxlen
        print(f"[INIT] n_action_steps overridden: {original_n} -> {policy.config.n_action_steps}")

    policy.to(device)
    policy.eval()

    print("====== [INIT] Initializing LeRobot Processors ======")
    pre_processor, post_processor = make_pre_post_processors(cfg, pretrained_path=POLICY_ID)

    # ------------------------------------------------------------------
    # 2. Connect robot
    # ------------------------------------------------------------------
    print(f"====== [INIT] Connecting to UR5e at {ROBOT_IP} ======")
    config = UR5eConfig(
        robot_ip=ROBOT_IP,
        debug=False,
        reference_frame="tcp",
        control_space="position",
        use_gripper=True,
        close_threshold=0.7,         # match cfg.yaml record-time value (was defaulting to 0.5)
        gripper_bin_threshold=0.98,  # match cfg.yaml record-time value (was defaulting to 0.5)
    )
    robot = UR5e(config)
    robot.connect()

    # Reference pose only matters for Cartesian mode (relative TCP deltas)
    if MODE == "cartesian":
        print("====== [INIT] Setting episode reference EE pose (Cartesian mode) ======")
        robot.set_episode_reference_pose()

    # Camera warm-up
    print("====== [INIT] Warming up cameras... ======")
    while True:
        obs = robot.get_observation()
        if obs.get("overhead") is not None and obs.get("wrist") is not None:
            break
        time.sleep(0.1)

    # For 48D state (cartesian mode), get expected key order once
    if MODE == "cartesian":
        state_keys = list(robot._motors_ft.keys())

    print(f"\n====== [START] Inference loop active at {args.fps} Hz ({MODE.upper()} mode) ======")
    print(f"Task: '{TASK_PROMPT}'")
    print("Press Ctrl+C to stop.\n")

    step_count = 0
    MIN_HOLD_STEPS = int(1.0 * args.fps)   # hold closed >=1s before locking
    gripper_hold_counter = [0]              # list so it's mutable inside the loop
    gripper_locked_closed = [False]
    try:
        while True:
            t0 = time.perf_counter()
            step_count += 1

            # ----------------------------------------------------------
            # 3. Fetch observation
            # ----------------------------------------------------------
            obs_dict = robot.get_observation()
            frame_overhead = obs_dict.get("overhead")
            frame_wrist    = obs_dict.get("wrist")

            if frame_overhead is None or frame_wrist is None:
                print(f"[WARNING] Frame dropped at step {step_count}, skipping...")
                time.sleep(0.01)
                continue

            overhead_t = preprocess_image(frame_overhead, device)
            wrist_t    = preprocess_image(frame_wrist,    device)

            # Build state tensor based on mode
            if MODE == "joint":
                # 7D: 6 joint angles (rad) + gripper position
                joint_positions = robot._arm["rtde_r"].getActualQ()   # [float x6]
                gripper_pos     = robot._gripper_position              # float 0–1
                state_array = np.array(joint_positions + [gripper_pos], dtype=np.float32)
            else:
                # 48D: full sensor suite
                state_array = np.array([obs_dict[k] for k in state_keys], dtype=np.float32)

            state_t = torch.from_numpy(state_array).unsqueeze(0).to(device)

            # ----------------------------------------------------------
            # 4. Forward pass
            # ----------------------------------------------------------
            raw_batch = {
                "observation.images.overhead": overhead_t,
                "observation.images.wrist":    wrist_t,
                "observation.state":           state_t,
                "task":                        [TASK_PROMPT],
            }

            with torch.no_grad():
                batch   = pre_processor(raw_batch)
                actions = policy.select_action(batch)   # shape [1, 7]

            # ----------------------------------------------------------
            # 5. Post-process & execute
            # ----------------------------------------------------------
            actions_unnorm = post_processor(actions)
            action_np      = actions_unnorm[0].cpu().numpy()   # (7,)

            gripper_val  = action_np[6]
            should_close = gripper_val < config.close_threshold

            # Debounce: once gripper has been closed continuously for
            # MIN_HOLD_STEPS, veto any spurious reopen from a freshly
            # regenerated chunk. This masks chunk-boundary flip-flopping
            # regardless of root cause.
            if should_close:
                gripper_hold_counter[0] += 1
                if gripper_hold_counter[0] >= MIN_HOLD_STEPS:
                    gripper_locked_closed[0] = True
            else:
                if gripper_locked_closed[0]:
                    should_close = True  # veto the reopen
                else:
                    gripper_hold_counter[0] = 0

            gripper_str  = "CLOSE" if should_close else "OPEN"
            prefix       = "[DRY-RUN]" if args.dry_run else "[LIVE]"

            if MODE == "joint":
                raw_joints = action_np[:6]   # absolute target joint angles (rad)
                print(f"{prefix} Step {step_count:4d} | Joints(rad): {np.round(raw_joints, 4)} | Gripper: {gripper_str} ({gripper_val:.2f})")

                if not args.dry_run:
                    # moveJ: positional control — moves TO the target angles (NOT velocity!)
                    # args.scale repurposed as joint speed (rad/s cap), default 1.0 rad/s = safe
                    joint_speed = float(np.clip(args.scale, 0.05, 3.0))
                    robot._arm["rtde_c"].moveJ(
                        [float(v) for v in raw_joints],
                        joint_speed,   # max speed (rad/s)
                        1.0,           # acceleration (rad/s²)
                        asynchronous=True  # non-blocking so loop continues at 15Hz
                    )
                    if should_close != robot._gripper_closed:
                        robot._set_gripper(should_close)

            else:  # cartesian
                raw_spatial = action_np[:6]
                spatial_scaled = [float(v * args.scale) for v in raw_spatial]
                print(f"{prefix} Step {step_count:4d} | CartVel(m/s): {np.round(raw_spatial, 4)} | Gripper: {gripper_str} ({gripper_val:.2f})")

                if not args.dry_run:
                    # speedL(velocities, acceleration, time)
                    robot._arm["rtde_c"].speedL(spatial_scaled, 1.0, 0.0)
                    if should_close != robot._gripper_closed:
                        robot._set_gripper(should_close)

            # Rate control
            elapsed    = time.perf_counter() - t0
            sleep_time = (1.0 / args.fps) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n====== [STOP] Ctrl+C received – stopping robot... ======")
    except Exception as e:
        logger.error(f"[ERROR] Inference failed: {e}", exc_info=True)
    finally:
        try:
            if MODE == "joint":
                robot._arm["rtde_c"].speedJ([0.0] * 6, 1.0, 0.1)
            else:
                robot._arm["rtde_c"].speedL([0.0] * 6, 1.0, 0.1)
        except Exception:
            pass
        robot.disconnect()
        print("Disconnected cleanly.")


if __name__ == "__main__":
    main()
