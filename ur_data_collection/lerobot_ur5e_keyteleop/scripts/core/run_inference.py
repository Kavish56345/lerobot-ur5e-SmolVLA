#!/usr/bin/env python3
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
# Configuration
# ---------------------------------------------------------
POLICY_ID       = "TahsinOP/smolvla_ur5e_insert_policy"
ROBOT_IP        = "172.22.22.2"
TASK_PROMPT     = "Pick and Place the pink object"
IMG_SIZE        = 256

def preprocess_image(frame_bgr: np.ndarray, device: str) -> torch.Tensor:
    """Resize, convert to RGB, normalize, and convert to [1, 3, 256, 256] tensor."""
    resized = cv2.resize(frame_bgr, (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # SmolVLA standard normalization for visual tokens
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0).to(device)

def main():
    parser = argparse.ArgumentParser(description="UR5e SmolVLA Live Inference")
    parser.add_argument("--fps", type=float, default=15.0, help="Inference loop rate (Hz)")
    parser.add_argument("--horizon", type=int, default=1, help="Actions to execute per chunk")
    parser.add_argument("--dry-run", action="store_true", help="Print actions instead of moving robot")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"====== [INIT] Loading model: {POLICY_ID} on {device} ======")
    
    # 1. Load the policy (handling backwards-compatibility by stripping unknown keys)
    logger.info(f"====== [INIT] Downloading & Patching Config for {POLICY_ID} ======")
    from huggingface_hub import hf_hub_download
    import json
    import tempfile
    import os
    import shutil
    
    config_path = hf_hub_download(repo_id=POLICY_ID, filename="config.json")
    
    # Bypass flaky python requests download that gets stuck at 68% by using our stable wget file
    model_path = "/tmp/hf_download/model.safetensors"
    if not os.path.exists(model_path):
        logger.info("Local wget cache not found. Re-attempting python download...")
        model_path = hf_hub_download(repo_id=POLICY_ID, filename="model.safetensors")

    temp_dir = tempfile.mkdtemp()
    
    with open(config_path, "r") as f:
        config_data = json.load(f)

    # Strip new fields that older lerobot versions (draccus) will reject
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
    policy.to(device)
    policy.eval()

    print("\n====== [INIT] Initializing LeRobot Processors ======")
    pre_post = make_pre_post_processors(cfg, pretrained_path=POLICY_ID)
    pre_processor, post_processor = pre_post[0], pre_post[1]

    # 2. Setup robot using existing config definitions
    # This automatically opens RTDE Control/Receive/IO and CV2 streams for overhead/wrist
    print(f"\n====== [INIT] Connecting to UR5e at {ROBOT_IP} ======")
    config = UR5eConfig(
        robot_ip=ROBOT_IP,
        debug=args.dry_run,  # Automatically blocks actual servoL movements in ur5e.py
        reference_frame="tcp",
        control_space="position",
        use_gripper=True
    )
    robot = UR5e(config)
    robot.connect()
    
    # Very important: Sets the reference pose for the relative TCP observation features
    print("\n====== [INIT] Setting episode reference EE pose ======")
    robot.set_episode_reference_pose()

    print("\n====== [INIT] Warming up cameras... ======")
    while True:
        obs = robot.get_observation()
        if obs["overhead"] is not None and obs["wrist"] is not None:
            break
        time.sleep(0.1)

    # Get the exact order of keys expected by the 48D state vector
    state_keys = list(robot._motors_ft.keys())

    print(f"\n====== [START] Inference loop active at {args.fps} Hz ======")
    print(f"Target Prompt: '{TASK_PROMPT}'")
    print("Press 'Ctrl+C' to stop safely.")

    step_count = 0
    try:
        while True:
            t0 = time.perf_counter()
            step_count += 1

            # 3. Fetch Observation (joint positions, TCP poses, camera frames)
            obs_dict = robot.get_observation()
            
            # Note: image keys map to the camera names in UR5eConfig
            frame_overhead = obs_dict["overhead"]
            frame_wrist = obs_dict["wrist"]
            
            if frame_overhead is None or frame_wrist is None:
                print(f"[WARNING] Frame dropped at step {step_count}, skipping...")
                time.sleep(0.01) # Yield thread
                logger.warning("Frame drop detected, skipping inference step.")
                continue
            
            # Construct image tensors [1, 3, 256, 256]
            overhead_t = preprocess_image(frame_overhead, device)
            wrist_t = preprocess_image(frame_wrist, device)
            
            # Extract 48D state vector in exactly the order defined by ur5e.py
            state_array = np.array([obs_dict[k] for k in state_keys], dtype=np.float32)
            state_t = torch.from_numpy(state_array).unsqueeze(0).to(device)

            # 4. Forward Pass
            # The raw batch must go through the huggingface processor to tokenize the language instruction
            raw_batch = {
                "observation.images.overhead": overhead_t,
                "observation.images.wrist": wrist_t,
                "observation.state": state_t,
                "task": [TASK_PROMPT]
            }
            
            with torch.no_grad():
                batch = pre_processor(raw_batch)
                actions = policy.select_action(batch) # Outputs shape [1, 7] (select_action manages chunk queue natively)

            # 5. Executing Actions (Post-Processing)
            # Un-normalize using the dataset_stats embedded inside the HuggingFace post-processor
            # Post processor expects a raw PolicyAction Tensor and returns an un-normalized Tensor natively
            actions_unnorm = post_processor(actions)
            
            # Extract the 7-DOF array for this single step
            action_np = actions_unnorm[0].cpu().numpy()
            
            delta_x, delta_y, delta_z = action_np[0:3]
            delta_rx, delta_ry, delta_rz = action_np[3:6]
            gripper_val = action_np[6]
            
            # By default, diffusion models trained on Twist datasets output un-scaled, raw normalized speeds.
            # You can increase this VELOCITY_SCALE multiplier to make the robot execute faster overall natively.
            VELOCITY_SCALE = 3.0  
            spatial = [
                delta_x * VELOCITY_SCALE, delta_y * VELOCITY_SCALE, delta_z * VELOCITY_SCALE, 
                delta_rx * VELOCITY_SCALE, delta_ry * VELOCITY_SCALE, delta_rz * VELOCITY_SCALE
            ]
            
            # Bypass ur5e.py send_action to directly inject velocities into RTDE speedL
            velocity_vector = [
                float(spatial[0]), float(spatial[1]), float(spatial[2]),
                float(spatial[3]), float(spatial[4]), float(spatial[5])
            ]
            
            # Gripper control maps identical to ur5e.py native method
            should_close = gripper_val < config.close_threshold
            
            if args.dry_run:
                prefix = "[DRY-RUN]"
            else:
                prefix = "[LIVE-RUN]"
            
            gripper_state = "CLOSE" if should_close else "OPEN"
            print(f"{prefix} 7D Vec: [x,y,z, rx,ry,rz]={np.round(spatial, 4)} | Gripper: {gripper_state} ({gripper_val:.2f})")
            
            if not args.dry_run:
                # 1.0 acc, 0.0 time (indicates continuous velocity update until next frame)
                robot._arm["rtde_c"].speedL(velocity_vector, 1.0, 0.0)
                
                # Directly actuate gripper state on pin 0
                if should_close != robot._gripper_closed:
                    robot._set_gripper(should_close)
            # Ensure loop meets target frequency
            elapsed = time.perf_counter() - t0
            sleep_time = (1.0 / args.fps) - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("\n====== [STOP] Safely terminating inference... ======")
    except Exception as e:
        logger.error(f"[ERROR] Inference failed: {e}", exc_info=True)
    finally:
        robot.disconnect()
        logger.info("Disconnected cleanly.")

if __name__ == "__main__":
    main()
