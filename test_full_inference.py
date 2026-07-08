import torch
import numpy as np
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, "/home/adminc/lerobot/ur_data_collection/lerobot_ur5e_keyteleop/scripts/core")
import run_inference

print("Testing loading logic...")
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

temp_dir = "/tmp/hf_download"
POLICY_ID = "TahsinOP/smolvla_ur5e_insert_policy"
cfg = PreTrainedConfig.from_pretrained(temp_dir)
policy_cls = get_policy_class(cfg.type)
policy = policy_cls.from_pretrained(temp_dir)
policy.to("cpu")
policy.eval()

pre_post = make_pre_post_processors(cfg, pretrained_path=POLICY_ID)
pre_processor, post_processor = pre_post[0], pre_post[1]

print("Mocking a step in the inference script...")
raw_batch = {
    "observation.images.overhead": torch.zeros((1, 3, 256, 256)),
    "observation.images.wrist": torch.zeros((1, 3, 256, 256)),
    "observation.state": torch.zeros((1, 48)),
    "task": ["Pick and Place the pink object"]
}

with torch.no_grad():
    batch = pre_processor(raw_batch)
    actions = policy.select_action(batch)
    
print(f"Policy action output shape: {actions.shape}")

actions_unnorm = post_processor(actions)
action_np = actions_unnorm[0].cpu().numpy()

delta_x, delta_y, delta_z = action_np[0:3]
delta_rx, delta_ry, delta_rz = action_np[3:6]
gripper_val = action_np[6]

spatial = np.clip([delta_x, delta_y, delta_z, delta_rx, delta_ry, delta_rz], -0.05, 0.05)

print(f"Final output mechanical parsing logic successfully completed!")
print(f"XYZ: {spatial[0:3]}, RPY: {spatial[3:6]}, GRIPPER: {gripper_val}")
