import json
import os
import tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_policy

POLICY_ID = "TahsinOP/smolvla_ur5e_insert_policy"
print("Downloading files...")
config_path = hf_hub_download(repo_id=POLICY_ID, filename="config.json")
model_path = hf_hub_download(repo_id=POLICY_ID, filename="model.safetensors")

temp_dir = tempfile.mkdtemp()
print(f"Creating mock repo at {temp_dir}...")

with open(config_path, "r") as f:
    config_data = json.load(f)

for key in ["use_peft", "pretrained_revision", "rtc_config", "compile_model", "compile_mode"]:
    config_data.pop(key, None)

with open(Path(temp_dir) / "config.json", "w") as f:
    json.dump(config_data, f)

os.symlink(model_path, Path(temp_dir) / "model.safetensors")

print("Loading config...")
cfg = PreTrainedConfig.from_pretrained(temp_dir)
cfg.pretrained_path = temp_dir

print("Loading policy...")
policy = make_policy(cfg)
print("Policy loaded successfully:", type(policy))
