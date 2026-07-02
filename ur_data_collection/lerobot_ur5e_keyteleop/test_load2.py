import json
import tempfile
import os
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class

POLICY_ID = "TahsinOP/smolvla_ur5e_insert_policy"
print("Loading config...")
temp_dir = tempfile.mkdtemp()
config_path = hf_hub_download(repo_id=POLICY_ID, filename="config.json")
with open(config_path, "r") as f:
    config_data = json.load(f)

for key in ["use_peft", "pretrained_revision", "rtc_config", "compile_model", "compile_mode"]:
    config_data.pop(key, None)

with open(Path(temp_dir) / "config.json", "w") as f:
    json.dump(config_data, f)
model_path = "/tmp/hf_download/model.safetensors"
if os.path.exists(model_path):
    os.symlink(model_path, Path(temp_dir) / "model.safetensors")

cfg = PreTrainedConfig.from_pretrained(temp_dir)

print(f"Policy type from config: {cfg.type}")
policy_cls = get_policy_class(cfg.type)
policy = policy_cls.from_pretrained(temp_dir)
print(type(policy))
