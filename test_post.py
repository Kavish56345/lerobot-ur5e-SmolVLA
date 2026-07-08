from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
import torch

POLICY_ID = "TahsinOP/smolvla_ur5e_insert_policy"
cfg = PreTrainedConfig.from_pretrained("/tmp/hf_download")
pre_processor, post_processor = make_pre_post_processors(cfg, pretrained_path=POLICY_ID)

action_tensor = torch.zeros((1, 7))
class DummyAction:
    def __init__(self, action):
        self.action = action
    def __getitem__(self, key):
        if key == "action": return self.action
        raise KeyError
    def get(self, key, default=None):
        if key == "action": return self.action
        return default

# Try PolicyAction/dict
try:
    print(post_processor({"action": action_tensor}))
except Exception as e:
    print("Dict failed", e)
