import torch
import warnings
warnings.filterwarnings("ignore")
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors

temp_dir = "/tmp/hf_download"
cfg = PreTrainedConfig.from_pretrained(temp_dir)
POLICY_ID = "TahsinOP/smolvla_ur5e_insert_policy"

print("Loading processor pipeline...")
pre_post = make_pre_post_processors(cfg, pretrained_path=POLICY_ID)
pre_processor = pre_post[0]

batch = {
    "observation.images.overhead": torch.zeros((1, 3, 256, 256)),
    "observation.images.wrist": torch.zeros((1, 3, 256, 256)),
    "observation.state": torch.zeros((1, 48)),
    "task": ["Pick and Place the pink object"]
}

try:
    print("Pre-processing batch...")
    processed = pre_processor(batch)
    print("SUCCESS!")
    print("Language tokens shape:", processed.get("observation.language.tokens", "FAILED").shape)
    print("Keys in batch:", processed.keys())
except Exception as e:
    import traceback
    traceback.print_exc()
