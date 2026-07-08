from lerobot.processor import PolicyAction
import torch
act = PolicyAction(action=torch.zeros((1, 7)))
print(type(act))
