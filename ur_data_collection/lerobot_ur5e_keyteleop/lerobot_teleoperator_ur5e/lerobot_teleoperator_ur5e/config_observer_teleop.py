from dataclasses import dataclass

from lerobot.teleoperators.config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("observer_teleop")
@dataclass
class ObserverTeleopConfig(TeleoperatorConfig):
    """Config for observer teleop that infers actions from TCP pose deltas."""
    use_gripper: bool = True
    reference_frame: str = "base"
