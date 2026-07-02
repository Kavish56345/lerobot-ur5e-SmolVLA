"""
ObserverTeleop — Passive teleoperator that records joint-space actions.

Used in Pika mode: vla_arm_complete.py controls the arm via RTDEControlInterface,
while ur5e-record runs in observer mode (RTDEReceiveInterface only).
This class captures actual joint angles via getActualQ() each timestep.
"""

import logging
import time
from typing import Any

from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.utils.errors import DeviceNotConnectedError

from .config_observer_teleop import ObserverTeleopConfig

logger = logging.getLogger(__name__)


class ObserverTeleop(Teleoperator):
    """Passive teleop that infers actions from observed TCP pose changes."""

    config_class = ObserverTeleopConfig
    name = "observer_teleop"

    def __init__(self, config: ObserverTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot = None
        self._prev_pose = None
        self._connected = False
        self.logs = {}

    def set_robot(self, robot) -> None:
        """Bind to the UR5e robot instance to read EE pose from RTDEReceiveInterface."""
        self.robot = robot

    @property
    def action_features(self) -> dict:
        """7-D joint-space action: 6 joint angles + 1 gripper."""
        features: dict = {f"joint_{i}.pos": float for i in range(1, 7)}
        if self.config.use_gripper:
            features["gripper_position"] = float
        return features

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        self._prev_pose = None
        self._connected = True
        logger.info("[ObserverTeleop] Connected — will infer actions from TCP pose deltas.")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def get_action(self) -> dict[str, Any]:
        """Return current joint positions as the action (joint-space recording)."""
        if not self._connected:
            raise DeviceNotConnectedError("ObserverTeleop is not connected.")
        if self.robot is None:
            raise RuntimeError("ObserverTeleop: robot not set. Call set_robot() before get_action().")

        before_read_t = time.perf_counter()

        # Read current joint positions from RTDE
        joint_q = self.robot._arm["rtde_r"].getActualQ()  # list of 6 floats (radians)

        action = {f"joint_{i+1}.pos": float(joint_q[i]) for i in range(6)}

        if self.config.use_gripper:
            # Bit 16 = Tool Digital Out 0 (gripper close pin).
            # High (bit=1) = Closed → gripper_position = 0.0
            # Low  (bit=0) = Open  → gripper_position = 1.0
            try:
                raw_bits = self.robot._arm["rtde_r"].getActualDigitalOutputBits()
                gripper_closed = bool((raw_bits >> 16) & 1)
                action["gripper_position"] = 0.0 if gripper_closed else 1.0
            except Exception:
                action["gripper_position"] = 1.0  # fallback: open

        self.logs["read_pos_dt_s"] = time.perf_counter() - before_read_t
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        pass

    def disconnect(self) -> None:
        self._connected = False
        self._prev_pose = None
        logger.info("[ObserverTeleop] Disconnected.")
