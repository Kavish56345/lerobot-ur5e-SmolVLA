"""
ObserverTeleop — Passive teleoperator that infers actions from TCP pose changes.

Used in Pika mode: vla_arm_complete.py controls the arm via RTDEControlInterface,
while ur5e-record runs in observer mode (RTDEReceiveInterface only).
This class captures what the arm *actually did* by differencing sequential TCP poses.
"""

import logging
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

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
        features = {
            "delta_x": float,
            "delta_y": float,
            "delta_z": float,
            "delta_rx": float,
            "delta_ry": float,
            "delta_rz": float,
        }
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
        """Compute action as delta between current and previous TCP pose."""
        if not self._connected:
            raise DeviceNotConnectedError("ObserverTeleop is not connected.")

        before_read_t = time.perf_counter()

        # Read current EE pose from the robot's RTDEReceiveInterface
        curr_pose = np.array(self.robot.get_ee_pose(), dtype=float)

        zero_action = {
            "delta_x": 0.0, "delta_y": 0.0, "delta_z": 0.0,
            "delta_rx": 0.0, "delta_ry": 0.0, "delta_rz": 0.0,
        }

        if self._prev_pose is None:
            self._prev_pose = curr_pose.copy()
            if self.config.use_gripper:
                zero_action["gripper_position"] = 1.0  # default: open
            self.logs["read_pos_dt_s"] = time.perf_counter() - before_read_t
            return zero_action

        # Compute position delta
        delta_pos = curr_pose[:3] - self._prev_pose[:3]

        # Compute rotation delta (rotation vector difference)
        curr_rot = R.from_rotvec(curr_pose[3:])
        prev_rot = R.from_rotvec(self._prev_pose[3:])
        delta_rot = (curr_rot * prev_rot.inv()).as_rotvec()

        self._prev_pose = curr_pose.copy()

        action = {
            "delta_x": float(delta_pos[0]),
            "delta_y": float(delta_pos[1]),
            "delta_z": float(delta_pos[2]),
            "delta_rx": float(delta_rot[0]),
            "delta_ry": float(delta_rot[1]),
            "delta_rz": float(delta_rot[2]),
        }

        if self.config.use_gripper:
            # Read actual gripper state from RTDE digital outputs.
            # Bit 16 = Tool Digital Out 0 (the gripper close pin on UR5e tool flange).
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
