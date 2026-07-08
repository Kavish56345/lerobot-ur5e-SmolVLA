from dataclasses import dataclass, field
from pathlib import Path

from lerobot.robots.config import RobotConfig
from lerobot.cameras.opencv import OpenCVCameraConfig

@RobotConfig.register_subclass("ur5e_robot")
@dataclass
class UR5eConfig(RobotConfig):
    use_gripper: bool = True
    gripper_reverse: bool = False
    robot_ip: str = "172.22.22.2"
    gripper_pin_close: int = 0   # Tool Digital Out pin: HIGH=close, LOW=open
    gripper_pin_profile: int = 1  # Tool Digital Out pin: HIGH=smooth, LOW=harsh
    gripper_smooth_profile: bool = True  # True=smooth (slow), False=harsh (fast)
    gripper_bin_threshold: float = 0.5   # threshold for binary open/closed state
    close_threshold: float = 0.5   # action threshold: >= this → close gripper
    debug: bool = False
    observer_mode: bool = False  # True = read-only (RTDEReceiveInterface only), for Pika teleop mode
    kp: int = 1200
    kd: int = 600
    kp_rot: int = 2000
    kd_rot: int = 400
    rtde_freq: int = 100
    select_vector: list = field(default_factory=lambda: [1, 1, 1, 0, 0, 0])
    force_limit: list = field(default_factory=lambda: [2, 2, 2, 2, 2, 2])
    pos_delta: float = 0.02
    vel_delta: float = 4.0
    gain_scale: float = 1.5
    speed: float = 0.5
    acceleration: float = 0.5
    servo_time: float = 0.1
    lookahead_time: float = 0.1
    gain: int = 300
    payload_mass: float = 1.601
    payload_cog: list = field(default_factory=lambda: [0.011, -0.002, 0.052])
    init_pose: list = field(default_factory=lambda: [0.614137, -0.074413, 0.122977, 2.126091, -2.270512, -0.030781])
    init_pose_range: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    reference_frame: str = "base"  # "base" or "tcp"
    control_space: str = "position"  # "position" or "force"
    # TCP offset used in observer_mode (no rtde_c available to call getTCPOffset).
    # Set this to match your UR5e's active TCP tool frame [x, y, z, rx, ry, rz].
    # If your TCP offset is zero (flange = TCP), leave as default all-zeros.
    observer_tcp_offset: list = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cameras: dict = field(default_factory=lambda: {
        "overhead": OpenCVCameraConfig(index_or_path=Path("/dev/video5"), fps=30, width=640, height=480),
        "wrist": OpenCVCameraConfig(index_or_path=Path("/dev/video7"), fps=30, width=640, height=480),
    })
