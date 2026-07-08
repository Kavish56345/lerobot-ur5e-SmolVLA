#!/usr/bin/env python3
"""
ur5e_new.py — Passive UR5e Data Collection Script
===================================================
Records robot telemetry + dual camera frames into HDF5 datasets.

Reads ONLY from RTDE (RTDEReceiveInterface). Never writes to the robot.
Safe to run alongside any other RTDE controller script on the same IP.

Usage:
    python ur5e_new.py

Press Ctrl+C to stop recording and save the current episode.
"""

import os
import sys
import time
import signal
import datetime
import numpy as np
import cv2

# ---------------------------------------------------------------------------
# Configuration — edit these to match your setup
# ---------------------------------------------------------------------------

ROBOT_IP       = "172.22.22.2"
TARGET_FPS     = 15
SAMPLE_INTERVAL = 1.0 / TARGET_FPS

CAM_OVERHEAD_DEV = "/dev/video4"   # Lenovo Camera B (overhead/context view)
CAM_WRIST_DEV    = "/dev/video6"   # Lenovo Camera A (wrist/close-up view)
CAM_WIDTH        = 640
CAM_HEIGHT       = 480

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")

# Gripper detection — Tool Digital Output bit index
GRIPPER_BIT = 16  # bit 16 = Tool DO 0; High=Closed, Low=Open

# ---------------------------------------------------------------------------
# Lazy-import heavy deps so errors are caught early
# ---------------------------------------------------------------------------

try:
    import h5py
except ImportError:
    print("❌  h5py not found. Install it: pip install h5py")
    sys.exit(1)

try:
    from rtde_receive import RTDEReceiveInterface
except ImportError:
    print("❌  ur_rtde not found. Install it: pip install ur_rtde")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Camera helper
# ---------------------------------------------------------------------------

class CameraCapture:
    """Thin wrapper around cv2.VideoCapture for a single USB camera."""

    def __init__(self, device: str, width: int, height: int, label: str = ""):
        self.device = device
        self.label  = label or device
        self._cap   = None
        self._width  = width
        self._height = height

    def connect(self) -> None:
        self._cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"[CAM] Cannot open camera: {self.device}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        # Grab one dummy frame to warm up the sensor
        self._cap.read()
        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[CAM] {self.label:<10} connected @ {actual_w}x{actual_h}  ({self.device})")

    def read(self) -> np.ndarray:
        """Return (H, W, 3) uint8 BGR frame, or a blank frame on failure."""
        ret, frame = self._cap.read()
        if not ret or frame is None:
            print(f"[WARN] {self.label}: frame grab failed — returning blank frame.")
            return np.zeros((self._height, self._width, 3), dtype=np.uint8)
        return frame  # BGR uint8

    def disconnect(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ---------------------------------------------------------------------------
# Main recorder
# ---------------------------------------------------------------------------

class PassiveUR5eRecorder:
    """
    Passive recorder: RTDEReceiveInterface (read-only) + 2 cameras.
    Buffers one episode in RAM, then writes to HDF5 on save.
    """

    def __init__(self):
        self._rtde_r   : RTDEReceiveInterface | None = None
        self._cam_oh   = CameraCapture(CAM_OVERHEAD_DEV, CAM_WIDTH, CAM_HEIGHT, "overhead")
        self._cam_wr   = CameraCapture(CAM_WRIST_DEV,    CAM_WIDTH, CAM_HEIGHT, "wrist")
        self._connected = False

        # In-memory buffers for current episode
        self._buf_joint_pos   : list[np.ndarray] = []
        self._buf_tcp_pose    : list[np.ndarray] = []
        self._buf_gripper     : list[float]       = []
        self._buf_img_overhead: list[np.ndarray] = []
        self._buf_img_wrist   : list[np.ndarray] = []
        self._buf_timestamp   : list[float]       = []

    # ------------------------------------------------------------------
    # Connect / disconnect
    # ------------------------------------------------------------------

    def connect(self) -> None:
        print(f"\n[RTDE] Connecting (read-only) to UR5e @ {ROBOT_IP} ...")
        self._rtde_r = RTDEReceiveInterface(ROBOT_IP)
        joints = self._rtde_r.getActualQ()
        if joints is None or len(joints) != 6:
            raise RuntimeError("[RTDE] Could not read joint positions — check robot connection / remote control mode.")
        print(f"[RTDE] Connected. Current joints: {[round(j, 4) for j in joints]}")

        print("\n[CAM] Initializing cameras...")
        self._cam_oh.connect()
        self._cam_wr.connect()

        self._connected = True
        print("\n✅  All connections established.\n")

    def disconnect(self) -> None:
        if self._rtde_r is not None:
            try:
                self._rtde_r.disconnect()
            except Exception:
                pass
            self._rtde_r = None
        self._cam_oh.disconnect()
        self._cam_wr.disconnect()
        self._connected = False
        print("[INFO] All connections closed.")

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_observation(self) -> dict:
        """Fetch one timestep worth of data from RTDE + cameras."""
        joint_pos  = np.array(self._rtde_r.getActualQ(),       dtype=np.float64)
        tcp_pose   = np.array(self._rtde_r.getActualTCPPose(), dtype=np.float64)
        raw_bits   = self._rtde_r.getActualDigitalOutputBits()
        gripper_closed = float(bool((raw_bits >> GRIPPER_BIT) & 1))

        frame_oh = self._cam_oh.read()
        frame_wr = self._cam_wr.read()

        return {
            "joint_pos":      joint_pos,
            "tcp_pose":       tcp_pose,
            "gripper_closed": gripper_closed,
            "img_overhead":   frame_oh,
            "img_wrist":      frame_wr,
            "timestamp":      time.time(),
        }

    # ------------------------------------------------------------------
    # Episode buffer management
    # ------------------------------------------------------------------

    def _clear_buffers(self) -> None:
        self._buf_joint_pos.clear()
        self._buf_tcp_pose.clear()
        self._buf_gripper.clear()
        self._buf_img_overhead.clear()
        self._buf_img_wrist.clear()
        self._buf_timestamp.clear()

    def _append_obs(self, obs: dict) -> None:
        self._buf_joint_pos.append(obs["joint_pos"])
        self._buf_tcp_pose.append(obs["tcp_pose"])
        self._buf_gripper.append(obs["gripper_closed"])
        self._buf_img_overhead.append(obs["img_overhead"])
        self._buf_img_wrist.append(obs["img_wrist"])
        self._buf_timestamp.append(obs["timestamp"])

    # ------------------------------------------------------------------
    # Recording loop
    # ------------------------------------------------------------------

    def record_episode(self, episode_idx: int) -> int:
        """
        Record indefinitely at TARGET_FPS until interrupted.
        Returns number of frames captured.
        """
        self._clear_buffers()
        step = 0
        print(f"\n{'─'*70}")
        print(f"  Recording episode {episode_idx:03d}  |  {TARGET_FPS} Hz  |  Ctrl+C to stop & save")
        print(f"{'─'*70}")
        print(f"{'Step':<6} | {'Timestamp':<14} | {'J1..J3 (rad)':<28} | {'TCP X,Y,Z (m)':<24} | Grip")
        print(f"{'─'*70}")

        # FPS tracking
        fps_t0      = time.perf_counter()
        fps_count   = 0

        while True:
            loop_start = time.perf_counter()

            obs = self._get_observation()
            self._append_obs(obs)

            # Terminal display
            j = obs["joint_pos"]
            p = obs["tcp_pose"]
            g = "CLOSED" if obs["gripper_closed"] else "OPEN  "
            joints_str = f"{j[0]:.2f}, {j[1]:.2f}, {j[2]:.2f}..."
            tcp_str    = f"{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}"
            print(f"{step:<6d} | {obs['timestamp']:<14.3f} | [{joints_str}] | [{tcp_str}] | {g}")

            step += 1
            fps_count += 1

            # Print FPS every second
            now = time.perf_counter()
            if now - fps_t0 >= 5.0:
                actual_fps = fps_count / (now - fps_t0)
                print(f"  ↳ Actual FPS: {actual_fps:.2f} Hz  (target {TARGET_FPS} Hz)")
                fps_t0, fps_count = now, 0

            # Precision sleep to hit target frequency
            elapsed      = time.perf_counter() - loop_start
            sleep_time   = max(0.0, SAMPLE_INTERVAL - elapsed)
            time.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Save to HDF5
    # ------------------------------------------------------------------

    def save_episode(self, episode_idx: int) -> str:
        """Write buffered episode data to an HDF5 file. Returns the path."""
        n_frames = len(self._buf_timestamp)
        if n_frames == 0:
            print("[WARN] No frames to save.")
            return ""

        ep_dir  = os.path.join(OUTPUT_DIR, f"episode_{episode_idx:03d}")
        os.makedirs(ep_dir, exist_ok=True)
        out_path = os.path.join(ep_dir, "data.hdf5")

        print(f"\n[SAVE] Writing {n_frames} frames → {out_path} ...")
        t_save = time.perf_counter()

        with h5py.File(out_path, "w") as f:
            f.attrs["fps"]         = TARGET_FPS
            f.attrs["robot_ip"]    = ROBOT_IP
            f.attrs["recorded_at"] = datetime.datetime.now().isoformat()
            f.attrs["n_frames"]    = n_frames

            obs_grp = f.create_group("observation")
            obs_grp.create_dataset("joint_pos",      data=np.stack(self._buf_joint_pos),    compression="lzf")
            obs_grp.create_dataset("tcp_pose",       data=np.stack(self._buf_tcp_pose),     compression="lzf")
            obs_grp.create_dataset("gripper_closed", data=np.array(self._buf_gripper),      compression="lzf")

            img_grp = obs_grp.create_group("images")
            img_grp.create_dataset(
                "overhead",
                data=np.stack(self._buf_img_overhead),
                compression="lzf",
                chunks=(1, CAM_HEIGHT, CAM_WIDTH, 3),
            )
            img_grp.create_dataset(
                "wrist",
                data=np.stack(self._buf_img_wrist),
                compression="lzf",
                chunks=(1, CAM_HEIGHT, CAM_WIDTH, 3),
            )

            f.create_dataset("timestamp", data=np.array(self._buf_timestamp), compression="lzf")

        dt = time.perf_counter() - t_save
        size_mb = os.path.getsize(out_path) / 1e6
        print(f"[SAVE] Done! {size_mb:.1f} MB  in {dt:.2f}s  →  {out_path}")
        return out_path

    # ------------------------------------------------------------------
    # Next available episode index
    # ------------------------------------------------------------------

    def _next_episode_idx(self) -> int:
        if not os.path.isdir(OUTPUT_DIR):
            return 0
        existing = [
            d for d in os.listdir(OUTPUT_DIR)
            if d.startswith("episode_") and os.path.isdir(os.path.join(OUTPUT_DIR, d))
        ]
        if not existing:
            return 0
        indices = []
        for d in existing:
            try:
                indices.append(int(d.split("_")[1]))
            except (IndexError, ValueError):
                pass
        return max(indices) + 1 if indices else 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    recorder = PassiveUR5eRecorder()

    # Graceful Ctrl+C handler — set a flag instead of raising immediately
    stop_requested = [False]

    def _sigint_handler(sig, frame):
        if not stop_requested[0]:
            print("\n\n⚠️  Ctrl+C detected — finishing current frame and saving episode...")
            stop_requested[0] = True
        else:
            print("\n⚠️  Forced exit.")
            sys.exit(1)

    signal.signal(signal.SIGINT, _sigint_handler)

    print("=" * 70)
    print("  UR5e Passive Data Collection Script  (ur5e_new.py)")
    print(f"  Robot IP  : {ROBOT_IP}")
    print(f"  Cameras   : {CAM_OVERHEAD_DEV} (overhead)  |  {CAM_WRIST_DEV} (wrist)")
    print(f"  FPS target: {TARGET_FPS} Hz")
    print(f"  Output dir: {OUTPUT_DIR}")
    print("=" * 70)

    try:
        recorder.connect()
    except Exception as e:
        print(f"\n❌  Connection failed: {e}")
        sys.exit(1)

    episode_idx = recorder._next_episode_idx()
    print(f"[INFO] Starting with episode index: {episode_idx:03d}")

    try:
        # Monkey-patch the loop to check our stop flag
        original_record = recorder.record_episode.__func__

        def _patched_record(self_r, ep_idx):
            self_r._clear_buffers()
            step = 0
            print(f"\n{'─'*70}")
            print(f"  Recording episode {ep_idx:03d}  |  {TARGET_FPS} Hz  |  Ctrl+C to stop & save")
            print(f"{'─'*70}")
            print(f"{'Step':<6} | {'Timestamp':<14} | {'J1..J3 (rad)':<28} | {'TCP X,Y,Z (m)':<24} | Grip")
            print(f"{'─'*70}")

            fps_t0, fps_count = time.perf_counter(), 0

            while not stop_requested[0]:
                loop_start = time.perf_counter()

                obs = self_r._get_observation()
                self_r._append_obs(obs)

                j = obs["joint_pos"]
                p = obs["tcp_pose"]
                g = "CLOSED" if obs["gripper_closed"] else "OPEN  "
                joints_str = f"{j[0]:.2f}, {j[1]:.2f}, {j[2]:.2f}..."
                tcp_str    = f"{p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f}"
                print(f"{step:<6d} | {obs['timestamp']:<14.3f} | [{joints_str}] | [{tcp_str}] | {g}")

                step += 1
                fps_count += 1

                now = time.perf_counter()
                if now - fps_t0 >= 5.0:
                    actual_fps = fps_count / (now - fps_t0)
                    print(f"  ↳ Actual FPS: {actual_fps:.2f} Hz  (target {TARGET_FPS} Hz)")
                    fps_t0, fps_count = now, 0

                elapsed    = time.perf_counter() - loop_start
                sleep_time = max(0.0, SAMPLE_INTERVAL - elapsed)
                time.sleep(sleep_time)

            print(f"\n[INFO] Loop ended after {step} frames.")

        # Use the patched version
        import types
        recorder.record_episode = types.MethodType(_patched_record, recorder)
        recorder.record_episode(episode_idx)

    except Exception as e:
        print(f"\n❌  Recording error: {e}")

    finally:
        # Always attempt to save whatever was buffered
        if recorder._buf_timestamp:
            out = recorder.save_episode(episode_idx)
            if out:
                print(f"\n✅  Episode {episode_idx:03d} saved to: {out}")
                print(f"    Frames : {len(recorder._buf_timestamp)}")
                print(f"    Duration: {len(recorder._buf_timestamp) / TARGET_FPS:.1f}s  @ {TARGET_FPS} Hz")
        else:
            print("[INFO] No data recorded — nothing to save.")

        recorder.disconnect()
        print("\n👋  Session ended cleanly.")


if __name__ == "__main__":
    main()
