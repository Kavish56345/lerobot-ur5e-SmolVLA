#!/usr/bin/env python3
"""
Real-time UR5e Joint Reader (Read-Only RTDE)
Prints actual joint angles AND the controller's internal target angles.
Run this at any time alongside other scripts — purely passive, never sends commands.

Usage:
  python read_joints.py              # actual joints only
  python read_joints.py --targets    # also show target joints being tracked
  python read_joints.py --hz 20      # run at 20 Hz
"""
import time
import argparse

try:
    from rtde_receive import RTDEReceiveInterface
except ImportError:
    print("❌ ur_rtde not found. Install with: pip install ur_rtde")
    raise

ROBOT_IP   = "172.22.22.2"
JOINT_NAMES = ["Base", "Shoulder", "Elbow", "W1", "W2", "W3"]

def fmt(vals):
    return "  ".join(f"{v:+.4f}" for v in vals)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", action="store_true",
                        help="Also print target joint angles the controller is tracking")
    parser.add_argument("--hz", type=float, default=10.0,
                        help="Read frequency in Hz (default: 10)")
    args = parser.parse_args()

    print(f"🔗 Connecting (read-only) to UR5e at {ROBOT_IP} ...")
    rtde_r = RTDEReceiveInterface(ROBOT_IP)
    print("✅ Connected!  Press Ctrl+C to stop.\n")

    header = f"{'Time':>10} | {'Actual Q (rad)  Base  Shoulder  Elbow  W1  W2  W3':}"
    if args.targets:
        header += f"\n{'':>10} | {'Target Q (rad)  [what controller tracks — closest to cmd output]':}"
    print(header)
    print("-" * 80)

    interval = 1.0 / args.hz
    try:
        while True:
            t0 = time.perf_counter()
            ts = time.strftime("%H:%M:%S")

            actual_q = rtde_r.getActualQ()
            if actual_q is None:
                print(f"{ts:>10} | ⚠️  No data")
            else:
                print(f"{ts:>10} | Actual  [{fmt(actual_q)}]")

            if args.targets:
                target_q = rtde_r.getTargetQ()
                if target_q:
                    print(f"{'':>10} | Target  [{fmt(target_q)}]")

            elapsed = time.perf_counter() - t0
            time.sleep(max(0, interval - elapsed))

    except KeyboardInterrupt:
        print("\n👋 Stopped cleanly.")

if __name__ == "__main__":
    main()
