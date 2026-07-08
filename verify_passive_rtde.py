#!/usr/bin/env python3
"""
Passive RTDE Verification Script
Tests concurrent, read-only connectivity to the UR5 arm alongside vla_arm_complete.py
"""

import time
import sys

try:
    # We strictly only import the receive interface to guarantee zero write/control attempts
    from rtde_receive import RTDEReceiveInterface
except ImportError:
    print("❌ Error: 'ur_rtde' package is not installed/compiled in this Python environment.")
    print("👉 If you are inside your Conda env, try installing it via pip: pip install ur_rtde")
    sys.path.append('/home/adminc/arm_src/src/') # Fallback to check if it's in your local workspace path
    try:
        from rtde_receive import RTDEReceiveInterface
        print("⚠️ Loaded rtde_receive by appending workspace path.")
    except ImportError:
        sys.exit(1)

# Must match your robot IP from vla_arm_complete.py
ROBOT_IP = "172.22.22.2"

def main():
    print(f"🔄 Attempting passive (Read-Only) connection to UR5 at: {ROBOT_IP}")
    print("⚠️ Make sure 'vla_arm_complete.py' is already running in your local terminal window.")
    print("-" * 70)

    try:
        # Initialize only the receiver.
        # The UR controller allows up to 3 concurrent read connections.
        rtde_r = RTDEReceiveInterface(ROBOT_IP)
        print("✅ Success! Established concurrent passive connection to the UR5 controller.")
        print("Streaming actual joint positions down below. Press Ctrl+C to terminate test.\n")
        
        # Table Header
        print(f"{'Local Time':<12} | {'Joint Positions (rad): [Base, Shoulder, Elbow, W1, W2, W3]':<50}")
        print("-" * 70)

        while True:
            # Fetch current joint coordinates
            actual_q = rtde_r.getActualQ()
            
            if actual_q is not None:
                # Format floats cleanly to 4 decimal places
                q_formatted = ", ".join([f"{q:.4f}" for q in actual_q])
                print(f"{time.time():.2f} | [{q_formatted}]")
            else:
                print("⚠️ Received empty data packet from UR5.")

            # Sample at 10Hz (0.1s interval) to prevent packet spamming
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n👋 Test terminated cleanly by user. Passive connection closed.")
    except Exception as e:
        print(f"\n❌ Connection Failed: {str(e)}")
        print("\nPossible causes:")
        print("1. The robot is completely unreachable (check physical ping to 172.22.22.2).")
        print("2. The UR5 native 3-client limit has already been completely exhausted by other network devices.")

if __name__ == '__main__':
    main()
