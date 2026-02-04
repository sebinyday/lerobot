#!/usr/bin/env python3
"""
Quick data recording script for testing
Records just 2 episodes to verify everything works
Uses lerobot-record command directly to avoid circular import issues
"""

import os
import sys
import subprocess
import socket
from datetime import datetime

def get_local_ip():
    """Get local IP address"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        ip = s.getsockname()[0]
    except Exception:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

print("="*60)
print("🎬 Quick Recording Test - xArm7 Pushing Block")
print("="*60)
print()

print("⚠️  Note: lerobot_robot_xarm is designed for Lite6 (6-DoF)")
print("   May have issues with xArm7 (7-DoF)")

print()
print("="*60)
print("⚠️  IMPORTANT CHECKLIST:")
print("="*60)
print("1. Is xArm7 powered on and at 192.168.1.218? ", end="")
input("[Press Enter]")

print("2. Is RealSense camera connected at /dev/video2? ", end="")
input("[Press Enter]")

print()
print("="*60)
print("📱 VR TELEOP CONNECTION")
print("="*60)
local_ip = get_local_ip()
print(f"Connect your VR/phone to:")
print()
print(f"    https://{local_ip}:4443")
print()
print("="*60)
print()
print("3. Is VR teleop app connected to the URL above? ", end="")
input("[Press Enter]")

print("4. Is the block placed in the workspace? ", end="")
input("[Press Enter]")

print()
print("="*60)
print("⚠️  ROBOT POSITION CHECK")
print("="*60)
print("Make sure the robot is at the desired starting position!")
print("(Run 'python base_pose.py' first if needed)")
print()
print("Is robot at correct position? ", end="")
input("[Press Enter]")

print()
print("="*60)
print("🎬 Starting recording...")
print("="*60)
print()
print("CONTROLS:")
print("  [Space]  Start/Stop recording")
print("  [Enter]  Save episode and move to next")
print("  [Esc]    Discard current episode")
print("  [Q]      Quit")
print()

# Build lerobot-record command
# Use record_config.yaml for full configuration including workspace constraints
script_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(script_dir, "record_config.yaml")

# Add timestamp to dataset name to avoid conflicts
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
dataset_name = f"sebin/xarm7_pushing_block_test_{timestamp}"

cmd = [
    "lerobot-record",
    "--config_path", config_path,
    f"--dataset.repo_id={dataset_name}",
]

print(f"Dataset will be saved as: {dataset_name}")
print()

print("Running command:")
print(" ".join(cmd))
print()

# Start recording
try:
    result = subprocess.run(cmd, check=True, capture_output=False, text=True)
    print()
    print("="*60)
    print("✅ Recording complete!")
    print("="*60)
    print()
    print("Next steps:")
    print("1. Check data: lerobot-dataset-viz --repo-id sebin/xarm7_pushing_block_test")
    print("2. If OK, record full dataset: bash record.sh")
    print()
except KeyboardInterrupt:
    print("\n\n⚠️  Recording interrupted by user")
except subprocess.CalledProcessError as e:
    print(f"\n\n❌ Error during recording: Command failed with exit code {e.returncode}")
    print("\nPlease check the error messages above for details.")
    sys.exit(1)
except Exception as e:
    print(f"\n\n❌ Error during recording: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
