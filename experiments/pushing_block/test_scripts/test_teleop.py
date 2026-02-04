#!/usr/bin/env python3
"""
Test VR Teleop + xArm7 Control
Shows the URL to connect to and tests real-time robot control
"""

import time
import threading
import socket
import numpy as np
import transforms3d as t3d
from teleop import Teleop
from xarm.wrapper import XArmAPI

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

# Global state
latest_pose = None
is_moving = False
pose_lock = threading.Lock()

def teleop_callback(pose, message):
    """Callback when teleop sends pose updates"""
    global latest_pose, is_moving
    with pose_lock:
        latest_pose = pose
        is_moving = message.get("move", False)

print("="*60)
print("🎮 VR Teleop + xArm7 Control Test")
print("="*60)
print()

# Connect to xArm7
ROBOT_IP = "192.168.1.218"
print(f"Connecting to xArm7 at {ROBOT_IP}...")
arm = XArmAPI(ROBOT_IP, is_radian=True)
arm.connect()
arm.motion_enable(enable=True)
arm.set_mode(1)  # Servo mode
arm.set_state(0)
print("✅ xArm7 connected")
print()

# Get initial pose for teleop synchronization
_, p_init = arm.get_position(is_radian=True)
init_T = t3d.affines.compose(
    np.array(p_init[:3]) / 1000,  # mm → m
    t3d.euler.euler2mat(p_init[3], p_init[4], p_init[5], 'sxyz'),
    np.ones(3)
)
print(f"Initial robot pose: xyz={p_init[:3]}, rpy={p_init[3:6]}")
print()

# Fixed Z and RPY for X,Y only control (like PushXYController)
fixed_z = p_init[2]  # mm
fixed_rpy = p_init[3:6]  # rad
print(f"Fixed Z = {fixed_z:.1f} mm")
print(f"Fixed RPY = {fixed_rpy}")
print()

# Start teleop server
HOST = "0.0.0.0"
PORT = 4443

print("Starting teleop server...")
teleop = Teleop(natural_phone_orientation_euler=[0, 0, 0])
teleop.set_pose(init_T)
teleop.subscribe(teleop_callback)
threading.Thread(target=teleop.run, daemon=True).start()

print()
print("="*60)
print("📱 CONNECT YOUR VR/PHONE APP")
print("="*60)
local_ip = get_local_ip()
print(f"Open this URL on your phone/VR:")
print()
print(f"    https://{local_ip}:{PORT}")
print()
print("="*60)
print()
print("Instructions:")
print("1. Open the URL on your phone/VR")
print("2. Press the TRIGGER/MOVE button")
print("3. Move your phone/VR controller")
print("4. Robot should follow X,Y motion (Z and rotation fixed)")
print()
print("Press Ctrl+C to stop")
print()

# Control loop (30 Hz)
DT = 1.0 / 30
try:
    while True:
        start_t = time.time()

        with pose_lock:
            target_mat = latest_pose
            active = is_moving

        if target_mat is not None and active:
            # Extract X, Y from teleop pose (meters → mm)
            x = target_mat[0, 3] * 1000
            y = target_mat[1, 3] * 1000

            # Clip to workspace (like PushXYController)
            x = np.clip(x, 200, 600)
            y = np.clip(y, -400, 400)

            # Build 6D action with fixed Z and RPY
            action6 = [x, y, fixed_z, *fixed_rpy]

            # Send to robot
            arm.set_servo_cartesian(action6, is_radian=True)

            print(f"Moving: X={x:.1f}, Y={y:.1f}, Z={fixed_z:.1f} (fixed)", end='\r')
        else:
            print("Waiting for teleop input...                    ", end='\r')

        # Sleep to maintain 30 Hz
        elapsed = time.time() - start_t
        time.sleep(max(0, DT - elapsed))

except KeyboardInterrupt:
    print("\n\n✅ Test stopped")
    arm.disconnect()
    print("Robot disconnected")
