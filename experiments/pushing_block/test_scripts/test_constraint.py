#!/usr/bin/env python3
"""
Test workspace constraints in LeRobot recording
"""

import time
import numpy as np
import transforms3d as t3d
from xarm.wrapper import XArmAPI

# Connect to robot
ROBOT_IP = "192.168.1.218"
arm = XArmAPI(ROBOT_IP, is_radian=True)
arm.connect()
arm.motion_enable(enable=True)
arm.set_mode(1)
arm.set_state(0)

# Get initial pose
_, p_init = arm.get_position(is_radian=True)
print(f"Initial pose: X={p_init[0]:.1f}, Y={p_init[1]:.1f}, Z={p_init[2]:.1f}")
print(f"Initial RPY: R={p_init[3]:.3f}, P={p_init[4]:.3f}, Y={p_init[5]:.3f}")
print()

# Fixed Z and RPY
fixed_z = p_init[2]
fixed_rpy = p_init[3:6]

print("Testing X,Y only control...")
print("Moving X +50mm, Y +50mm (Z and RPY should stay fixed)")
print()

# Test movement
target_pose = [
    p_init[0] + 50,  # X + 50mm
    p_init[1] + 50,  # Y + 50mm
    fixed_z,         # Z fixed
    fixed_rpy[0],    # Roll fixed
    fixed_rpy[1],    # Pitch fixed
    fixed_rpy[2],    # Yaw fixed
]

arm.set_servo_cartesian(target_pose, is_radian=True)
time.sleep(2)

# Check result
_, p_final = arm.get_position(is_radian=True)
print(f"Final pose: X={p_final[0]:.1f}, Y={p_final[1]:.1f}, Z={p_final[2]:.1f}")
print(f"Final RPY: R={p_final[3]:.3f}, P={p_final[4]:.3f}, Y={p_final[5]:.3f}")
print()

# Check if Z and RPY stayed fixed
z_diff = abs(p_final[2] - fixed_z)
rpy_diff = np.linalg.norm(np.array(p_final[3:6]) - np.array(fixed_rpy))

print(f"Z difference: {z_diff:.3f} mm")
print(f"RPY difference: {rpy_diff:.6f} rad")

if z_diff < 1.0 and rpy_diff < 0.01:
    print("✅ Constraint working correctly!")
else:
    print("❌ Constraint NOT working!")

# Move back
arm.set_servo_cartesian(p_init[:6], is_radian=True)
time.sleep(1)

arm.disconnect()
