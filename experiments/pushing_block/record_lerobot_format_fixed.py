#!/usr/bin/env python3
"""
Data Recording with LeRobot Format (FIXED)
Uses original teleoperation code (PushXYController) but saves in LeRobot format

[핵심 수정사항 - action/state 순서만 변경]
기존: action6 계산 + 로봇 이동 → state 읽기 → 저장 (action ≈ state 문제)
수정: state 읽기 → action6 계산 → 저장 → 로봇 이동 (action = 목표 위치)
"""

import os
import time
import threading
import numpy as np
import cv2
import pyrealsense2 as rs
import transforms3d as t3d
from datetime import datetime
from pathlib import Path

from teleop import Teleop
from xarm.wrapper import XArmAPI

# Add path for controller
import sys
sys.path.insert(0, '/home/sebin/2601_diffusion_policy_reproduce/data_collection')
from controllers.push_xy_controller_fixed import PushXYControllerFixed

# LeRobot imports
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import argparse

# =====================
# Parse arguments
# =====================
parser = argparse.ArgumentParser(description="Record dataset in LeRobot format")
parser.add_argument("--name", type=str, default=None, help="Dataset name suffix (e.g., '100-episodes-collect')")
parser.add_argument("--episodes", type=int, default=100, help="Number of episodes to collect (default: 50)")
args = parser.parse_args()

# =====================
# Config
# =====================
ROBOT_IP = "192.168.1.218"
W, H, FPS = 640, 480, 30  # 30 Hz for smooth teleoperation (downsample to 10 Hz during training)
DT = 1.0 / FPS  # 0.033 seconds per frame

# Dataset config
TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M')  # 분까지만
if args.name:
    # REPO_ID = f"pushing_block_{TIMESTAMP}_{args.name}"
    REPO_ID = f"pushT_{TIMESTAMP}_{args.name}"
else:
    # REPO_ID = f"pushing_block_{TIMESTAMP}"
    REPO_ID = f"pushT_{TIMESTAMP}"
NUM_EPISODES = args.episodes
ROOT_DIR = Path("/home/sebin/lerobot_datasets")
ROOT_DIR.mkdir(parents=True, exist_ok=True)  # Ensure parent directory exists
# LeRobotDataset will create a subdirectory with the repo name
DATASET_DIR = ROOT_DIR / REPO_ID.replace("/", "_")

# Raw data directory for debugging
RAW_DIR = DATASET_DIR / "raw_data"
RAW_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("🎬 LeRobot Format Recording (FIXED - Correct Action Labeling)")
print("=" * 60)
print(f"Dataset: {REPO_ID}")
print(f"Location: {DATASET_DIR}")
print()

# =====================
# Setup Robot
# =====================
arm = XArmAPI(ROBOT_IP, is_radian=True)
arm.connect()
arm.motion_enable(True)
arm.set_mode(1)  # Servo mode
arm.set_state(0)

controller = PushXYControllerFixed(arm)
controller.set_fixed_reference()

# =====================
# Setup Teleop
# =====================
_, p_init = arm.get_position(is_radian=True)
init_T = t3d.affines.compose(
    np.array(p_init[:3]) / 1000,
    t3d.euler.euler2mat(p_init[3], p_init[4], p_init[5], 'sxyz'),
    np.ones(3)
)

teleop = Teleop(natural_phone_orientation_euler=[0, 0, 0])
teleop.set_pose(init_T)
teleop.subscribe(controller.callback)
threading.Thread(target=teleop.run, daemon=True).start()

# =====================
# Setup Camera
# =====================
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
pipeline.start(config)

# =====================
# Create LeRobot Dataset
# =====================
# Define features
features = {
    # State features (observations) - Cartesian space
    "observation.state": {
        "dtype": "float32",
        "shape": (6,),  # x, y, z, rx, ry, rz (axis-angle)
        "names": ["x", "y", "z", "rx", "ry", "rz"]
    },
    "observation.images.realsense": {
        "dtype": "video",
        "shape": (H, W, 3),
        "names": ["height", "width", "channel"]
    },
    # Action features - Cartesian space
    "action": {
        "dtype": "float32",
        "shape": (6,),  # x, y, z, rx, ry, rz (axis-angle)
        "names": ["x", "y", "z", "rx", "ry", "rz"]
    }
}

# Create dataset
# Important: root parameter should point to the dataset directory itself, not the parent
dataset = LeRobotDataset.create(
    repo_id=REPO_ID,
    fps=FPS,
    root=DATASET_DIR,
    robot_type="xarm7",
    features=features,
    image_writer_threads=4,
    use_videos=True
)

print(f"✅ Dataset created: {dataset.repo_id}")
print(f"📁 Location: {dataset.root}")
print(f"📁 Raw data: {RAW_DIR}")
print()
print("CONTROLS:")
print("  [C] - Start recording episode")
print("  [S] - Stop and save episode")
print("  [D] - Discard episode (버리고 다시)")
print("  [Q] - Quit")
print()

# =====================
# Recording Loop
# =====================
cv2.namedWindow("Recording", cv2.WINDOW_NORMAL)
recording = False
episode_index = 0
prev_joints = None

# Raw data buffer for current episode
raw_episode_data = {
    "joint_positions": [],
    "joint_velocities": [],
    "cartesian_poses": [],
    "actions": [],
    "timestamps": [],
    "images": []
}

try:
    while episode_index < NUM_EPISODES:
        start_t = time.time()

        # Get camera frame
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue
        img_bgr = np.asanyarray(color_frame.get_data())
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)  # Convert to RGB for LeRobot

        # ============================================
        # [수정됨] 올바른 순서로 데이터 수집
        # 1. 현재 로봇 상태 먼저 읽기 (action 실행 전)
        # 2. Teleop에서 action 가져오기 (로봇 이동 안함)
        # 3. 저장
        # 4. 로봇 이동
        # ============================================

        # 1. 현재 로봇 상태 먼저 읽기 (action 실행 전)
        _, cur_q = arm.get_servo_angle(is_radian=True)
        _, cart_pose = arm.get_position_aa(is_radian=True)  # axis-angle format

        # 2. Teleop에서 action (목표 위치) 가져오기 (로봇 이동 안함)
        action6, active = controller.get_action()

        # Calculate velocities
        if prev_joints is not None:
            velocities = (np.array(cur_q[:7]) - np.array(prev_joints)) * FPS
        else:
            velocities = np.zeros(7)
        prev_joints = cur_q[:7]

        # Display (use BGR for OpenCV window)
        # 디버그: active 상태 표시
        status = "MOVE" if active else "IDLE"
        cv2.putText(img_bgr, f"[{status}]", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0) if active else (0, 0, 255), 2)
        cv2.imshow("Recording", img_bgr)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('c') and not recording:
            print(f"🔴 Recording Episode {episode_index}...")
            recording = True
            # Reset raw data buffer
            raw_episode_data = {
                "joint_positions": [],
                "joint_velocities": [],
                "cartesian_poses": [],
                "actions": [],
                "timestamps": [],
                "images": []
            }

        elif key == ord('s') and recording:
            print(f"✅ Saving Episode {episode_index}...")

            # Save LeRobot format
            dataset.save_episode()

            # IMPORTANT: Wait for background image writing threads to finish
            # before clearing the buffer
            time.sleep(1.0)  # Give time for images to be written

            dataset.clear_episode_buffer()

            # Save raw data - CSV file (easy to open in Excel/text editor)
            csv_file = RAW_DIR / f"episode_{episode_index:06d}.csv"
            import csv
            with open(csv_file, 'w', newline='') as f:
                writer = csv.writer(f)
                # Write header
                header = ['frame', 'timestamp',
                         'q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7',  # joint positions (rad)
                         'dq1', 'dq2', 'dq3', 'dq4', 'dq5', 'dq6', 'dq7',  # joint velocities (rad/s)
                         'eef_x', 'eef_y', 'eef_z', 'eef_rx', 'eef_ry', 'eef_rz',  # cartesian pose (mm, rad) - axis-angle
                         'action_x', 'action_y', 'action_z', 'action_rx', 'action_ry', 'action_rz']  # controller output
                writer.writerow(header)

                # Write data
                for i in range(len(raw_episode_data["timestamps"])):
                    row = [
                        i,  # frame index
                        raw_episode_data["timestamps"][i],
                        *raw_episode_data["joint_positions"][i],
                        *raw_episode_data["joint_velocities"][i],
                        *raw_episode_data["cartesian_poses"][i],  # eef_x, eef_y, eef_z, eef_rx, eef_ry, eef_rz
                        *raw_episode_data["actions"][i]  # action_x, action_y, action_z, action_rx, action_ry, action_rz
                    ]
                    writer.writerow(row)

            # Save raw data - video (MP4)
            video_file = RAW_DIR / f"episode_{episode_index:06d}_video.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            video_writer = cv2.VideoWriter(str(video_file), fourcc, FPS, (W, H))
            for img in raw_episode_data["images"]:
                video_writer.write(img)
            video_writer.release()

            print(f"   💾 Raw data saved: {csv_file}")
            print(f"   🎬 Raw video saved: {video_file}")

            recording = False
            episode_index += 1

            print(f"   🏠 Moving to home position...")
            # Reset robot to home position using go_home API
            arm.set_mode(0)  # Position mode (required for move_gohome)
            arm.set_state(0)
            time.sleep(0.2)

            # Move to home and wait for completion
            arm.move_gohome(wait=True, speed=100)
            time.sleep(1.0)  # Extra wait to ensure movement is fully complete

            # Get home pose for teleop sync
            _, home_pose = arm.get_position(is_radian=True)
            home_T = t3d.affines.compose(
                np.array(home_pose[:3]) / 1000,
                t3d.euler.euler2mat(home_pose[3], home_pose[4], home_pose[5], 'sxyz'),
                np.ones(3)
            )

            # Switch back to servo mode for next episode
            arm.set_mode(1)  # Servo mode
            arm.set_state(0)
            time.sleep(1.0)  # Extra wait for mode switch to complete

            print(f"   🔧 Mode switched to servo mode (mode=1)")

            # Re-sync teleop to home position
            teleop.set_pose(home_T)
            controller.set_fixed_reference()  # Reset fixed Z and RPY to home position
            prev_joints = None
            print(f"   ✅ Ready for next episode")

        elif key == ord('d') and recording:
            print(f"🗑️  Discarding Episode {episode_index}...")

            # Clear LeRobot buffer (no save)
            dataset.clear_episode_buffer()

            # Reset raw data buffer
            raw_episode_data = {
                "joint_positions": [],
                "joint_velocities": [],
                "cartesian_poses": [],
                "actions": [],
                "timestamps": [],
                "images": []
            }

            recording = False

            # Move to home position (same as save, but without saving)
            print(f"   🏠 Moving to home position...")
            arm.set_mode(0)
            arm.set_state(0)
            time.sleep(0.2)

            arm.move_gohome(wait=True, speed=100)
            time.sleep(1.0)

            _, home_pose = arm.get_position(is_radian=True)
            home_T = t3d.affines.compose(
                np.array(home_pose[:3]) / 1000,
                t3d.euler.euler2mat(home_pose[3], home_pose[4], home_pose[5], 'sxyz'),
                np.ones(3)
            )

            arm.set_mode(1)
            arm.set_state(0)
            time.sleep(1.0)

            teleop.set_pose(home_T)
            controller.set_fixed_reference()
            prev_joints = None
            print(f"   ✅ Ready to retry (episode {episode_index})")

        elif key == ord('q'):
            break

        # 3. Save frame if recording (action 실행 전에!)
        if recording:
            # Build observation - Cartesian space (x, y, z, rx, ry, rz)
            observation = {
                "observation.state": np.array(cart_pose[:6], dtype=np.float32),  # x, y, z, rx, ry, rz
                "observation.images.realsense": img_rgb,  # RGB for LeRobot
            }

            # Build action - Cartesian space (x, y, z, rx, ry, rz from controller)
            # action6 is [x, y, z, roll, pitch, yaw] from PushXYController
            action = {
                "action": np.array(action6[:6] if action6 is not None else cart_pose[:6], dtype=np.float32)
            }

            # Add frame to LeRobot dataset
            dataset.add_frame({**observation, **action, "task": "Push block to target"})

            # Add frame to raw data buffer
            raw_episode_data["joint_positions"].append(cur_q[:7])
            raw_episode_data["joint_velocities"].append(velocities)
            raw_episode_data["cartesian_poses"].append(cart_pose[:6])
            raw_episode_data["actions"].append(action6 if action6 is not None else [0]*6)
            raw_episode_data["timestamps"].append(time.time())
            raw_episode_data["images"].append(img_bgr.copy())  # Store BGR for raw data (correct colors)

        # 4. 로봇에 action 명령 전송 (저장 후에!)
        # 트리거를 눌러야만 로봇이 움직임
        if active and action6 is not None:
            arm.set_servo_cartesian(action6, is_radian=True)

        # Maintain FPS
        elapsed = time.time() - start_t
        time.sleep(max(0, DT - elapsed))

except KeyboardInterrupt:
    print("\n⚠️  Interrupted by user")

finally:
    # Finalize dataset (important: write all metadata to disk)
    print("\n📝 Finalizing dataset...")
    dataset.finalize()

    # Cleanup
    pipeline.stop()
    arm.disconnect()
    cv2.destroyAllWindows()

    print()
    print("=" * 60)
    print("✅ Recording Complete")
    print("=" * 60)
    print(f"Episodes recorded: {episode_index}")
    print(f"Dataset: {REPO_ID}")
    print(f"Location: {DATASET_DIR}")
    print()
    print("Next steps:")
    print(f"  # Verify data")
    print(f"  python verify_dataset.py --dataset {DATASET_DIR}")
    print()
    print(f"  # Visualize")
    print(f"  lerobot-dataset-viz --repo-id {REPO_ID}")
    print()
    print(f"  # Train")
    print(f"  lerobot-train --policy=diffusion --dataset.repo_id={REPO_ID}")
