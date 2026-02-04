#!/usr/bin/env python3
"""
Data recording script for xArm7 pushing block task
Usage:
    cd /home/sebin/lerobot/experiments/pushing_block
    python record_dataset.py
"""

import sys
import os

# Add custom robot to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from custom_robot import XArm7Config
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot_teleoperator_teleop.config_teleop import TeleopConfig
from lerobot.scripts.lerobot_record import make_configuration, record

def main():
    # Robot configuration
    robot_config = XArm7Config(
        ip="192.168.1.218",
        use_effort=False,
        use_velocity=False,
        use_acceleration=False,
        cameras={
            "realsense": OpenCVCameraConfig(
                index_or_path="/dev/video2",
                fps=30,
                width=640,
                height=480,
            )
        }
    )

    # Teleop configuration
    teleop_config = TeleopConfig(
        port="4443",
        host="0.0.0.0",
        use_gripper=False,
    )

    # Dataset configuration
    from lerobot.configs.record import DatasetConfig
    dataset_config = DatasetConfig(
        repo_id="sebin/xarm7_pushing_block",
        num_episodes=50,
        single_task="Push block to target",
    )

    # Run recording
    print("="*60)
    print("xArm7 Pushing Block Data Recording")
    print("="*60)
    print(f"Robot IP: {robot_config.ip}")
    print(f"Camera: {robot_config.cameras['realsense'].index_or_path}")
    print(f"Teleop port: {teleop_config.port}")
    print(f"Dataset: {dataset_config.repo_id}")
    print(f"Episodes to record: {dataset_config.num_episodes}")
    print("="*60)
    print("\nMake sure:")
    print("1. xArm7 is powered on and connected")
    print("2. RealSense camera is connected")
    print("3. Teleop app is running on your phone")
    print("\nPress Enter to start recording...")
    input()

    # Import record function and run
    from lerobot.scripts.lerobot_record import record_cli

    # Create config object
    from lerobot.configs.record import RecordPipelineConfig
    config = RecordPipelineConfig(
        robot=robot_config,
        teleop=teleop_config,
        dataset=dataset_config,
    )

    record(config)

if __name__ == "__main__":
    main()
