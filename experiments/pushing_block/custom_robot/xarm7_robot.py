"""
Custom xArm7 robot class for LeRobot
- 7-DoF arm (not 6-DoF like Lite6)
- No gripper
- Adapted from lerobot-robot-xarm package
"""

import logging
import time
from typing import Any
from dataclasses import dataclass, field

import numpy as np
import transforms3d as t3d
from xarm.wrapper import XArmAPI

from lerobot.cameras import CameraConfig, make_cameras_from_configs
from lerobot.utils.errors import DeviceNotConnectedError, DeviceAlreadyConnectedError
from lerobot.robots.robot import Robot
from lerobot.robots.config import RobotConfig


logger = logging.getLogger(__name__)


@RobotConfig.register_subclass("xarm7_custom")
@dataclass
class XArm7Config(RobotConfig):
    ip: str = "192.168.1.218"
    use_effort: bool = False
    use_velocity: bool = False
    use_acceleration: bool = False
    home_translation: list[float] = field(default_factory=lambda: [0.3, 0.0, 0.2])
    home_orientation_euler: list[float] = field(default_factory=lambda: [3.14, 0.0, 0.0])
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


class XArm7(Robot):
    config_class = XArm7Config
    name = "xarm7_custom"

    def __init__(self, config: XArm7Config):
        super().__init__(config)
        self.cameras = make_cameras_from_configs(config.cameras)

        self.config = config
        self._is_connected = False
        self._arm = None
        self._prev_observation = None

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        # Connect to the robot and set it to a servo mode
        self._arm = XArmAPI(self.config.ip, is_radian=True)
        self._arm.connect()
        self._arm.motion_enable(enable=True)
        self._arm.set_mode(1)  # Servo mode for smooth control
        self._arm.set_state(state=0)  # Sport state

        for cam in self.cameras.values():
            cam.connect()

        self._is_connected = True
        self.configure()
        logger.info(f"{self} connected.")

    @property
    def _motors_ft(self) -> dict[str, type]:
        # xArm7 has 7 joints
        motors = {f"joint{i}.pos": float for i in range(1, 8)}
        return motors

    @property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Execute joint positions
        if "joint1.pos" in action:
            joint_positions = []
            for i in range(1, 8):
                joint_pos = action[f"joint{i}.pos"]
                joint_positions.append(joint_pos)

            self._arm.set_servo_angle_j(joint_positions)

        return action

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Read joint positions from xarm
        _, (joint_angles, _, joint_efforts) = self._arm.get_joint_states()

        obs_dict = {}
        for i, angle in enumerate(joint_angles[:7]):  # First 7 angles are joints
            obs_dict[f"joint{i+1}.pos"] = angle
            if self.config.use_effort:
                obs_dict[f"joint{i+1}.effort"] = joint_efforts[i]

        # Calculate joint velocities
        if self.config.use_velocity:
            for i in range(1, 8):
                joint_name = f"joint{i}"
                if self._prev_observation is not None:
                    prev_angle = self._prev_observation[f"{joint_name}.pos"]
                    curr_angle = obs_dict[f"{joint_name}.pos"]
                    obs_dict[f"{joint_name}.vel"] = (
                        curr_angle - prev_angle
                    ) * 30.0  # Assuming 30Hz control frequency
                else:
                    obs_dict[f"{joint_name}.vel"] = 0.0

        # Calculate joint accelerations
        if self.config.use_acceleration:
            for i in range(1, 8):
                joint_name = f"joint{i}"
                if self._prev_observation is not None:
                    prev_vel = self._prev_observation[f"{joint_name}.vel"]
                    obs_dict[f"{joint_name}.acc"] = obs_dict[f"{joint_name}.vel"] - prev_vel
                else:
                    obs_dict[f"{joint_name}.acc"] = 0.0

        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.async_read()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        self._prev_observation = obs_dict
        return obs_dict

    def reset(self):
        pass

    def disconnect(self) -> None:
        if not self.is_connected:
            return

        if self._arm is not None:
            self._arm.disconnect()
            self._arm = None

        for cam in self.cameras.values():
            cam.disconnect()

        self._is_connected = False
        logger.info(f"{self} disconnected.")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        _, position = self._arm.get_position(is_radian=True)
        print(f"Initial position: xyz={position[:3]}, rpy={position[3:6]}")

    @property
    def is_calibrated(self) -> bool:
        return self.is_connected

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @is_connected.setter
    def is_connected(self, value: bool) -> None:
        self._is_connected = value

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @property
    def observation_features(self) -> dict[str, Any]:
        features = {**self._motors_ft, **self._cameras_ft}
        if self.config.use_effort:
            for i in range(1, 8):
                features[f"joint{i}.effort"] = float
        if self.config.use_velocity:
            for i in range(1, 8):
                features[f"joint{i}.vel"] = float
        if self.config.use_acceleration:
            for i in range(1, 8):
                features[f"joint{i}.acc"] = float
        return features

    @property
    def cameras(self):
        return self._cameras

    @cameras.setter
    def cameras(self, value):
        self._cameras = value

    @property
    def config(self):
        return self._config

    @config.setter
    def config(self, value):
        self._config = value
