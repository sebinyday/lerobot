#!/usr/bin/env python3
"""
Dataset replay script - 데이터셋의 action을 그대로 실행
텔레옵으로 수집한 데이터가 잘 재현되는지 확인용

Usage:
    python replay_dataset.py --episode 0
    python replay_dataset.py --episode 5 --dry-run
"""

import sys
import os
import time
import argparse
import logging

sys.path.insert(0, "/home/sebin/lerobot/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import cv2
import pyrealsense2 as rs
from pathlib import Path

from custom_robot import XArm7, XArm7Config
from lerobot.datasets.lerobot_dataset import LeRobotDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 기본 설정
DEFAULT_DATASET_PATH = Path("/home/sebin/lerobot_datasets/pushing_block_20260127_1644_182-episodes")
FPS = 30


def parse_args():
    parser = argparse.ArgumentParser(description="Replay dataset episode")
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Path to dataset"
    )
    parser.add_argument(
        "--episode", "-e",
        type=int,
        default=0,
        help="Episode index to replay"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test mode: robot won't move"
    )
    return parser.parse_args()


def create_robot():
    robot_config = XArm7Config(
        ip="192.168.1.218",
        use_effort=False,
        use_velocity=False,
        use_acceleration=False,
        cameras={}
    )
    return XArm7(robot_config)


def create_realsense_pipeline():
    """RealSense 카메라 파이프라인 생성"""
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    return pipeline


def get_realsense_image(pipeline):
    """RealSense에서 이미지 획득 (BGR로 반환)"""
    frames = pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()
    if not color_frame:
        return None
    return np.asanyarray(color_frame.get_data())


def main():
    args = parse_args()

    dataset_path = Path(args.dataset)
    episode_idx = args.episode
    dry_run = args.dry_run

    print("=" * 60)
    print("Dataset Replay")
    print("=" * 60)
    print(f"  dataset = {dataset_path}")
    print(f"  episode = {episode_idx}")
    print(f"  dry_run = {dry_run}")
    if dry_run:
        print("  [TEST MODE] Robot won't move")
    else:
        print("  [LIVE MODE] Robot will move!")
    print("=" * 60 + "\n")

    # 데이터셋 로드
    logger.info("Loading dataset...")
    dataset = LeRobotDataset(
        repo_id="sebin/placeholder",  # local이라 무시됨
        root=dataset_path,
    )

    # 에피소드 정보
    num_episodes = dataset.num_episodes
    logger.info(f"Total episodes: {num_episodes}")

    if episode_idx >= num_episodes:
        logger.error(f"Episode {episode_idx} not found (max: {num_episodes - 1})")
        return

    # 해당 에피소드의 frame들 필터링 (episode_index 컬럼 직접 접근)
    logger.info("Loading episode indices...")
    all_episode_indices = dataset.hf_dataset['episode_index']
    # tensor를 numpy로 변환
    if hasattr(all_episode_indices[0], 'item'):
        all_episode_indices = np.array([x.item() for x in all_episode_indices])
    else:
        all_episode_indices = np.array(all_episode_indices)

    frame_indices = np.where(all_episode_indices == episode_idx)[0]
    episode_length = len(frame_indices)

    logger.info(f"Episode {episode_idx}: {episode_length} frames")

    # 모든 action 미리 로드
    logger.info("Loading actions...")
    actions = []
    states = []
    for i in frame_indices:
        frame = dataset.hf_dataset[int(i)]
        actions.append(frame["action"].numpy())
        states.append(frame["observation.state"].numpy())

    actions = np.array(actions)
    states = np.array(states)

    logger.info(f"Loaded {len(actions)} actions")
    logger.info(f"First state: {states[0]}")
    logger.info(f"First action: {actions[0]}")

    # 출력 파일명: replay_데이터셋폴더명_에피소드번호.webm
    dataset_name = dataset_path.name
    video_path = dataset_path / f"replay_{dataset_name}_ep{episode_idx:03d}.webm"
    logger.info(f"Video will be saved to: {video_path}")

    # 로봇 연결
    robot = create_robot()

    # RealSense 카메라 초기화
    rs_pipeline = create_realsense_pipeline()
    logger.info("RealSense camera initialized")

    # 비디오 writer 생성
    fourcc = cv2.VideoWriter_fourcc(*"VP90")
    video_writer = cv2.VideoWriter(str(video_path), fourcc, FPS, (640, 480))

    try:
        logger.info("Connecting to robot...")
        robot.connect()
        logger.info("Robot connected!")

        input("\nPress Enter to start replay...")

        # Replay 실행
        logger.info("\nStarting replay...")
        start_time = time.perf_counter()

        for step, action in enumerate(actions):
            loop_start = time.perf_counter()

            # 카메라 이미지 획득 및 저장
            img_bgr = get_realsense_image(rs_pipeline)
            if img_bgr is not None:
                video_writer.write(img_bgr)

            if step % 30 == 0:
                logger.info(f"Step {step}/{len(actions)}: action = {action[:3]}")

            if not dry_run:
                action_cartesian = [
                    float(action[0]),
                    float(action[1]),
                    float(action[2]),
                    float(action[3]),
                    float(action[4]),
                    float(action[5]),
                ]
                robot._arm.set_servo_cartesian(action_cartesian, is_radian=True)

            # FPS 유지
            elapsed = time.perf_counter() - loop_start
            sleep_time = max(1.0 / FPS - elapsed, 0)
            time.sleep(sleep_time)

        total_time = time.perf_counter() - start_time
        logger.info(f"\nReplay complete: {len(actions)} steps in {total_time:.1f}s")
        logger.info(f"Average FPS: {len(actions) / total_time:.1f}")

    except KeyboardInterrupt:
        logger.info("\nReplay interrupted by user")
    finally:
        logger.info("Disconnecting robot...")
        robot.disconnect()
        rs_pipeline.stop()
        video_writer.release()
        logger.info(f"Video saved: {video_path}")
        logger.info("Done!")


if __name__ == "__main__":
    main()
