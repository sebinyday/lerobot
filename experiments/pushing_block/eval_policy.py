#!/usr/bin/env python3
"""
Policy evaluation script for xArm7 pushing block task
- 실제 로봇에서 학습된 policy 평가
- Rerun으로 실시간 시각화 + rrd 파일 저장
- DRY_RUN=True면 로봇 동작 없이 테스트

Usage:
    cd /home/sebin/lerobot/experiments/pushing_block
    python eval_policy.py
    python eval_policy.py --checkpoint /path/to/checkpoint
    python eval_policy.py --checkpoint /path/to/checkpoint --dry-run
"""

import sys
import os
import time
import logging
import argparse
from datetime import datetime

# 로컬 lerobot 사용
sys.path.insert(0, "/home/sebin/lerobot/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import cv2
import pyrealsense2 as rs
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving images

# 커스텀 로봇 import (등록됨)
from custom_robot import XArm7, XArm7Config

from lerobot.cameras.opencv import OpenCVCameraConfig  # 사용 안함, 호환성용
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.utils.control_utils import predict_action
from lerobot.utils.utils import get_safe_torch_device

# DDIM for faster inference (논문: DDIM 10 steps = 0.1s inference)
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

# Rerun for visualization
import rerun as rr

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================
# 기본 설정
# ============================================================
DEFAULT_CHECKPOINT_PATH = Path("/home/sebin/lerobot/experiments/pushing_block/outputs/0119_fixed_data/checkpoints/005000/pretrained_model")
DEFAULT_DATASET_PATH = Path("/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_20260119_202741")

# 평가 설정
FPS = 10
EPISODE_TIME_S = 600  # 에피소드당 시간 (초)
NUM_EPISODES = 1

# 녹화 설정
RECORD_EVAL = True  # True면 평가 과정을 녹화


def parse_args():
    parser = argparse.ArgumentParser(description="xArm7 Policy Evaluation")
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default=str(DEFAULT_CHECKPOINT_PATH),
        help="Path to checkpoint (pretrained_model directory)"
    )
    parser.add_argument(
        "--dataset", "-d",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Path to dataset"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test mode: robot won't move"
    )
    parser.add_argument(
        "--episodes", "-e",
        type=int,
        default=NUM_EPISODES,
        help="Number of episodes to run"
    )
    parser.add_argument(
        "--time", "-t",
        type=int,
        default=EPISODE_TIME_S,
        help="Episode duration in seconds"
    )
    return parser.parse_args()


def create_robot():
    """로봇 설정 및 생성 (카메라 없이 - RealSense 직접 사용)"""
    robot_config = XArm7Config(
        ip="192.168.1.218",
        use_effort=False,
        use_velocity=False,
        use_acceleration=False,
        cameras={}  # 카메라는 pyrealsense2로 직접 처리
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
    return np.asanyarray(color_frame.get_data())  # BGR


def load_policy(checkpoint_path: Path, dataset_path: Path):
    """Policy와 processor 로드"""
    logger.info(f"Loading policy from: {checkpoint_path}")

    # Config 로드
    config = PreTrainedConfig.from_pretrained(checkpoint_path)
    config.pretrained_path = checkpoint_path

    logger.info(f"Policy type: {config.type}")
    logger.info(f"Device: {config.device}")

    # Dataset metadata 로드
    ds_meta = LeRobotDatasetMetadata(
        repo_id="sebin/xarm7_pushing_block_20260118_233348",
        root=dataset_path,
    )

    # Policy 로드
    policy = make_policy(config, ds_meta=ds_meta)
    policy.eval()

    # ============================================================
    # DDIM으로 교체 (재학습 불필요, inference만 빠르게)
    # 논문: "DDIM with 100 training iterations and 10 inference
    #        iterations enables 0.1s inference latency"
    # ============================================================
    old_scheduler = policy.diffusion.noise_scheduler
    policy.diffusion.noise_scheduler = DDIMScheduler(
        num_train_timesteps=old_scheduler.config.num_train_timesteps,
        beta_start=old_scheduler.config.beta_start,
        beta_end=old_scheduler.config.beta_end,
        beta_schedule=old_scheduler.config.beta_schedule,
        clip_sample=old_scheduler.config.clip_sample,
        clip_sample_range=old_scheduler.config.clip_sample_range,
        prediction_type=old_scheduler.config.prediction_type,
    )
    policy.diffusion.num_inference_steps = 10  # 100 → 10 (10배 빠름)
    logger.info(f"Switched to DDIM with {policy.diffusion.num_inference_steps} inference steps (was DDPM 100)")

    # # ============================================================
    # # 기존 코드 (DDPM 100 steps - 느림)
    # # ============================================================
    # # 그대로 사용하면 DDPM 100 steps로 동작
    # pass

    # Preprocessor, Postprocessor 로드
    preprocessor, postprocessor = make_pre_post_processors(config, checkpoint_path)

    return policy, preprocessor, postprocessor, config, ds_meta


def build_observation_frame(img_bgr: np.ndarray, robot) -> dict:
    """로봇 observation을 policy 입력 형식으로 변환"""
    frame = {}

    # 이미지: BGR -> RGB 변환 (학습 데이터와 동일하게)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    frame["observation.images.realsense"] = img_rgb

    # Cartesian 좌표 읽기 (axis-angle 포맷)
    _, cart_pose = robot._arm.get_position_aa(is_radian=True)
    state = np.array(cart_pose[:6], dtype=np.float32)
    frame["observation.state"] = state

    return frame, img_bgr  # BGR도 반환 (비디오 저장용)


def log_to_rerun(step: int, obs_frame: dict, action: np.ndarray, state: np.ndarray):
    """Rerun에 데이터 로깅"""
    rr.set_time_sequence("step", step)

    # 이미지 로깅 (OpenCV 카메라는 이미 RGB로 반환)
    for key, value in obs_frame.items():
        if "images" in key:
            # 명시적으로 RGB 포맷 지정
            rr.log(f"camera/{key.split('.')[-1]}", rr.Image(value, color_model=rr.ColorModel.RGB))

    # State 로깅 (x, y, z, rx, ry, rz)
    rr.log("state/x", rr.Scalars([state[0]]))
    rr.log("state/y", rr.Scalars([state[1]]))
    rr.log("state/z", rr.Scalars([state[2]]))
    rr.log("state/rx", rr.Scalars([state[3]]))
    rr.log("state/ry", rr.Scalars([state[4]]))
    rr.log("state/rz", rr.Scalars([state[5]]))

    # Action 로깅
    rr.log("action/x", rr.Scalars([action[0]]))
    rr.log("action/y", rr.Scalars([action[1]]))
    rr.log("action/z", rr.Scalars([action[2]]))
    rr.log("action/rx", rr.Scalars([action[3]]))
    rr.log("action/ry", rr.Scalars([action[4]]))
    rr.log("action/rz", rr.Scalars([action[5]]))

    # State vs Action 비교 (x, y만)
    rr.log("position/state_xy", rr.Points2D([[state[0], state[1]]], colors=[[0, 255, 0]], radii=5))
    rr.log("position/action_xy", rr.Points2D([[action[0], action[1]]], colors=[[255, 0, 0]], radii=5))


def save_waypoint_plot(step: int, current_state: np.ndarray, waypoints_16: np.ndarray, save_dir: Path):
    """
    16개 waypoint를 시각화하여 이미지로 저장

    Args:
        step: 현재 step 번호
        current_state: 현재 로봇 위치 (6,) - x, y, z, rx, ry, rz
        waypoints_16: 16개 예측 waypoint (16, 6)
        save_dir: 이미지 저장 디렉토리
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # 고정 축 범위 설정
    ax.set_xlim(0, 600)
    ax.set_ylim(-300, 300)
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_title(f'Step {step}: 16 Predicted Waypoints')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # 현재 위치 (초록색 큰 점)
    ax.scatter(current_state[0], current_state[1], c='green', s=80, marker='o',
               label='Current', zorder=10, edgecolors='black', linewidths=1)

    # 16개 waypoint (파란색 → 빨간색 그라데이션)
    colors = plt.cm.coolwarm(np.linspace(0, 1, 16))
    for i, wp in enumerate(waypoints_16):
        ax.scatter(wp[0], wp[1], c=[colors[i]], s=20, marker='o', zorder=5)
        # 순서 번호 표시 (오프셋 추가해서 점과 겹치지 않게)
        ax.annotate(str(i), (wp[0] + 2, wp[1] + 2), fontsize=6, ha='left', va='bottom')

    # waypoint 연결선 (trajectory)
    ax.plot(waypoints_16[:, 0], waypoints_16[:, 1], 'b--', alpha=0.5, linewidth=1)

    # 현재 위치 → 첫 waypoint 연결
    ax.plot([current_state[0], waypoints_16[0, 0]],
            [current_state[1], waypoints_16[0, 1]], 'g--', alpha=0.5, linewidth=1)

    ax.legend(loc='upper right')

    # 저장
    save_path = save_dir / f"waypoints_step_{step:06d}.png"
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close(fig)

    return save_path


def save_full_trajectory_plot(states: np.ndarray, actions: np.ndarray, save_path: Path):
    """
    전체 episode trajectory를 시각화

    Args:
        states: 모든 state 기록 (N, 6)
        actions: 모든 action 기록 (N, 6)
        save_path: 저장 경로
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    # 고정 축 범위
    ax.set_xlim(0, 600)
    ax.set_ylim(-300, 300)
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_title(f'Full Trajectory ({len(states)} steps)')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # State trajectory (실제 로봇 위치) - 초록색
    ax.plot(states[:, 0], states[:, 1], 'g-', linewidth=1.5, alpha=0.7, label='State (actual)')
    ax.scatter(states[0, 0], states[0, 1], c='green', s=100, marker='o', zorder=10, edgecolors='black', label='Start')
    ax.scatter(states[-1, 0], states[-1, 1], c='green', s=100, marker='s', zorder=10, edgecolors='black', label='End')

    # Action trajectory (명령한 위치) - 빨간색
    ax.plot(actions[:, 0], actions[:, 1], 'r--', linewidth=1, alpha=0.5, label='Action (command)')

    ax.legend(loc='upper right')

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    return save_path


def eval_loop(robot, rs_pipeline, policy, preprocessor, postprocessor, config, dry_run: bool, episode_time: int, video_writer=None, waypoint_dir: Path = None, ds_meta=None):
    """평가 메인 루프"""

    device = get_safe_torch_device(config.device)
    task = "Push the block"

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    start_time = time.perf_counter()
    step = 0
    n_action_steps = policy.config.n_action_steps  # 8

    # 전체 trajectory 기록용
    all_states = []
    all_actions = []

    logger.info(f"\n{'='*60}")
    logger.info(f"Starting evaluation loop")
    logger.info(f"  dry_run = {dry_run}")
    logger.info(f"  n_action_steps = {n_action_steps}")
    logger.info(f"{'='*60}\n")

    try:
        while (time.perf_counter() - start_time) < episode_time:
            loop_start = time.perf_counter()

            # 1. RealSense에서 이미지 획득 (BGR)
            img_bgr = get_realsense_image(rs_pipeline)
            if img_bgr is None:
                continue

            # 2. Observation을 policy 입력 형식으로 변환
            obs_frame, _ = build_observation_frame(img_bgr, robot)

            # 디버그: 첫 프레임에서 이미지 정보 출력
            if step == 0:
                img = obs_frame.get("observation.images.realsense")
                if img is not None:
                    logger.info(f"Image shape: {img.shape}, dtype: {img.dtype}, min: {img.min()}, max: {img.max()}")

            # 3. Policy inference
            action = predict_action(
                observation=obs_frame,
                policy=policy,
                device=device,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                use_amp=config.use_amp,
                task=task,
                robot_type="xarm7_custom",
            )

            action_np = action.cpu().numpy().squeeze()
            state = obs_frame["observation.state"]

            # trajectory 기록
            all_states.append(state.copy())
            all_actions.append(action_np.copy())

            # 4. Rerun에 로깅
            log_to_rerun(step, obs_frame, action_np, state)

            # ============================================================
            # 8 step마다 16개 waypoint 시각화 (predict_action 이후, queue가 찼을 때)
            # step > 0 이고 step % n_action_steps == 0 일 때 (8, 16, 24, ...)
            # ============================================================
            """if waypoint_dir is not None and step > 0 and step % n_action_steps == 0:
                try:
                    with torch.inference_mode():
                        # policy._queues에서 직접 batch 생성 (이미 observation이 쌓여있음)
                        batch = {k: torch.stack(list(policy._queues[k]), dim=1) for k in policy._queues if len(policy._queues[k]) > 0}

                        # 16개 전체 waypoint 가져오기 (슬라이스 전)
                        global_cond = policy.diffusion._prepare_global_conditioning(batch)
                        actions_16_raw = policy.diffusion.conditional_sample(1, global_cond=global_cond)
                        # actions_16_raw shape: (1, 16, 6) - normalized [-1, 1] (MIN_MAX normalization)

                        # denormalize: MIN_MAX 방식 (config.normalization_mapping에 따름)
                        # normalize: x_norm = (x - min) / (max - min) * 2 - 1
                        # denormalize: x = (x_norm + 1) / 2 * (max - min) + min
                        action_min = torch.tensor(ds_meta.stats["action"]["min"], device=device, dtype=actions_16_raw.dtype)
                        action_max = torch.tensor(ds_meta.stats["action"]["max"], device=device, dtype=actions_16_raw.dtype)
                        actions_16_denorm = (actions_16_raw.squeeze(0) + 1) / 2 * (action_max - action_min) + action_min  # (16, 6)
                        waypoints_16 = actions_16_denorm.cpu().numpy()

                        # 현재 state
                        current_state = obs_frame["observation.state"]

                        # 시각화 저장
                        save_path = save_waypoint_plot(step, current_state, waypoints_16, waypoint_dir)
                        logger.info(f"Step {step}: Saved 16 waypoints to {save_path.name}")
                except Exception as e:
                    logger.warning(f"Step {step}: Failed to save waypoints: {e}")"""

            # 5. Action 출력
            if step % 10 == 0:
                logger.info(f"Step {step}: state  = {np.array2string(state, precision=2, suppress_small=True)}")
                logger.info(f"Step {step}: action = {np.array2string(action_np, precision=2, suppress_small=True)}")

            # 6. 로봇에 action 전송 (dry_run이면 스킵)
            if not dry_run:
                action_cartesian = [
                    float(action_np[0]),
                    float(action_np[1]),
                    float(action_np[2]),
                    float(action_np[3]),
                    float(action_np[4]),
                    float(action_np[5]),
                ]
                robot._arm.set_servo_cartesian(action_cartesian, is_radian=True)

            # 7. 비디오 저장 (BGR 그대로 저장)
            if video_writer is not None:
                video_writer.write(img_bgr)

            # 8. FPS 유지
            elapsed = time.perf_counter() - loop_start
            sleep_time = max(1.0 / FPS - elapsed, 0)
            time.sleep(sleep_time)

            step += 1

    except KeyboardInterrupt:
        logger.info("\nEvaluation interrupted by user")

    logger.info(f"\nEvaluation complete: {step} steps in {time.perf_counter() - start_time:.1f}s")

    # numpy array로 변환
    all_states = np.array(all_states) if all_states else None
    all_actions = np.array(all_actions) if all_actions else None

    return step, all_states, all_actions


def main():
    args = parse_args()

    checkpoint_path = Path(args.checkpoint)
    dataset_path = Path(args.dataset)
    dry_run = args.dry_run
    num_episodes = args.episodes
    episode_time = args.time

    # 출력 경로 설정
    ckpt_step = checkpoint_path.parent.name  # e.g., "005000"
    eval_output_dir = checkpoint_path.parent.parent.parent / "eval"
    eval_name = f"ckpt{ckpt_step}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print("="*60)
    print("xArm7 Policy Evaluation with Rerun")
    print("="*60)
    print(f"  checkpoint = {checkpoint_path}")
    print(f"  dataset = {dataset_path}")
    print(f"  dry_run = {dry_run}")
    print(f"  episodes = {num_episodes}")
    print(f"  time = {episode_time}s")
    print(f"  RECORD_EVAL = {RECORD_EVAL}")
    if dry_run:
        print("  [TEST MODE] Robot won't move")
    else:
        print("  [LIVE MODE] Robot will move!")

    # 출력 디렉토리 생성
    eval_dir = eval_output_dir / eval_name
    eval_dir.mkdir(parents=True, exist_ok=True)

    rrd_path = eval_dir / f"{eval_name}.rrd"
    video_path = eval_dir / f"{eval_name}.webm"

    # Waypoint 시각화 디렉토리
    waypoint_dir = eval_dir / "waypoints"
    waypoint_dir.mkdir(parents=True, exist_ok=True)

    if RECORD_EVAL:
        print(f"  📹 RRD 저장: {rrd_path}")
        print(f"  🎬 Video 저장: {video_path}")
        print(f"  📊 Waypoints 저장: {waypoint_dir}")
    print("="*60 + "\n")

    # Rerun 초기화 (rrd 파일로 저장)
    rr.init("xarm7_eval", spawn=False)
    if RECORD_EVAL:
        rr.save(str(rrd_path))

    # Policy 로드
    policy, preprocessor, postprocessor, config, ds_meta = load_policy(checkpoint_path, dataset_path)

    # 로봇 생성 및 연결
    robot = create_robot()

    # RealSense 카메라 초기화
    rs_pipeline = create_realsense_pipeline()
    logger.info("RealSense camera initialized")

    # 비디오 writer 생성
    video_writer = None
    video_path = eval_dir / f"{eval_name}.webm"
    if RECORD_EVAL:
        fourcc = cv2.VideoWriter_fourcc(*"VP90")  # WebM VP9 코덱
        video_writer = cv2.VideoWriter(str(video_path), fourcc, FPS, (640, 480))

    try:
        logger.info("Connecting to robot...")
        robot.connect()
        logger.info("Robot connected!")

        # 평가 실행
        for ep in range(num_episodes):
            logger.info(f"\n{'='*40}")
            logger.info(f"Episode {ep + 1}/{num_episodes}")
            logger.info(f"{'='*40}")

            total_steps, all_states, all_actions = eval_loop(
                robot, rs_pipeline, policy, preprocessor, postprocessor, config,
                dry_run, episode_time, video_writer, waypoint_dir, ds_meta
            )

            # 전체 trajectory 시각화 저장
            if all_states is not None and len(all_states) > 0:
                traj_path = eval_dir / f"trajectory_ep{ep+1:02d}.png"
                save_full_trajectory_plot(all_states, all_actions, traj_path)
                logger.info(f"Full trajectory saved: {traj_path.name}")

            if ep < num_episodes - 1:
                input("\nPress Enter to start next episode...")

    finally:
        logger.info("Disconnecting robot...")
        robot.disconnect()
        rs_pipeline.stop()
        logger.info("RealSense camera stopped")

        if video_writer is not None:
            video_writer.release()
            logger.info(f"Video saved: {video_path}")

        logger.info(f"\n📁 Evaluation saved to: {eval_dir}")
        logger.info(f"   - {rrd_path.name}")
        logger.info(f"   - {video_path.name}")
        logger.info(f"   - waypoints/ (16-waypoint plots)")
        logger.info("Done!")


if __name__ == "__main__":
    main()
