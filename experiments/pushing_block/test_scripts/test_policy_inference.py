"""
Policy inference 테스트 스크립트
실제 로봇 동작 없이 policy 출력값만 확인
"""
import sys
sys.path.insert(0, "/home/sebin/lerobot/src")

import torch
import numpy as np
from pathlib import Path

# LeRobot imports (로컬 버전)
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.utils.control_utils import predict_action

# 경로 설정
CHECKPOINT_PATH = Path("/home/sebin/lerobot/experiments/pushing_block/outputs/0119_overfitting_test/checkpoints/005000/pretrained_model")
DATASET_PATH = Path("/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_20260118_233348")


def load_policy():
    """Policy와 processor 로드"""
    print(f"Loading policy from: {CHECKPOINT_PATH}")

    # Config 로드
    config = PreTrainedConfig.from_pretrained(CHECKPOINT_PATH)
    config.pretrained_path = CHECKPOINT_PATH  # pretrained_path 설정

    print(f"Policy type: {config.type}")
    print(f"Device: {config.device}")

    # Dataset metadata 로드 (feature shapes 추론에 필요)
    print(f"\nLoading dataset metadata from: {DATASET_PATH}")
    ds_meta = LeRobotDatasetMetadata(
        repo_id="sebin/xarm7_pushing_block_20260118_233348",
        root=DATASET_PATH,
    )

    # Policy 로드
    policy = make_policy(config, ds_meta=ds_meta)
    policy.eval()

    # Preprocessor, Postprocessor 로드
    preprocessor, postprocessor = make_pre_post_processors(config, CHECKPOINT_PATH)

    return policy, preprocessor, postprocessor, config


def create_dummy_observation(config):
    """더미 observation 생성 (실제 카메라/로봇 대신)"""
    obs = {}

    # State (관절 위치)
    if config.robot_state_feature:
        state_dim = config.robot_state_feature.shape[0]
        obs["observation.state"] = np.random.randn(state_dim).astype(np.float32)
        print(f"  State shape: {obs['observation.state'].shape}")

    # Image (카메라)
    for key, feat in config.image_features.items():
        # feat.shape는 (C, H, W) 형태
        h, w = feat.shape[1], feat.shape[2]
        # 랜덤 이미지 생성 (0-255 범위, HWC 형식)
        obs[key] = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        print(f"  Image '{key}' shape: {obs[key].shape}")

    return obs


def test_inference():
    """Policy inference 테스트"""
    # 1. Policy 로드
    policy, preprocessor, postprocessor, config = load_policy()

    print("\n" + "="*60)
    print("Policy Config:")
    print(f"  n_obs_steps: {config.n_obs_steps}")
    print(f"  horizon: {getattr(config, 'horizon', 'N/A')}")
    print(f"  n_action_steps: {getattr(config, 'n_action_steps', 'N/A')}")
    print(f"  Input features: {list(config.input_features.keys())}")
    print(f"  Output features: {list(config.output_features.keys())}")
    print("="*60)

    # 2. 더미 observation 생성
    print("\nCreating dummy observation:")
    obs = create_dummy_observation(config)

    # 3. Policy reset (action queue 초기화)
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    # 4. 여러 스텝 inference 테스트
    print("\n" + "="*60)
    print("Running inference (5 steps)...")
    print("="*60)

    for step in range(5):
        # predict_action 호출
        action = predict_action(
            observation=obs,
            policy=policy,
            device=torch.device(config.device),
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            use_amp=config.use_amp,
            task="Push the block",
            robot_type="lerobot_robot_xarm",
        )

        action_np = action.cpu().numpy().squeeze()

        print(f"\nStep {step}:")
        print(f"  Action shape: {action_np.shape}")
        print(f"  Action values: {np.array2string(action_np, precision=4, suppress_small=True)}")
        print(f"  Action range: [{action_np.min():.4f}, {action_np.max():.4f}]")

        # 새로운 더미 observation (실제로는 로봇에서 받아옴)
        obs = create_dummy_observation(config)


def test_with_real_image():
    """실제 카메라 이미지로 테스트"""
    import cv2

    policy, preprocessor, postprocessor, config = load_policy()

    print("\n" + "="*60)
    print("Testing with real camera image...")
    print("="*60)

    # 카메라에서 이미지 캡처
    cap = cv2.VideoCapture("/dev/video2")
    if not cap.isOpened():
        print("Failed to open camera at /dev/video2")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("Failed to capture image")
        return

    print(f"Captured image shape: {frame.shape}")

    # BGR -> RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # observation 구성
    obs = {}

    # 이미지 키 확인
    image_key = list(config.image_features.keys())[0]
    obs[image_key] = frame
    print(f"Using image key: {image_key}")

    # State (더미 - 실제로는 로봇에서 받아야 함)
    if config.robot_state_feature:
        state_dim = config.robot_state_feature.shape[0]
        obs["observation.state"] = np.zeros(state_dim, dtype=np.float32)
        print(f"Using zero state with dim: {state_dim}")

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    action = predict_action(
        observation=obs,
        policy=policy,
        device=torch.device(config.device),
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        use_amp=config.use_amp,
        task="Push the block",
        robot_type="lerobot_robot_xarm",
    )

    action_np = action.cpu().numpy().squeeze()
    print(f"\nAction from real image:")
    print(f"  Shape: {action_np.shape}")
    print(f"  Values: {np.array2string(action_np, precision=4, suppress_small=True)}")
    print(f"  Range: [{action_np.min():.4f}, {action_np.max():.4f}]")


if __name__ == "__main__":
    print("="*60)
    print("Policy Inference Test (No Robot Movement)")
    print("="*60 + "\n")

    # 더미 데이터로 테스트
    test_inference()

    # 실제 카메라로 테스트
    test_with_real_image()
