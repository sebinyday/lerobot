#!/usr/bin/env python3
"""
Fix dataset action: action[t] = state[t+k] with configurable offset

문제: 30Hz에서 state[t+1] - state[t]가 ~1mm로 너무 작음
해결: 더 큰 temporal offset (k frames)을 사용하여 의미있는 movement 학습

k=5 (30Hz에서 ~166ms 후) -> 약 5mm movement
k=10 (30Hz에서 ~333ms 후) -> 약 10mm movement
"""

import shutil
from pathlib import Path
import pandas as pd
import numpy as np

# 설정
TEMPORAL_OFFSET = 8  # action[t] = state[t+8] (약 266ms 후, ~8mm movement)

# 원본 데이터셋 경로
ORIGINAL_DATASET = Path("/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_20260118_233348")

# 수정된 데이터셋 경로
FIXED_DATASET = Path(f"/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_20260118_233348_fixed_k{TEMPORAL_OFFSET}")


def fix_action_with_offset():
    print("="*60)
    print(f"Fixing dataset: action[t] = state[t+{TEMPORAL_OFFSET}]")
    print("="*60)

    # 1. 원본 데이터셋 복사
    if FIXED_DATASET.exists():
        print(f"Removing existing fixed dataset: {FIXED_DATASET}")
        shutil.rmtree(FIXED_DATASET)

    print(f"Copying dataset to: {FIXED_DATASET}")
    shutil.copytree(ORIGINAL_DATASET, FIXED_DATASET)

    # 2. Parquet 파일 수정
    parquet_path = FIXED_DATASET / "data" / "chunk-000" / "file-000.parquet"
    print(f"\nLoading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path)

    print(f"Total frames: {len(df)}")
    print(f"Episodes: {df['episode_index'].unique()}")
    print(f"Temporal offset k={TEMPORAL_OFFSET} ({TEMPORAL_OFFSET/30*1000:.0f}ms at 30Hz)")

    # 3. 에피소드별로 action 수정
    fixed_actions = []

    for ep_idx in df['episode_index'].unique():
        ep_mask = df['episode_index'] == ep_idx
        ep_df = df[ep_mask].copy()

        states = np.array(ep_df['observation.state'].tolist())
        n_frames = len(states)
        k = TEMPORAL_OFFSET

        # action[t] = state[t+k], 마지막 k 프레임은 마지막 state로 패딩
        new_actions = np.zeros_like(states)
        for t in range(n_frames):
            future_t = min(t + k, n_frames - 1)
            new_actions[t] = states[future_t]

        for action in new_actions:
            fixed_actions.append(action.tolist())

        # 통계 출력
        old_actions = np.array(ep_df['action'].tolist())
        old_diff = np.abs(old_actions - states).mean(axis=0)
        new_diff = np.abs(new_actions - states).mean(axis=0)

        print(f"\nEpisode {ep_idx}:")
        print(f"  Frames: {n_frames}")
        print(f"  Old action-state diff (mean): x={old_diff[0]:.2f}mm, y={old_diff[1]:.2f}mm")
        print(f"  New action-state diff (mean): x={new_diff[0]:.2f}mm, y={new_diff[1]:.2f}mm")

        # 실제 이동 거리 분석
        movement = np.sqrt((new_actions[:, 0] - states[:, 0])**2 + (new_actions[:, 1] - states[:, 1])**2)
        print(f"  Movement magnitude: mean={movement.mean():.2f}mm, max={movement.max():.2f}mm")

    # 4. DataFrame 업데이트
    df['action'] = fixed_actions

    # 5. 저장
    print(f"\nSaving fixed parquet: {parquet_path}")
    df.to_parquet(parquet_path)

    # 6. 검증
    print("\n" + "="*60)
    print("Verification")
    print("="*60)
    df_verify = pd.read_parquet(parquet_path)

    for ep_idx in df_verify['episode_index'].unique():
        ep_df = df_verify[df_verify['episode_index'] == ep_idx]
        states = np.array(ep_df['observation.state'].tolist())
        actions = np.array(ep_df['action'].tolist())

        # 첫 몇 프레임 확인
        print(f"\nEpisode {ep_idx} - First 5 frames:")
        for i in range(min(5, len(ep_df))):
            dx = actions[i][0] - states[i][0]
            dy = actions[i][1] - states[i][1]
            dist = np.sqrt(dx**2 + dy**2)
            print(f"  [{i}] state=({states[i][0]:.1f}, {states[i][1]:.1f}) -> action=({actions[i][0]:.1f}, {actions[i][1]:.1f}) | delta=({dx:.1f}, {dy:.1f}) dist={dist:.1f}mm")

        # k 프레임 후 state와 비교 (정확도 검증)
        valid_range = len(states) - TEMPORAL_OFFSET
        if valid_range > 0:
            expected = states[TEMPORAL_OFFSET:TEMPORAL_OFFSET + valid_range]
            actual = actions[:valid_range]
            diff = np.abs(actual - expected).mean(axis=0)
            print(f"  Action[0:{valid_range}] vs State[{TEMPORAL_OFFSET}:{TEMPORAL_OFFSET + valid_range}] diff: {diff[:2]} (should be ~0)")

    print("\n" + "="*60)
    print(f"Fixed dataset saved to: {FIXED_DATASET}")
    print("="*60)
    print(f"\nNext steps:")
    print(f"  python -m lerobot.scripts.train \\")
    print(f"    --policy.type=diffusion \\")
    print(f"    --dataset.repo_id=sebin/xarm7_pushing_block_fixed_k{TEMPORAL_OFFSET} \\")
    print(f"    --dataset.root={FIXED_DATASET}")


if __name__ == "__main__":
    fix_action_with_offset()
