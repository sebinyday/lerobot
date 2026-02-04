#!/usr/bin/env python3
"""
Fix dataset action: action[t] = state[t+1]

기존 데이터셋에서 action이 현재 state와 거의 같은 문제를 수정
action을 다음 프레임의 state로 변경
"""

import shutil
from pathlib import Path
import pandas as pd
import numpy as np

# 원본 데이터셋 경로
ORIGINAL_DATASET = Path("/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_20260118_233348")

# 수정된 데이터셋 경로 (새로 생성)
FIXED_DATASET = Path("/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_20260118_233348_fixed")

def fix_action_to_next_state():
    print("="*60)
    print("Fixing dataset: action[t] = state[t+1]")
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

    # 3. 에피소드별로 action 수정
    fixed_actions = []

    for ep_idx in df['episode_index'].unique():
        ep_mask = df['episode_index'] == ep_idx
        ep_df = df[ep_mask].copy()

        states = np.array(ep_df['observation.state'].tolist())

        # action[t] = state[t+1], 마지막 프레임은 그대로 유지
        new_actions = np.zeros_like(states)
        new_actions[:-1] = states[1:]  # action[t] = state[t+1]
        new_actions[-1] = states[-1]   # 마지막은 그대로

        for action in new_actions:
            fixed_actions.append(action.tolist())

        # 통계 출력
        old_actions = np.array(ep_df['action'].tolist())
        old_diff = np.abs(old_actions - states).mean(axis=0)
        new_diff = np.abs(new_actions - states).mean(axis=0)

        print(f"\nEpisode {ep_idx}:")
        print(f"  Frames: {len(ep_df)}")
        print(f"  Old action-state diff (mean): x={old_diff[0]:.2f}, y={old_diff[1]:.2f}")
        print(f"  New action-state diff (mean): x={new_diff[0]:.2f}, y={new_diff[1]:.2f}")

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
        print(f"\nEpisode {ep_idx} - First 3 frames:")
        for i in range(min(3, len(ep_df))):
            print(f"  [{i}] state=({states[i][0]:.1f}, {states[i][1]:.1f}) -> action=({actions[i][0]:.1f}, {actions[i][1]:.1f})")

        # 차이 통계
        diff = np.abs(actions[:-1] - states[1:]).mean(axis=0)
        print(f"  Action vs NextState diff: x={diff[0]:.4f}, y={diff[1]:.4f} (should be ~0)")

    print("\n" + "="*60)
    print(f"Fixed dataset saved to: {FIXED_DATASET}")
    print("="*60)
    print("\nNext steps:")
    print(f"  1. Train with fixed dataset:")
    print(f"     lerobot-train --policy=diffusion \\")
    print(f"       --dataset.repo_id=sebin/xarm7_pushing_block_fixed \\")
    print(f"       --dataset.root={FIXED_DATASET}")


if __name__ == "__main__":
    fix_action_to_next_state()
