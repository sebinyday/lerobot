#!/usr/bin/env python3
"""
Verify dataset action labeling

올바른 데이터:
- action[t] ≈ state[t+1] (action이 다음 state로 이동시킴)
- action[t] != state[t] (action이 현재 state와 다름)

잘못된 데이터:
- action[t] ≈ state[t] (action이 현재 state와 같음 = "stay in place" 학습)
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def verify_dataset(dataset_path: Path):
    parquet_path = dataset_path / "data" / "chunk-000" / "file-000.parquet"

    if not parquet_path.exists():
        print(f"Parquet file not found: {parquet_path}")
        return

    print("=" * 60)
    print(f"Verifying dataset: {dataset_path.name}")
    print("=" * 60)

    df = pd.read_parquet(parquet_path)
    print(f"Total frames: {len(df)}")
    print(f"Episodes: {df['episode_index'].unique()}")

    all_good = True

    for ep_idx in df['episode_index'].unique():
        ep_df = df[df['episode_index'] == ep_idx].reset_index(drop=True)
        n_frames = len(ep_df)

        states = np.array(ep_df['observation.state'].tolist())
        actions = np.array(ep_df['action'].tolist())

        # 1. action[t] vs state[t] 차이 (이게 커야 함)
        action_state_diff = np.abs(actions - states).mean(axis=0)

        # 2. action[t] vs state[t+1] 차이 (이게 작아야 함)
        if n_frames > 1:
            action_next_state_diff = np.abs(actions[:-1] - states[1:]).mean(axis=0)
        else:
            action_next_state_diff = np.zeros_like(action_state_diff)

        # 3. Movement magnitude
        movement = np.sqrt((actions[:, 0] - states[:, 0])**2 + (actions[:, 1] - states[:, 1])**2)

        print(f"\nEpisode {ep_idx} ({n_frames} frames):")
        print(f"  action[t] vs state[t]   (should be LARGE):")
        print(f"    x: {action_state_diff[0]:.2f}mm, y: {action_state_diff[1]:.2f}mm")
        print(f"  action[t] vs state[t+1] (should be SMALL):")
        print(f"    x: {action_next_state_diff[0]:.2f}mm, y: {action_next_state_diff[1]:.2f}mm")
        print(f"  Movement magnitude: mean={movement.mean():.2f}mm, max={movement.max():.2f}mm")

        # Check if data is good
        # Good: action[t] vs state[t] > 5mm average
        # Bad: action[t] vs state[t] < 1mm average
        if action_state_diff[0] < 1.0 and action_state_diff[1] < 1.0:
            print(f"  [BAD] action ≈ state (robot learned to stay in place)")
            all_good = False
        elif action_state_diff[0] > 5.0 or action_state_diff[1] > 5.0:
            print(f"  [GOOD] action != state (meaningful movement)")
        else:
            print(f"  [WARN] small difference, may need more data or faster movement")

        # Show first few frames
        print(f"\n  First 5 frames:")
        for i in range(min(5, n_frames)):
            s = states[i]
            a = actions[i]
            dx = a[0] - s[0]
            dy = a[1] - s[1]
            print(f"    [{i}] state=({s[0]:.1f}, {s[1]:.1f}) action=({a[0]:.1f}, {a[1]:.1f}) delta=({dx:.1f}, {dy:.1f})")

    print("\n" + "=" * 60)
    if all_good:
        print("Dataset looks GOOD! Ready for training.")
    else:
        print("Dataset has issues. Re-record with fixed script.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, help="Path to dataset directory")
    args = parser.parse_args()

    verify_dataset(Path(args.dataset))
