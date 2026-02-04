#!/usr/bin/env python3
"""
모든 에피소드의 X,Y trajectory를 한번에 시각화
각 에피소드를 다른 색상으로 표시하고, 시작점/끝점 마커 추가
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

def visualize_all_trajectories(dataset_dir: Path):
    """모든 에피소드의 XY trajectory를 한 그래프에 시각화"""

    raw_dir = dataset_dir / "raw_data"
    if not raw_dir.exists():
        print(f"Raw data directory not found: {raw_dir}")
        return

    # 모든 CSV 파일 찾기
    csv_files = sorted(raw_dir.glob("episode_*.csv"))
    csv_files = [f for f in csv_files if '_' not in f.stem.replace('episode_', '')]  # video 파일 제외

    if not csv_files:
        print(f"No episode CSV files found in {raw_dir}")
        return

    print(f"Found {len(csv_files)} episodes")

    # 색상맵 설정
    cmap = plt.cm.viridis
    colors = [cmap(i / len(csv_files)) for i in range(len(csv_files))]

    # 플롯 생성
    fig, ax = plt.subplots(figsize=(12, 10))

    all_x = []
    all_y = []

    for i, csv_file in enumerate(csv_files):
        try:
            data = pd.read_csv(csv_file)

            x = data['eef_x'].values
            y = data['eef_y'].values

            all_x.extend(x)
            all_y.extend(y)

            # 궤적 그리기
            ax.plot(x, y, color=colors[i], linewidth=1.5, alpha=0.7)

            # 시작점 (녹색 원)
            ax.scatter(x[0], y[0], c='green', s=30, marker='o', zorder=5, alpha=0.8)

            # 끝점 (빨간색 x)
            ax.scatter(x[-1], y[-1], c='red', s=30, marker='x', zorder=5, alpha=0.8)

        except Exception as e:
            print(f"Error reading {csv_file.name}: {e}")
            continue

    # 그래프 설정
    ax.set_title(f"All Episode XY Trajectories ({len(csv_files)} episodes)\n{dataset_dir.name}", fontsize=14)
    ax.set_xlabel("X (mm)", fontsize=12)
    ax.set_ylabel("Y (mm)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')

    # 범례 (시작/끝점만)
    ax.scatter([], [], c='green', s=50, marker='o', label='Start points')
    ax.scatter([], [], c='red', s=50, marker='x', label='End points')
    ax.legend(loc='upper right')

    # 컬러바 추가 (에피소드 번호 표시)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=len(csv_files)-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, label='Episode Index')

    plt.tight_layout()

    # 저장
    output_file = dataset_dir / "all_trajectories_xy.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved: {output_file}")

    # 통계 출력
    print(f"\n📊 Statistics across all episodes:")
    print(f"  X range: {min(all_x):.1f} ~ {max(all_x):.1f} mm (span: {max(all_x)-min(all_x):.1f} mm)")
    print(f"  Y range: {min(all_y):.1f} ~ {max(all_y):.1f} mm (span: {max(all_y)-min(all_y):.1f} mm)")

    plt.show()


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        dataset_dir = Path(sys.argv[1])
    else:
        # 기본 경로
        #dataset_dir = Path("/home/sebin/lerobot_datasets/pushing_block_20260120_1457_50-episodes")
        #dataset_dir = Path("/home/sebin/lerobot_datasets/pushing_block_20260126_1654")
        #dataset_dir = Path("/home/sebin/lerobot_datasets/pushing_block_20260126_1845")
        #dataset_dir = Path("/home/sebin/lerobot_datasets/pushing_block_20260126_2201_134-episodes")
        #dataset_dir = Path("/home/sebin/lerobot_datasets/pushing_block_20260127_1644_182-episodes")
        # dataset_dir = Path("/home/sebin/lerobot_datasets/pushT_20260129_1301")
        dataset_dir = Path("/home/sebin/lerobot_datasets/pushT_20260129_1957_100-episodes")


    if not dataset_dir.exists():
        print(f"Dataset directory not found: {dataset_dir}")
        sys.exit(1)

    print(f"Dataset: {dataset_dir.name}")
    visualize_all_trajectories(dataset_dir)
