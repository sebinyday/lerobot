#!/usr/bin/env python3
"""
에피소드 비디오 길이(초)를 분석하고 시각화

Usage:
    python analyze_episode_duration.py --dir /home/sebin/lerobot_datasets/pushT_XXXXXXXX_XXXX
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


def get_video_duration(video_path: str) -> float | None:
    """비디오 길이(초) 반환"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if fps <= 0:
        return None
    return frame_count / fps


def main():
    parser = argparse.ArgumentParser(description="Analyze episode durations")
    parser.add_argument("--dir", type=str, required=True, help="Path to dataset directory")
    args = parser.parse_args()

    dataset_dir = Path(args.dir)
    raw_dir = dataset_dir / "raw_data"
    dataset_name = dataset_dir.name

    if not raw_dir.exists():
        print(f"raw_data not found: {raw_dir}")
        return

    durations = []
    episode_indices = []

    video_files = sorted(raw_dir.glob("episode_*_video.mp4"))
    print(f"Found {len(video_files)} videos")
    print("-" * 50)

    for vf in video_files:
        idx = int(vf.name.split("_")[1])
        duration = get_video_duration(str(vf))
        if duration is not None:
            durations.append(duration)
            episode_indices.append(idx)

    durations = np.array(durations)

    print(f"\n{'='*50}")
    print("Episode Duration Statistics")
    print(f"{'='*50}")
    print(f"Total episodes: {len(durations)}")
    print(f"Min duration:   {durations.min():.2f} sec")
    print(f"Max duration:   {durations.max():.2f} sec")
    print(f"Mean duration:  {durations.mean():.2f} sec")
    print(f"Std duration:   {durations.std():.2f} sec")
    print(f"Median:         {np.median(durations):.2f} sec")
    print(f"Total time:     {durations.sum():.2f} sec ({durations.sum()/60:.2f} min)")
    print(f"{'='*50}\n")

    # 시각화
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 히스토그램
    ax1 = axes[0, 0]
    ax1.hist(durations, bins=20, edgecolor='black', alpha=0.7, color='steelblue')
    ax1.axvline(durations.mean(), color='red', linestyle='--', label=f'Mean: {durations.mean():.2f}s')
    ax1.axvline(np.median(durations), color='orange', linestyle='--', label=f'Median: {np.median(durations):.2f}s')
    ax1.set_xlabel('Duration (seconds)')
    ax1.set_ylabel('Count')
    ax1.set_title('Episode Duration Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 에피소드별 막대 그래프
    ax2 = axes[0, 1]
    colors = plt.cm.viridis(durations / durations.max())
    ax2.bar(episode_indices, durations, color=colors, width=0.8)
    ax2.axhline(durations.mean(), color='red', linestyle='--', alpha=0.7)
    ax2.set_xlabel('Episode Index')
    ax2.set_ylabel('Duration (seconds)')
    ax2.set_title('Duration by Episode')
    ax2.grid(True, alpha=0.3, axis='y')

    # Box plot
    ax3 = axes[1, 0]
    bp = ax3.boxplot(durations, vert=True, patch_artist=True)
    bp['boxes'][0].set_facecolor('steelblue')
    bp['boxes'][0].set_alpha(0.7)
    ax3.set_ylabel('Duration (seconds)')
    ax3.set_title('Duration Box Plot')
    ax3.grid(True, alpha=0.3, axis='y')

    # 누적 시간
    ax4 = axes[1, 1]
    cumsum = np.cumsum(durations)
    ax4.plot(episode_indices, cumsum / 60, color='steelblue', linewidth=2)
    ax4.fill_between(episode_indices, 0, cumsum / 60, alpha=0.3)
    ax4.set_xlabel('Episode Index')
    ax4.set_ylabel('Cumulative Time (minutes)')
    ax4.set_title('Cumulative Recording Time')
    ax4.grid(True, alpha=0.3)

    plt.suptitle(f'{dataset_name} - Episode Duration Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()

    output_path = dataset_dir / "episode_duration_analysis.png"
    plt.savefig(str(output_path), dpi=150)
    print(f"Saved: {output_path}")
    plt.close()

    print("Done!")


if __name__ == "__main__":
    main()
