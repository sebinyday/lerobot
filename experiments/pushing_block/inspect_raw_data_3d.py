#!/usr/bin/env python3
"""
3D raw data 시각화
- 3D Trajectory - End-effector의 XYZ 3D 궤적 (시작점 녹색, 끝점 빨간색)
- Joint Positions (deg) - 7개 조인트 각도 시간별 변화
- Joint Velocities (deg/s) - 7개 조인트 속도 시간별 변화
- 비디오 있으면 첫 프레임/마지막 프레임도 보여줌

Inspect raw data from recording with 3D visualization
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import sys

def inspect_episode_3d(raw_dir: Path, episode_idx: int):
    """Inspect a single episode's raw data with 3D visualization"""

    # Load CSV file
    csv_file = raw_dir / f"episode_{episode_idx:06d}.csv"
    if not csv_file.exists():
        print(f"❌ File not found: {csv_file}")
        return

    import pandas as pd
    data = pd.read_csv(csv_file)

    print("=" * 60)
    print(f"Episode {episode_idx} Raw Data (3D Visualization)")
    print("=" * 60)

    # Print basic info
    print(f"\n📊 Data shape: {data.shape}")
    print(f"Columns: {', '.join(data.columns.tolist())}")

    num_frames = len(data)
    print(f"\n📈 Statistics:")
    print(f"  Total frames: {num_frames}")

    if num_frames > 0:
        duration = data['timestamp'].iloc[-1] - data['timestamp'].iloc[0]
        fps = num_frames / duration if duration > 0 else 0
        print(f"  Duration: {duration:.2f}s")
        print(f"  Average FPS: {fps:.1f}")

    # Joint positions statistics
    print(f"\n🤖 Joint positions (deg):")
    joint_cols = ['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7']
    for i, col in enumerate(joint_cols):
        joint_deg = np.rad2deg(data[col])
        print(f"  Joint {i+1}: min={joint_deg.min():.1f}, max={joint_deg.max():.1f}, "
              f"mean={joint_deg.mean():.1f}, std={joint_deg.std():.1f}")

    # Cartesian positions
    print(f"\n📍 End-effector positions (mm):")
    print(f"  X: min={data['eef_x'].min():.1f}, max={data['eef_x'].max():.1f}, range={data['eef_x'].max()-data['eef_x'].min():.1f}")
    print(f"  Y: min={data['eef_y'].min():.1f}, max={data['eef_y'].max():.1f}, range={data['eef_y'].max()-data['eef_y'].min():.1f}")
    print(f"  Z: min={data['eef_z'].min():.1f}, max={data['eef_z'].max():.1f}, range={data['eef_z'].max()-data['eef_z'].min():.1f}")

    print(f"\n🔄 End-effector orientation (axis-angle, rad):")
    print(f"  RX: min={data['eef_rx'].min():.3f}, max={data['eef_rx'].max():.3f}, range={data['eef_rx'].max()-data['eef_rx'].min():.3f}")
    print(f"  RY: min={data['eef_ry'].min():.3f}, max={data['eef_ry'].max():.3f}, range={data['eef_ry'].max()-data['eef_ry'].min():.3f}")
    print(f"  RZ: min={data['eef_rz'].min():.3f}, max={data['eef_rz'].max():.3f}, range={data['eef_rz'].max()-data['eef_rz'].min():.3f}")

    # Create figure with 3D plot
    fig = plt.figure(figsize=(14, 10))

    # 3D Trajectory (main plot)
    ax_3d = fig.add_subplot(2, 2, 1, projection='3d')

    # Plot trajectory with color gradient (time progression)
    x = data['eef_x'].values
    y = data['eef_y'].values
    z = data['eef_z'].values

    # Create color array based on time
    colors = plt.cm.viridis(np.linspace(0, 1, len(x)))

    # Plot line segments with color gradient
    for i in range(len(x) - 1):
        ax_3d.plot(x[i:i+2], y[i:i+2], z[i:i+2], color=colors[i], linewidth=2)

    # Mark start and end points
    ax_3d.scatter(x[0], y[0], z[0], c='green', s=150, marker='o', label='Start', zorder=5)
    ax_3d.scatter(x[-1], y[-1], z[-1], c='red', s=150, marker='x', label='End', zorder=5)

    ax_3d.set_xlabel('X (mm)')
    ax_3d.set_ylabel('Y (mm)')
    ax_3d.set_zlabel('Z (mm)')
    ax_3d.set_title('3D End-Effector Trajectory')
    ax_3d.legend()

    # Add colorbar for time
    sm = plt.cm.ScalarMappable(cmap='viridis', norm=plt.Normalize(vmin=0, vmax=num_frames))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax_3d, shrink=0.5, aspect=10)
    cbar.set_label('Frame')

    # Joint positions over time
    ax_joints = fig.add_subplot(2, 2, 2)
    joint_pos_plot = data[joint_cols].apply(np.rad2deg)
    ax_joints.plot(joint_pos_plot)
    ax_joints.set_title("Joint Positions (deg)")
    ax_joints.set_xlabel("Frame")
    ax_joints.set_ylabel("Angle (deg)")
    ax_joints.legend([f"J{i+1}" for i in range(7)], fontsize=8)
    ax_joints.grid(True)

    # Joint velocities
    ax_vel = fig.add_subplot(2, 2, 3)
    vel_cols = ['dq1', 'dq2', 'dq3', 'dq4', 'dq5', 'dq6', 'dq7']
    joint_vel_plot = data[vel_cols].apply(np.rad2deg)
    ax_vel.plot(joint_vel_plot)
    ax_vel.set_title("Joint Velocities (deg/s)")
    ax_vel.set_xlabel("Frame")
    ax_vel.set_ylabel("Velocity (deg/s)")
    ax_vel.legend([f"J{i+1}" for i in range(7)], fontsize=8)
    ax_vel.grid(True)

    # XY trajectory (top-down view)
    ax_xy = fig.add_subplot(2, 2, 4)
    ax_xy.plot(data['eef_x'], data['eef_y'], 'b-', linewidth=2)
    ax_xy.scatter(data['eef_x'].iloc[0], data['eef_y'].iloc[0], c='g', s=100, marker='o', label='Start', zorder=5)
    ax_xy.scatter(data['eef_x'].iloc[-1], data['eef_y'].iloc[-1], c='r', s=100, marker='x', label='End', zorder=5)
    ax_xy.set_title("XY Trajectory (Top-down view)")
    ax_xy.set_xlabel("X (mm)")
    ax_xy.set_ylabel("Y (mm)")
    ax_xy.grid(True)
    ax_xy.legend()
    ax_xy.axis('equal')

    plt.tight_layout()
    plot_file = raw_dir / f"episode_{episode_idx:06d}_analysis_3d.png"
    plt.savefig(plot_file, dpi=150)
    print(f"\n📊 3D Plot saved: {plot_file}")
    plt.show()

    # Additional: Interactive 3D view with multiple angles
    fig2 = plt.figure(figsize=(15, 5))

    views = [
        (30, 45, 'Isometric'),
        (90, 0, 'Front (YZ)'),
        (0, 0, 'Side (XZ)'),
    ]

    for idx, (elev, azim, title) in enumerate(views):
        ax = fig2.add_subplot(1, 3, idx + 1, projection='3d')

        for i in range(len(x) - 1):
            ax.plot(x[i:i+2], y[i:i+2], z[i:i+2], color=colors[i], linewidth=2)

        ax.scatter(x[0], y[0], z[0], c='green', s=100, marker='o', zorder=5)
        ax.scatter(x[-1], y[-1], z[-1], c='red', s=100, marker='x', zorder=5)

        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.set_title(f'{title} View')
        ax.view_init(elev=elev, azim=azim)

    plt.tight_layout()
    plot_file2 = raw_dir / f"episode_{episode_idx:06d}_3d_views.png"
    plt.savefig(plot_file2, dpi=150)
    print(f"📊 Multi-view 3D Plot saved: {plot_file2}")
    plt.show()

    # Check for video
    video_file = raw_dir / f"episode_{episode_idx:06d}_video.mp4"
    if video_file.exists():
        cap = cv2.VideoCapture(str(video_file))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"\n🎬 Video: {total_frames} frames ({video_file.name})")

        # Read first and last frames
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, img_first = cap.read()

        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        ret, img_last = cap.read()

        cap.release()

        if img_first is not None and img_last is not None:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].imshow(cv2.cvtColor(img_first, cv2.COLOR_BGR2RGB))
            axes[0].set_title("First Frame")
            axes[0].axis('off')

            axes[1].imshow(cv2.cvtColor(img_last, cv2.COLOR_BGR2RGB))
            axes[1].set_title("Last Frame")
            axes[1].axis('off')

            plt.tight_layout()
            plt.show()
    else:
        print(f"\n⚠️  Video file not found: {video_file}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_raw_data_3d.py <episode_index> [dataset_dir]")
        print("\nExample:")
        print("  python inspect_raw_data_3d.py 0")
        print("  python inspect_raw_data_3d.py 1 /path/to/dataset")
        sys.exit(1)

    episode_idx = int(sys.argv[1])

    if len(sys.argv) >= 3:
        dataset_dir = Path(sys.argv[2])
    else:
        # Find latest dataset
        datasets_root = Path("/home/sebin/lerobot_datasets")
        dataset_dirs = sorted(datasets_root.glob("sebin_xarm7_pushing_block_*"))
        if not dataset_dirs:
            print(f"❌ No datasets found in {datasets_root}")
            sys.exit(1)
        dataset_dir = dataset_dirs[-1]
        print(f"Using latest dataset: {dataset_dir.name}\n")

    raw_dir = dataset_dir / "raw_data"
    if not raw_dir.exists():
        print(f"❌ Raw data directory not found: {raw_dir}")
        sys.exit(1)

    inspect_episode_3d(raw_dir, episode_idx)
