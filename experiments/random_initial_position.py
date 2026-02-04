#!/usr/bin/env python3
"""
로봇을 사다리꼴 작업 영역 내 랜덤 위치로 이동시키는 스크립트

작업 영역 (수직에서 본 사다리꼴):
- 위쪽 (x=200): y = -360 ~ 330
- 아래쪽 (x=540): y = -300 ~ 270

Usage:
    python random_initial_position.py
    python random_initial_position.py --visualize  # 영역 시각화만
"""

import argparse
import numpy as np
from xarm.wrapper import XArmAPI


# 사다리꼴 꼭짓점 정의 (x, y) in mm
TRAPEZOID_VERTICES = np.array([
    [200, -360],  # 좌상단
    [200, 330],   # 우상단
    [540, 270],   # 우하단
    [540, -300],  # 좌하단
])


def sample_point_in_trapezoid() -> tuple[float, float]:
    """
    사다리꼴 내부의 랜덤한 점을 샘플링

    방법: x를 먼저 랜덤 샘플링하고, 해당 x에서의 y 범위를 선형 보간하여 y 샘플링
    """
    # x 범위: 200 ~ 540
    x_min, x_max = 200, 540

    # x를 균등 분포로 샘플링
    x = np.random.uniform(x_min, x_max)

    # x에 따른 y 범위 계산 (선형 보간)
    # x=200일 때: y_left=-360, y_right=330
    # x=540일 때: y_left=-300, y_right=270
    t = (x - x_min) / (x_max - x_min)  # 0 ~ 1

    y_left = -360 + t * (-300 - (-360))   # -360 → -300
    y_right = 330 + t * (270 - 330)       # 330 → 270

    # y를 해당 범위 내에서 균등 분포로 샘플링
    y = np.random.uniform(y_left, y_right)

    return x, y


def visualize_trapezoid(n_samples: int = 100):
    """사다리꼴 영역과 샘플링된 점들을 시각화"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(8, 8))

    # 사다리꼴 그리기
    trap = Polygon(TRAPEZOID_VERTICES, fill=False, edgecolor='blue', linewidth=2)
    ax.add_patch(trap)

    # 랜덤 포인트 샘플링
    points = [sample_point_in_trapezoid() for _ in range(n_samples)]
    xs, ys = zip(*points)

    ax.scatter(xs, ys, c='red', s=20, alpha=0.6, label=f'{n_samples} random samples')

    # 꼭짓점 표시
    for i, (x, y) in enumerate(TRAPEZOID_VERTICES):
        ax.plot(x, y, 'bo', markersize=10)
        ax.annotate(f'({x}, {y})', (x, y), textcoords="offset points",
                   xytext=(5, 5), fontsize=9)

    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_title('Robot Workspace (Trapezoid) - Random Sampling')
    ax.legend()
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # 로봇 좌표계에 맞게 y축 반전

    plt.tight_layout()
    plt.savefig('/home/sebin/lerobot/experiments/pushT/trapezoid_workspace.png', dpi=150)
    print("Saved: /home/sebin/lerobot/experiments/pushT/trapezoid_workspace.png")
    plt.show()


def move_to_random_position(robot_ip: str = "192.168.1.218", fixed_z: float = None):
    """
    로봇을 사다리꼴 영역 내 랜덤 위치로 이동

    Args:
        robot_ip: xArm IP 주소
        fixed_z: 고정할 Z 높이 (mm). None이면 현재 Z 유지
    """
    print("=" * 50)
    print("Random Initial Position for xArm7")
    print("=" * 50)

    # 로봇 연결
    print(f"\nConnecting to xArm at {robot_ip}...")
    arm = XArmAPI(robot_ip, is_radian=True)
    arm.connect()
    arm.motion_enable(enable=True)
    arm.set_mode(0)  # Position mode for set_position
    arm.set_state(0)
    print("Connected!")

    # 현재 위치 확인
    _, current_pos = arm.get_position(is_radian=True)
    print(f"\nCurrent position:")
    print(f"  X={current_pos[0]:.1f}, Y={current_pos[1]:.1f}, Z={current_pos[2]:.1f}")
    print(f"  Roll={current_pos[3]:.3f}, Pitch={current_pos[4]:.3f}, Yaw={current_pos[5]:.3f}")

    # Z와 RPY는 현재 값 유지
    if fixed_z is None:
        fixed_z = current_pos[2]
    fixed_rpy = current_pos[3:6]

    # 랜덤 위치 생성
    target_x, target_y = sample_point_in_trapezoid()

    print(f"\nTarget random position:")
    print(f"  X={target_x:.1f}, Y={target_y:.1f}, Z={fixed_z:.1f} (fixed)")

    # 이동
    print("\nMoving to target position...")
    ret = arm.set_position(
        x=target_x,
        y=target_y,
        z=fixed_z,
        roll=fixed_rpy[0],
        pitch=fixed_rpy[1],
        yaw=fixed_rpy[2],
        speed=100,  # mm/s
        wait=True,
        is_radian=True
    )

    if ret == 0:
        print("Move completed!")

        # 최종 위치 확인
        _, final_pos = arm.get_position(is_radian=True)
        print(f"\nFinal position:")
        print(f"  X={final_pos[0]:.1f}, Y={final_pos[1]:.1f}, Z={final_pos[2]:.1f}")
    else:
        print(f"Move failed with error code: {ret}")

    # 연결 해제
    arm.disconnect()
    print("\nDisconnected.")

    return target_x, target_y


def main():
    parser = argparse.ArgumentParser(description="Move robot to random position in trapezoid workspace")
    parser.add_argument("--visualize", action="store_true", help="Visualize trapezoid and exit")
    parser.add_argument("--robot_ip", default="192.168.1.218", help="xArm IP address")
    parser.add_argument("--fixed_z", type=float, default=119.8, help="Fixed Z height (mm)")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of samples for visualization")
    args = parser.parse_args()

    if args.visualize:
        visualize_trapezoid(n_samples=args.n_samples)
    else:
        move_to_random_position(robot_ip=args.robot_ip, fixed_z=args.fixed_z)


if __name__ == "__main__":
    main()
