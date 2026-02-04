# xArm7 Pushing Block - LeRobot 워크플로우

xArm7 로봇으로 블록 푸시 task를 위한 데이터 수집, Diffusion Policy 학습, 평가 전체 워크플로우

## 시스템 구성

- **로봇**: xArm7 (192.168.1.218, 7-DoF, 그리퍼 없음)
- **카메라**: RealSense (640x480, 30fps) at /dev/video2
- **텔레오퍼레이션**: VR ([SpesRobotics/teleop](https://github.com/SpesRobotics/teleop))
- **프레임워크**: LeRobot dataset format + Original teleoperation code

## 주요 접근 방식

✅ **Original Teleoperation 유지**
- `/home/sebin/2601_diffusion_policy_reproduce`의 검증된 PushXYController 사용
- X,Y 평면만 제어, Z 및 회전 고정
- `set_servo_cartesian()` 직접 호출

✅ **LeRobot Dataset Format만 사용**
- `LeRobotDataset.create()` - Parquet + MP4 + JSON metadata
- lerobot-train (Diffusion Policy 학습)
- lerobot-eval (평가)

⚠️ **LeRobot robot/teleop plugin은 사용 안 함**
- lerobot-robot-xarm은 Lite6 전용 (xArm7 불일치)
- Original code가 더 안정적

---

## 🚀 빠른 시작

### 1️⃣ 하드웨어 준비

**체크리스트**:
- [ ] xArm7 전원 ON (192.168.1.218)
- [ ] RealSense 카메라 연결 (/dev/video2)
- [ ] 블록 배치
- [ ] 핸드폰 teleop 앱 실행 → Server IP 입력 → Connect
- [ ] 같은 WiFi 네트워크

**연결 테스트**:
```bash
# xArm 테스트
python3 -c "from xarm.wrapper import XArmAPI; arm = XArmAPI('192.168.1.218'); arm.connect(); print('✅ xArm OK'); arm.disconnect()"

# 카메라 테스트
lerobot-find-cameras
```

### 2️⃣ 빠른 테스트 (2분)

2개 에피소드만 녹화하여 테스트:

```bash
cd /home/sebin/lerobot/experiments/pushing_block
python record_lerobot_format.py
```

**조작 방법**:
- **[C]**: 녹화 시작
- VR로 블록 푸시
- **[S]**: 녹화 중지 및 저장
- 로봇 자동 리셋 → 다음 에피소드
- **[Q]**: 종료

### 3️⃣ 데이터 확인

**Raw 데이터 검증 (권장!):**
```bash
# Episode 0의 raw data 분석 (관절 궤적, XY 경로, 이미지 등)
python inspect_raw_data.py 0

# 특정 데이터셋 지정
python inspect_raw_data.py 1 /home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_YYYYMMDD_HHMMSS
```

**LeRobot 데이터셋 확인:**
```bash
# 녹화된 에피소드 시각화
lerobot-dataset-viz --repo-id sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --root /home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --episode-index 0

# 데이터셋 정보 확인
python3 << 'EOF'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from pathlib import Path

# 데이터셋은 /home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_YYYYMMDD_HHMMSS/ 에 저장됨
dataset_dir = Path("/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_YYYYMMDD_HHMMSS")
ds = LeRobotDataset("sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS", root=dataset_dir)
print(f"Episodes: {ds.num_episodes}")
print(f"Frames: {ds.num_frames}")
print(f"Features: {list(ds.features.keys())}")
EOF
```

### 4️⃣ 전체 데이터 수집

테스트가 성공하면 `NUM_EPISODES`를 50으로 변경:

```bash
# record_lerobot_format.py 수정
# NUM_EPISODES = 50

python record_lerobot_format.py
```

**녹화 팁**:
- 정면 푸시: 20 episodes
- 측면 푸시: 20 episodes
- 대각선 푸시: 10 episodes
- 에피소드당 5-15초 길이
- 다양한 시작 위치/접근 방향

### 5️⃣ 학습 시작

```bash
lerobot-train \
    --policy=diffusion \
    --dataset.repo_id=sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --dataset.root=/home/sebin/lerobot_datasets \
    --batch_size=32 \
    --steps=100000
```

---

## 📖 상세 가이드

### 코드 구조

**[record_lerobot_format.py](record_lerobot_format.py)**:
```python
# 1. Original PushXYController 사용
sys.path.insert(0, '/home/sebin/2601_diffusion_policy_reproduce/data_collection')
from controllers.push_xy_controller import PushXYController

# 2. Teleop 초기화 (로봇 현재 위치)
_, p_init = arm.get_position(is_radian=True)
init_T = t3d.affines.compose(...)
teleop.set_pose(init_T)

# 3. Controller 설정 (X,Y only)
controller = PushXYController(arm)
controller.set_fixed_reference()  # Z, RPY 고정

# 4. LeRobot dataset 생성 (Cartesian space!)
dataset = LeRobotDataset.create(
    repo_id=REPO_ID,
    fps=30,
    root="/home/sebin/lerobot_datasets",
    features={
        "observation.state": (6,),  # x, y, z, rx, ry, rz (Cartesian space)
        "observation.images.realsense": (480, 640, 3),
        "action": (6,)  # x, y, z, rx, ry, rz (Cartesian space)
    }
)
```

### Workspace 제약 (PushXYController)

**PushXYController 동작**:
```python
def set_fixed_reference(self):
    _, p = self.arm.get_position(is_radian=True)
    self.fixed_z = p[2]      # mm
    self.fixed_rpy = p[3:]   # rad

def get_action_and_move(self):
    # VR → X,Y만 추출
    x = target_mat[0, 3] * 1000
    y = target_mat[1, 3] * 1000

    # Workspace clamp
    x = np.clip(x, 200, 600)
    y = np.clip(y, -400, 400)

    # Z, RPY는 고정
    action6 = [x, y, self.fixed_z, *self.fixed_rpy]
    self.arm.set_servo_cartesian(action6, is_radian=True)
```

**특징**:
- VR 움직임 → X,Y만 로봇에 전달
- Z 높이 자동 고정 (블록 푸시 높이 유지)
- 회전(roll, pitch, yaw) 자동 고정
- Workspace 범위: X=[200, 600]mm, Y=[-400, 400]mm

### 녹화 프로세스

**단계별 절차**:
1. 블록을 시작 위치에 배치
2. **[C]** 녹화 시작
3. VR로 로봇 조작하여 블록 푸시
4. **[S]** 녹화 중지 및 저장
5. 로봇 자동 리셋 → 다음 에피소드
6. 2 episodes 완료 후 자동 종료 (또는 **[Q]** 수동 종료)

**좋은 데이터 수집 팁**:
- ✅ 블록이 타겟에 정확히 도달
- ✅ 부드러운 동작 (급격한 변화 X)
- ✅ 5-15초 길이 (너무 짧거나 길지 않게)
- ✅ 다양한 시작 위치/접근 방향
- ✅ 정면 푸시 40%, 측면 푸시 40%, 대각선 푸시 20%

---

## 🎓 Diffusion Policy 학습

### 학습 명령어

```bash
lerobot-train \
    --policy=diffusion \
    --dataset.repo_id=sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --dataset.root=/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --batch_size=32 \
    --steps=100000 \
    --eval_freq=10000 \
    --save_freq=10000 \
    --output_dir=outputs/train/xarm7_pushing_diffusion
```

### 학습 파라미터

- **Observation**: Cartesian pose (x, y, z, rx, ry, rz) + RGB image
- **Action**: Cartesian commands (x, y, z, rx, ry, rz)
- **Horizon**: 16 steps
- **Batch size**: 32
- **Total steps**: 100k

**중요**: Diffusion Policy는 **End-effector space (Cartesian space)**에서 학습합니다!
- Joint space가 아닌 Cartesian space (x, y, z, rx, ry, rz)
- rx, ry, rz는 axis-angle 표현 (`get_position_aa()` 사용)

### 모니터링

WandB 대시보드가 자동으로 열립니다:
- Training loss
- Evaluation metrics (if sim available)
- Sample predictions

---

## 🤖 평가

### 실제 로봇 평가 스크립트 예시

```python
#!/usr/bin/env python3
import sys
sys.path.insert(0, '/home/sebin/lerobot/experiments/pushing_block')

from custom_robot import XArm7, XArm7Config
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.policies.factory import make_policy
import time

# Load policy
policy = make_policy("outputs/train/xarm7_pushing_diffusion/checkpoints/100000/pretrained_model", device="cuda")

# Connect robot
robot_config = XArm7Config(
    ip="192.168.1.218",
    cameras={"realsense": OpenCVCameraConfig(index_or_path="/dev/video2", fps=30, width=640, height=480)}
)
robot = XArm7(robot_config)
robot.connect()

try:
    for episode in range(10):
        print(f"Episode {episode + 1}/10")
        input("Press Enter to start...")

        for step in range(100):
            obs = robot.get_observation()
            action = policy.select_action(obs)
            robot.send_action(action)
            time.sleep(1/30)

        print(f"Episode {episode + 1} completed")
finally:
    robot.disconnect()
```

---

## 🔧 문제 해결

### xArm 연결 안됨
```bash
python3 -c "from xarm.wrapper import XArmAPI; arm = XArmAPI('192.168.1.218'); arm.connect(); print('OK')"
```

### 카메라 인식 안됨
```bash
lerobot-find-cameras
# 또는
ls /dev/video*
```

### Teleop 서버 연결 안됨
- 핸드폰과 컴퓨터가 같은 WiFi인지 확인
- 방화벽에서 port 4443 열기
- 앱에서 Server IP = 컴퓨터 IP로 설정

### lerobot-robot-xarm xArm7 호환성
lerobot-robot-xarm 패키지는 원래 Lite6 (6-DoF) 전용이었으나, xArm7 (7-DoF) 지원을 위해 다음이 수정되었습니다:

**수정 사항**:
- ✅ Joint 1-7 모두 지원 (기존 1-6만 지원)
- ✅ Jacobi IK는 joint 1-6만 사용 (lite6.urdf 한계)
- ✅ Joint 7은 현재 위치 유지 (pushing task에 적합)
- ✅ Workspace 제약 조건 추가 (X,Y only 제어)
- ✅ IP 주소 설정 버그 수정

**위치**: `/home/sebin/miniforge3/envs/lerobot/lib/python3.10/site-packages/lerobot_robot_xarm/`

**주의**: 패키지 재설치 시 수정사항이 초기화되므로, 재설치 후 다시 적용 필요

---

## 📂 파일 구조

```
/home/sebin/lerobot/experiments/pushing_block/
├── README.md                    ← 이 파일
├── record_lerobot_format.py     ← 메인 녹화 스크립트 (Original teleop + LeRobot dataset + Raw data)
├── inspect_raw_data.py          ← Raw data 분석 도구 (관절 궤적, XY 경로 시각화)
├── test_constraint.py           ← X,Y only 제약 테스트
└── (DEPRECATED) quick_record.py, record.sh, record_config.yaml 등
    → LeRobot plugin 방식 (xArm7 불일치로 폐기)

/home/sebin/2601_diffusion_policy_reproduce/data_collection/
└── controllers/
    └── push_xy_controller.py    ← Original X,Y controller (사용 중)
```

---

## 📊 기대 결과

### 데이터셋 구조
```
/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_YYYYMMDD_HHMMSS/
├── data/                    # LeRobot format (학습용)
│   └── chunk-000/
│       └── file-000.parquet  # observation.state, action
├── videos/                  # LeRobot format (학습용)
│   └── observation.images.realsense/
│       └── chunk-000/
│           └── file-000.mp4
├── meta/                    # LeRobot metadata
│   ├── info.json            # robot_type, fps, features
│   ├── stats.json           # mean/std for normalization
│   ├── tasks.parquet        # task definitions
│   └── episodes/            # episode metadata (parquet)
└── raw_data/                # Raw data (디버깅/검증용) ⭐ NEW!
    ├── episode_000000.csv   # Joint positions, velocities, cartesian poses, actions (Excel로 바로 열기 가능!)
    ├── episode_000000_video.mp4  # Raw video (BGR, correct colors)
    ├── episode_000001.csv
    ├── episode_000001_video.mp4
    └── ...
```

**Raw data의 장점:**
- 🔍 데이터 수집이 제대로 되었는지 즉시 검증 가능
- 📊 관절 궤적, XY 경로, Z 고정 여부 등 시각화
- 🐛 LeRobot format 변환 오류 발견 가능
- 💾 원본 데이터 보존 (필요시 재처리)
- 📝 **CSV 형식**: Excel이나 텍스트 에디터로 바로 열어서 확인 가능!

### 학습 결과
- Checkpoint: `outputs/train_*/checkpoints/*/pretrained_model/`
- WandB 대시보드: 학습 곡선
- Evaluation: 실제 xArm7에서 블록 푸시 성공!

---

## 🎯 다음 단계

1. **데이터 수집**: 50+ 에피소드
2. **학습**: Diffusion Policy 100k steps
3. **평가**: 실제 로봇 테스트
4. **반복**: 성능 개선을 위한 데이터 추가
5. **그리퍼 추가**: Robotiq 그리퍼 도착 후 grasping task
6. **VLA 실험**: SmolVLA, Pi0 등 시도

---

## 📚 참고 자료

- [LeRobot](https://github.com/huggingface/lerobot)
- [lerobot-robot-xarm](https://github.com/SpesRobotics/lerobot-robot-xarm)
- [lerobot-teleoperator-teleop](https://github.com/SpesRobotics/lerobot-teleoperator-teleop)
- [SpesRobotics/teleop](https://github.com/SpesRobotics/teleop)
- [Diffusion Policy Paper](https://diffusion-policy.cs.columbia.edu/)
