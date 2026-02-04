# Diffusion Policy 학습 가이드

xArm7 블록 푸시 task를 위한 Diffusion Policy 학습 상세 가이드

---

## 🎯 학습 전 체크리스트

### 1. 데이터셋 준비 확인

```bash
# 데이터셋 정보 확인
python3 << 'EOF'
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from pathlib import Path

dataset_dir = Path("/home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_20260118_233348")
ds = LeRobotDataset("sebin/xarm7_pushing_block_20260118_233348", root=dataset_dir)

print("=" * 60)
print("Dataset Information")
print("=" * 60)
print(f"Episodes: {ds.num_episodes}")
print(f"Total frames: {len(ds)}")
print(f"FPS: {ds.fps}")
print(f"\nFeatures:")
for key in ds.features.keys():
    if key != 'task':
        print(f"  - {key}: {ds.features[key]}")
print("=" * 60)
EOF
```

**최소 요구사항:**
- ✅ Episodes: 2개 이상 (overfitting 테스트용)
- ✅ Frames: 500개 이상
- ✅ Features: observation.state (6D), observation.images.realsense, action (6D)

### 2. WandB 설정 (선택)

학습 로그를 WandB에 기록하려면:

```bash
# WandB 로그인 (처음 한 번만)
wandb login

# 또는 API 키로 직접 로그인
wandb login YOUR_API_KEY
```

**WandB 없이 학습하려면:** `--no-wandb` 플래그 추가

---

## 🚀 기본 학습

### Overfitting 테스트 (2 episodes)

2개 에피소드로 overfitting이 잘 되는지 확인:

```bash
cd /home/sebin/lerobot/experiments/pushing_block

lerobot-train \
    --policy.type=diffusion \
    --policy.repo_id=sebin/diffusion_pusher_xarm7 \
    --dataset.repo_id=sebin/xarm7_pushing_block_20260118_233348 \
    --dataset.root=/home/sebin/lerobot_datasets \
    --output_dir=outputs/overfitting_test \
    --wandb.project=xarm7_pushing_block \
    --wandb.notes="Overfitting test with 2 episodes @ 30Hz" \
    --batch_size=8 \
    --steps=5000 \
    --save_freq=1000 \
    --eval_freq=1000
```

**중요:** FPS는 데이터셋 메타데이터에서 자동으로 읽어옵니다 (30Hz).

**예상 결과:**
- Training loss가 빠르게 감소 (< 0.01)
- 5000 steps 이내에 수렴
- WandB에서 loss 곡선 확인

**성공 기준:**
- Loss < 0.01
- 같은 에피소드를 반복 재현 가능

---

## 🎓 전체 데이터셋 학습 (50+ episodes)

### 학습 명령어

```bash
cd /home/sebin/lerobot/experiments/pushing_block

lerobot-train \
    --policy.type=diffusion \
    --policy.repo_id=sebin/diffusion_pusher_xarm7 \
    --dataset.repo_id=sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --dataset.root=/home/sebin/lerobot_datasets \
    --output_dir=outputs/xarm7_pushing_diffusion \
    --wandb.project=xarm7_pushing_block \
    --wandb.notes="Full training with 50+ episodes @ 30Hz" \
    --batch_size=32 \
    --steps=100000 \
    --save_freq=10000 \
    --eval_freq=10000 \
    --num_workers=4
```

**중요:** FPS는 데이터셋 메타데이터에서 자동으로 읽어옵니다 (30Hz).

**파라미터 설명:**
- `--policy.type=diffusion`: Diffusion Policy 사용
- `--dataset.repo_id`: 데이터셋 이름
- `--dataset.root`: 데이터셋 루트 디렉토리
- `--output_dir`: 체크포인트 저장 위치
- `--batch_size=32`: 배치 크기 (GPU 메모리에 따라 조정)
- `--steps=100000`: 총 학습 스텝
- `--save_freq=10000`: 10k steps마다 체크포인트 저장
- `--eval_freq=10000`: 10k steps마다 평가 (시뮬레이션 있을 경우)
- `--num_workers=4`: 데이터 로딩 워커 수

---

## ⚙️ 고급 설정

### GPU 메모리 부족 시

```bash
lerobot-train \
    --policy.type=diffusion \
    --policy.repo_id=sebin/diffusion_pusher_xarm7 \
    --dataset.repo_id=sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --dataset.root=/home/sebin/lerobot_datasets \
    --batch_size=16 \
    --gradient_accumulation_steps=2 \
    --steps=100000
```

**gradient_accumulation_steps=2**: 실제 배치 크기 = 16 * 2 = 32

### 학습률 조정

```bash
lerobot-train \
    --policy.type=diffusion \
    --policy.repo_id=sebin/diffusion_pusher_xarm7 \
    --dataset.repo_id=sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --dataset.root=/home/sebin/lerobot_datasets \
    --learning_rate=1e-4 \
    --steps=100000
```

**기본값:** `1e-4` (보통 잘 작동)

### Action Horizon 조정

```bash
lerobot-train \
    --policy.type=diffusion \
    --policy.repo_id=sebin/diffusion_pusher_xarm7 \
    --dataset.repo_id=sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --dataset.root=/home/sebin/lerobot_datasets \
    --policy.horizon=16 \
    --steps=100000
```

**기본값:** 16 steps (0.53초 @ 30Hz, downsampled to 10Hz)

### FPS 설정

**우리 데이터:** 30Hz로 수집

**학습 시:**
- FPS는 데이터셋 메타데이터(`meta/info.json`)에서 자동으로 읽어옵니다
- 별도로 FPS를 설정할 필요 없음
- `--env.fps`는 시뮬레이션 환경용 파라미터 (실제 로봇 데이터에는 불필요)

**데이터 확인:**
```bash
cat /home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_*/meta/info.json | grep fps
# "fps": 30
```

---

## 📊 학습 모니터링

### WandB 대시보드

학습이 시작되면 WandB 링크가 출력됩니다:

```
wandb: 🚀 View run at https://wandb.ai/YOUR_USER/lerobot/runs/...
```

**확인 항목:**
- `train/loss`: 감소하는지 확인
- `train/lr`: Learning rate 스케줄
- `eval/success_rate`: 평가 성공률 (시뮬레이션 있을 경우)

### 로컬 로그

```bash
# 학습 로그 확인
tail -f outputs/xarm7_pushing_diffusion/train.log

# TensorBoard (WandB 대신)
tensorboard --logdir outputs/xarm7_pushing_diffusion
```

---

## 💾 체크포인트 관리

### 체크포인트 위치

```
outputs/xarm7_pushing_diffusion/
├── checkpoints/
│   ├── 010000/
│   │   └── pretrained_model/  # 모델 파일
│   ├── 020000/
│   ├── ...
│   └── 100000/
├── config.yaml
└── train.log
```

### 특정 체크포인트에서 재개

```bash
lerobot-train \
    --policy.type=diffusion \
    --policy.repo_id=sebin/diffusion_pusher_xarm7 \
    --dataset.repo_id=sebin/xarm7_pushing_block_YYYYMMDD_HHMMSS \
    --dataset.root=/home/sebin/lerobot_datasets \
    --resume_from=outputs/xarm7_pushing_diffusion/checkpoints/050000/pretrained_model \
    --steps=100000
```

---

## 🐛 문제 해결

### 에러: CUDA out of memory

**해결책:**
```bash
# 배치 크기 줄이기
--batch_size=8

# 또는 gradient accumulation 사용
--batch_size=16 --gradient_accumulation_steps=2
```

### 에러: Dataset not found

**확인:**
```bash
ls -la /home/sebin/lerobot_datasets/sebin_xarm7_pushing_block_YYYYMMDD_HHMMSS/
```

**해결책:**
- `--dataset.root` 경로 확인
- `--dataset.repo_id` 이름 확인

### Loss가 감소하지 않음

**확인 사항:**
1. 데이터셋 품질 (raw data 확인)
2. Learning rate (너무 크거나 작지 않은지)
3. Batch size (너무 작지 않은지)
4. Overfitting 테스트 성공했는지

**해결책:**
```bash
# Learning rate 줄이기
--learning_rate=5e-5

# 또는 늘리기
--learning_rate=5e-4
```

---

## 📈 학습 완료 후

### 1. 최고 성능 체크포인트 찾기

WandB에서 loss가 가장 낮은 checkpoint 확인

### 2. 평가 준비

학습이 완료되면 다음 단계로:

```bash
# 체크포인트 위치 확인
ls outputs/xarm7_pushing_diffusion/checkpoints/

# 평가용 스크립트 준비 (다음 가이드 참조)
```

---

## 🎯 학습 파라미터 요약

| 파라미터 | Overfitting | 전체 학습 | 설명 |
|---------|------------|----------|------|
| `--batch_size` | 8 | 32 | 배치 크기 |
| `--steps` | 5000 | 100000 | 총 스텝 |
| `--save_freq` | 1000 | 10000 | 저장 주기 |
| `--eval_freq` | 1000 | 10000 | 평가 주기 |
| `--learning_rate` | 1e-4 | 1e-4 | 학습률 |
| `--policy.horizon` | 16 | 16 | Action horizon |

---

## 📚 다음 단계

1. ✅ **Overfitting 테스트** (2 episodes)
2. ✅ **전체 데이터 수집** (50+ episodes)
3. ✅ **전체 학습** (100k steps)
4. ⬜ **평가** (실제 로봇 테스트)

**평가 가이드는 별도 문서 참조:**
- [EVALUATION_GUIDE.md](EVALUATION_GUIDE.md)
