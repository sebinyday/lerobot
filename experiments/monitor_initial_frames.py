#!/usr/bin/env python3
"""
Monitor Initial Frames STD - Real-time visualization

/home/sebin/lerobot_datasets에서 가장 최근 폴더의 raw_data를 자동으로 감시
새 비디오가 생성될 때마다 STD 이미지 업데이트

Usage:
    python monitor_initial_frames.py
"""

import time
import cv2
import numpy as np
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


DATASETS_ROOT = Path("/home/sebin/lerobot_datasets")


def get_latest_dataset_dir() -> Path | None:
    """가장 최근에 생성된 데이터셋 폴더 찾기"""
    if not DATASETS_ROOT.exists():
        return None

    dirs = [d for d in DATASETS_ROOT.iterdir() if d.is_dir()]
    if not dirs:
        return None

    # 생성 시간 기준 정렬
    latest = max(dirs, key=lambda d: d.stat().st_mtime)
    return latest


def get_initial_frame_from_video(video_path: Path) -> np.ndarray | None:
    """비디오에서 첫 프레임 추출"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    ret, frame = cap.read()
    cap.release()

    return frame if ret else None


def compute_std_image(frames: list[np.ndarray]) -> np.ndarray | None:
    """프레임들의 STD 이미지 계산"""
    if len(frames) < 2:
        return None

    stacked = np.stack(frames, axis=0).astype(np.float32)
    std_img = np.std(stacked, axis=0)

    # Normalize for visualization (0-255)
    if std_img.max() > 0:
        std_normalized = (std_img / std_img.max() * 255).astype(np.uint8)
    else:
        std_normalized = std_img.astype(np.uint8)

    return std_normalized


class VideoHandler(FileSystemEventHandler):
    """새 비디오 파일 생성 감지 핸들러"""

    def __init__(self):
        self.initial_frames = []
        self.processed_videos = set()
        self.new_video_event = False

    def on_created(self, event):
        if event.is_directory:
            return

        # episode_*_video.mp4 파일만 처리
        path = Path(event.src_path)
        if path.suffix == ".mp4" and "_video" in path.name:
            self.new_video_event = True

    def process_new_video(self, video_path: Path):
        """새 비디오 처리"""
        if str(video_path) in self.processed_videos:
            return False

        # 파일 쓰기 완료 대기
        time.sleep(0.5)

        frame = get_initial_frame_from_video(video_path)
        if frame is not None:
            self.initial_frames.append(frame)
            self.processed_videos.add(str(video_path))
            return True
        return False


def main():
    print("=" * 60)
    print("Initial Frame STD Monitor")
    print("=" * 60)

    # 가장 최근 데이터셋 폴더 찾기
    latest_dir = get_latest_dataset_dir()
    if latest_dir is None:
        print(f"No dataset found in {DATASETS_ROOT}")
        print("Waiting for dataset to be created...")
        while latest_dir is None:
            time.sleep(1)
            latest_dir = get_latest_dataset_dir()

    raw_dir = latest_dir / "raw_data"
    print(f"Dataset: {latest_dir.name}")
    print(f"Watching: {raw_dir}")
    print()
    print("Press 'q' to quit")
    print()

    # raw_data 폴더 생성 대기
    while not raw_dir.exists():
        time.sleep(0.5)

    cv2.namedWindow("Initial Frame STD", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Initial Frame STD", 640, 480)

    # 파일 감시 설정
    handler = VideoHandler()
    observer = Observer()
    observer.schedule(handler, str(raw_dir), recursive=False)
    observer.start()

    # 이미 존재하는 비디오 처리
    existing_videos = sorted(raw_dir.glob("episode_*_video.mp4"))
    for video_path in existing_videos:
        if handler.process_new_video(video_path):
            print(f"[{len(handler.initial_frames):3d}] Loaded: {video_path.name}")

    try:
        while True:
            # 새 비디오 이벤트 처리
            if handler.new_video_event:
                handler.new_video_event = False
                # 모든 새 비디오 처리
                video_files = sorted(raw_dir.glob("episode_*_video.mp4"))
                for video_path in video_files:
                    if handler.process_new_video(video_path):
                        print(f"[{len(handler.initial_frames):3d}] Added: {video_path.name}")

            # STD 이미지 계산 및 표시
            if len(handler.initial_frames) >= 2:
                std_img = compute_std_image(handler.initial_frames)
                if std_img is not None:
                    display_img = std_img.copy()
                    cv2.putText(display_img, f"Episodes: {len(handler.initial_frames)}",
                               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                    mean_std = np.mean(std_img)
                    cv2.putText(display_img, f"Mean STD: {mean_std:.1f}",
                               (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                    cv2.imshow("Initial Frame STD", display_img)
            else:
                h, w = 480, 640
                blank = np.zeros((h, w, 3), dtype=np.uint8)
                cv2.putText(blank, f"Waiting for episodes...",
                           (w//2 - 150, h//2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(blank, f"Current: {len(handler.initial_frames)} (need 2+)",
                           (w//2 - 130, h//2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                cv2.imshow("Initial Frame STD", blank)

            # 키 입력 확인 (100ms 대기)
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nStopped by user")

    finally:
        observer.stop()
        observer.join()
        cv2.destroyAllWindows()

        # 최종 STD 이미지 저장
        if len(handler.initial_frames) >= 2:
            std_img = compute_std_image(handler.initial_frames)
            if std_img is not None:
                output_path = raw_dir / "initial_frames_std.png"
                cv2.imwrite(str(output_path), std_img)
                print(f"\nFinal STD image saved: {output_path}")

        print(f"Total episodes processed: {len(handler.initial_frames)}")


if __name__ == "__main__":
    main()
