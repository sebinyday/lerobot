#!/usr/bin/env python3
"""
여러 LeRobot 데이터셋(pushT)을 하나로 병합

- data parquet: episode_index, index 재번호 (원본 arrow 스키마 보존)
- episode metadata: episode_index, dataset_from/to_index, video file_index 재번호
- video: 각 소스의 file-000.mp4 -> file-000.mp4, file-001.mp4, ... 로 복사
- raw_data: episode 번호 재번호하여 복사
- meta: info.json, stats.json, tasks.parquet 병합

Usage:
    python merge_datasets.py
"""

import json
import shutil
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np
from datetime import datetime


# =====================
# Config
# =====================
SOURCE_DIRS = [
    Path("/home/sebin/lerobot_datasets/pushT_20260203_1947_40"),
    Path("/home/sebin/lerobot_datasets/pushT_20260204_1243_40"),
    Path("/home/sebin/lerobot_datasets/pushT_20260204_1511_40"),
    Path("/home/sebin/lerobot_datasets/pushT_20260204_1825_28"),
]

TIMESTAMP = datetime.now().strftime('%Y%m%d_%H%M')
OUTPUT_PATH = Path(f"/home/sebin/lerobot_datasets/pushT_{TIMESTAMP}_merged")


def merge_stats_list(list1, list2, w1, w2, mode):
    result = []
    for a, b in zip(list1, list2):
        if mode == "min":
            result.append(min(a, b))
        elif mode == "max":
            result.append(max(a, b))
        elif mode == "mean":
            result.append((a * w1 + b * w2) / (w1 + w2))
        elif mode == "std":
            result.append(((w1 * a**2 + w2 * b**2) / (w1 + w2)) ** 0.5)
        elif mode == "count":
            result.append(a + b)
    return result


def merge_stats(stats_list, frames_list):
    merged = json.loads(json.dumps(stats_list[0]))
    total_frames = frames_list[0]
    for i in range(1, len(stats_list)):
        s2 = stats_list[i]
        w1, w2 = total_frames, frames_list[i]
        for key in merged:
            if key not in s2:
                continue
            for stat_type in merged[key]:
                if stat_type not in s2[key]:
                    continue
                try:
                    merged[key][stat_type] = merge_stats_list(
                        merged[key][stat_type], s2[key][stat_type], w1, w2, stat_type
                    )
                except Exception:
                    pass
        total_frames += w2
    return merged


def main():
    print("=" * 60)
    print("LeRobot Dataset Merger (4 -> 1)")
    print("=" * 60)

    if OUTPUT_PATH.exists():
        print(f"\n[WARNING] Removing existing: {OUTPUT_PATH}")
        shutil.rmtree(OUTPUT_PATH)

    # 소스 정보 로드
    sources = []
    for sp in SOURCE_DIRS:
        info = json.load(open(sp / "meta" / "info.json"))
        sources.append({"path": sp, "episodes": info["total_episodes"], "frames": info["total_frames"], "info": info})
        print(f"  {sp.name}: {info['total_episodes']} episodes, {info['total_frames']} frames")

    total_episodes = sum(s["episodes"] for s in sources)
    total_frames = sum(s["frames"] for s in sources)
    print(f"\nTotal: {total_episodes} episodes, {total_frames} frames")
    print(f"Output: {OUTPUT_PATH}\n")

    # 출력 폴더 구조 생성
    OUTPUT_PATH.mkdir(parents=True)
    (OUTPUT_PATH / "data" / "chunk-000").mkdir(parents=True)
    (OUTPUT_PATH / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (OUTPUT_PATH / "videos" / "observation.images.realsense" / "chunk-000").mkdir(parents=True)
    (OUTPUT_PATH / "raw_data").mkdir(parents=True)

    # =====================
    # 1. Data parquet 병합 (pyarrow 스키마 보존)
    # =====================
    print("[1/6] Merging data parquet...")

    # 원본 스키마 저장
    ref_table = pq.read_table(sources[0]["path"] / "data" / "chunk-000" / "file-000.parquet")
    original_schema = ref_table.schema

    tables = []
    ep_offset = 0
    idx_offset = 0

    for src in sources:
        t = pq.read_table(src["path"] / "data" / "chunk-000" / "file-000.parquet")

        # episode_index, index 컬럼만 조정
        ep_col = pa.compute.add(t.column("episode_index"), ep_offset)
        idx_col = pa.compute.add(t.column("index"), idx_offset)
        t = t.set_column(t.schema.get_field_index("episode_index"), "episode_index", ep_col)
        t = t.set_column(t.schema.get_field_index("index"), "index", idx_col)

        tables.append(t)
        print(f"  {src['path'].name}: {len(t)} rows (ep +{ep_offset}, idx +{idx_offset})")
        ep_offset += src["episodes"]
        idx_offset += src["frames"]

    merged_table = pa.concat_tables(tables)
    # 원본 스키마 metadata 복원
    merged_table = merged_table.replace_schema_metadata(original_schema.metadata)
    pq.write_table(merged_table, OUTPUT_PATH / "data" / "chunk-000" / "file-000.parquet")
    print(f"  Merged: {len(merged_table)} rows")
    print(f"  Schema preserved: {merged_table.schema.names}\n")

    # =====================
    # 2. Episode metadata 병합 (pyarrow 스키마 보존)
    # =====================
    print("[2/6] Merging episode metadata...")
    ref_ep_table = pq.read_table(sources[0]["path"] / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    ep_schema = ref_ep_table.schema

    ep_tables = []
    ep_offset = 0
    idx_offset = 0

    for file_idx, src in enumerate(sources):
        t = pq.read_table(src["path"] / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
        df = t.to_pandas()

        df["episode_index"] = df["episode_index"] + ep_offset
        df["dataset_from_index"] = df["dataset_from_index"] + idx_offset
        df["dataset_to_index"] = df["dataset_to_index"] + idx_offset
        df["videos/observation.images.realsense/file_index"] = file_idx
        df["data/file_index"] = 0
        df["data/chunk_index"] = 0
        df["videos/observation.images.realsense/chunk_index"] = 0
        df["meta/episodes/file_index"] = 0
        df["meta/episodes/chunk_index"] = 0

        # episode_index 관련 stats 보정
        if "stats/episode_index/min" in df.columns:
            for col in ["min", "max", "mean", "q01", "q10", "q50", "q90", "q99"]:
                full_col = f"stats/episode_index/{col}"
                if full_col in df.columns:
                    df[full_col] = df[full_col] + ep_offset

        # index 관련 stats 보정
        if "stats/index/min" in df.columns:
            for col in ["min", "max", "mean", "q01", "q10", "q50", "q90", "q99"]:
                full_col = f"stats/index/{col}"
                if full_col in df.columns:
                    df[full_col] = df[full_col] + idx_offset

        # 원본 스키마로 복원
        new_t = pa.Table.from_pandas(df, preserve_index=False, schema=ep_schema)
        ep_tables.append(new_t)

        print(f"  {src['path'].name}: {len(df)} episodes (ep +{ep_offset}, video file={file_idx})")
        ep_offset += src["episodes"]
        idx_offset += src["frames"]

    merged_ep = pa.concat_tables(ep_tables)
    pq.write_table(merged_ep, OUTPUT_PATH / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    print(f"  Merged: {len(merged_ep)} episodes\n")

    # =====================
    # 3. Video 파일 복사
    # =====================
    print("[3/6] Copying video files...")
    for file_idx, src in enumerate(sources):
        src_video = src["path"] / "videos" / "observation.images.realsense" / "chunk-000" / "file-000.mp4"
        dst_video = OUTPUT_PATH / "videos" / "observation.images.realsense" / "chunk-000" / f"file-{file_idx:03d}.mp4"
        shutil.copy2(src_video, dst_video)
        print(f"  {src['path'].name} -> file-{file_idx:03d}.mp4")

    # =====================
    # 4. raw_data 복사
    # =====================
    print("\n[4/6] Copying raw_data...")
    ep_offset = 0
    for src in sources:
        src_raw = src["path"] / "raw_data"
        if not src_raw.exists():
            ep_offset += src["episodes"]
            continue
        for local_ep in range(src["episodes"]):
            global_ep = local_ep + ep_offset
            for suffix in [".csv", "_video.mp4"]:
                sf = src_raw / f"episode_{local_ep:06d}{suffix}"
                df_ = OUTPUT_PATH / "raw_data" / f"episode_{global_ep:06d}{suffix}"
                if sf.exists():
                    shutil.copy2(sf, df_)
        print(f"  {src['path'].name}: ep {ep_offset}~{ep_offset + src['episodes'] - 1}")
        ep_offset += src["episodes"]

    # =====================
    # 5. tasks.parquet 복사
    # =====================
    print(f"\n[5/6] Copying tasks.parquet...")
    shutil.copy2(sources[0]["path"] / "meta" / "tasks.parquet", OUTPUT_PATH / "meta" / "tasks.parquet")

    # =====================
    # 6. info.json + stats.json
    # =====================
    print("\n[6/6] Creating info.json and stats.json...")
    merged_info = sources[0]["info"].copy()
    merged_info["total_episodes"] = total_episodes
    merged_info["total_frames"] = total_frames
    merged_info["splits"]["train"] = f"0:{total_episodes}"
    with open(OUTPUT_PATH / "meta" / "info.json", "w") as f:
        json.dump(merged_info, f, indent=4)

    stats_list = [json.load(open(s["path"] / "meta" / "stats.json")) for s in sources]
    frames_list = [s["frames"] for s in sources]
    merged_stats = merge_stats(stats_list, frames_list)
    with open(OUTPUT_PATH / "meta" / "stats.json", "w") as f:
        json.dump(merged_stats, f, indent=4)

    print(f"  info.json: {total_episodes} episodes, {total_frames} frames")

    print()
    print("=" * 60)
    print("Merge Complete!")
    print("=" * 60)
    print(f"Output: {OUTPUT_PATH}")
    print(f"  Episodes: {total_episodes}")
    print(f"  Frames:   {total_frames}")


if __name__ == "__main__":
    main()
