#!/usr/bin/env python3
"""
특정 에피소드를 삭제하고 re-indexing (pyarrow 스키마 보존)

Usage:
    python remove_episodes.py
"""

import json
import shutil
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc
import numpy as np


# =====================
# Config
# =====================
DATASET_PATH = Path("/home/sebin/lerobot_datasets/pushT_20260204_2026_148-episodes")
EPISODES_TO_REMOVE = [22, 28, 33, 35, 36, 84, 91, 131, 136, 143]  # 40초 초과 에피소드


def main():
    print("=" * 60)
    print("Remove Episodes & Re-index")
    print("=" * 60)
    print(f"Dataset: {DATASET_PATH.name}")
    print(f"Remove: {EPISODES_TO_REMOVE}")
    print()

    # =====================
    # 1. Data parquet 처리 (pyarrow native)
    # =====================
    print("[1/5] Processing data parquet...")
    table = pq.read_table(DATASET_PATH / "data" / "chunk-000" / "file-000.parquet")
    original_schema = table.schema
    original_rows = len(table)

    # 삭제할 에피소드 필터링
    ep_col = table.column("episode_index")
    keep_mask = pc.invert(pc.is_in(ep_col, value_set=pa.array(EPISODES_TO_REMOVE, type=pa.int64())))
    table = table.filter(keep_mask)
    print(f"  Removed {original_rows - len(table)} frames ({original_rows} -> {len(table)})")

    # episode_index re-mapping
    old_episodes = sorted(pc.unique(table.column("episode_index")).to_pylist())
    ep_remap = {old: new for new, old in enumerate(old_episodes)}

    # pyarrow로 re-mapping 적용
    old_ep_arr = table.column("episode_index").to_pylist()
    new_ep_arr = pa.array([ep_remap[e] for e in old_ep_arr], type=pa.int64())
    table = table.set_column(table.schema.get_field_index("episode_index"), "episode_index", new_ep_arr)

    # index 재번호 (0부터 연속)
    new_idx_arr = pa.array(range(len(table)), type=pa.int64())
    table = table.set_column(table.schema.get_field_index("index"), "index", new_idx_arr)

    # 원본 스키마 metadata 보존
    table = table.replace_schema_metadata(original_schema.metadata)
    pq.write_table(table, DATASET_PATH / "data" / "chunk-000" / "file-000.parquet")
    print(f"  Re-indexed: {len(old_episodes)} episodes (0~{len(old_episodes)-1})")

    # 에피소드별 프레임 범위 계산 (episode metadata 보정용)
    ep_ranges = {}
    for new_ep in range(len(old_episodes)):
        mask = pc.equal(table.column("episode_index"), new_ep)
        indices = table.filter(mask).column("index")
        ep_ranges[new_ep] = (pc.min(indices).as_py(), pc.max(indices).as_py() + 1)

    # =====================
    # 2. Episode metadata 처리
    # =====================
    print("\n[2/5] Processing episode metadata...")
    ep_table = pq.read_table(DATASET_PATH / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    ep_schema = ep_table.schema

    # pandas에서 처리 (컬럼이 많아서)
    df_ep = ep_table.to_pandas()
    df_ep = df_ep[~df_ep["episode_index"].isin(EPISODES_TO_REMOVE)].copy()
    df_ep["episode_index"] = df_ep["episode_index"].map(ep_remap)

    # dataset_from/to_index 재계산
    for new_ep in range(len(old_episodes)):
        mask = df_ep["episode_index"] == new_ep
        from_idx, to_idx = ep_ranges[new_ep]
        df_ep.loc[mask, "dataset_from_index"] = from_idx
        df_ep.loc[mask, "dataset_to_index"] = to_idx

    # episode_index per-episode stats 보정 (값은 [float] 형태의 1-element array)
    if "stats/episode_index/min" in df_ep.columns:
        for new_ep in range(len(old_episodes)):
            mask = df_ep["episode_index"] == new_ep
            for col in ["min", "max", "mean", "q01", "q10", "q50", "q90", "q99"]:
                full_col = f"stats/episode_index/{col}"
                if full_col in df_ep.columns:
                    df_ep.loc[mask, full_col] = df_ep.loc[mask, full_col].apply(lambda _: np.array([float(new_ep)]))

    # index per-episode stats 보정 (값은 [float] 형태의 1-element array)
    if "stats/index/min" in df_ep.columns:
        for new_ep in range(len(old_episodes)):
            mask = df_ep["episode_index"] == new_ep
            from_idx, to_idx = ep_ranges[new_ep]
            mean_idx = (from_idx + to_idx - 1) / 2.0
            for col, val in [("min", from_idx), ("max", to_idx - 1), ("mean", mean_idx),
                             ("q01", from_idx), ("q10", from_idx), ("q50", mean_idx),
                             ("q90", to_idx - 1), ("q99", to_idx - 1)]:
                full_col = f"stats/index/{col}"
                if full_col in df_ep.columns:
                    df_ep.loc[mask, full_col] = df_ep.loc[mask, full_col].apply(lambda _, v=val: np.array([float(v)]))

    df_ep = df_ep.reset_index(drop=True)
    new_ep_table = pa.Table.from_pandas(df_ep, preserve_index=False, schema=ep_schema)
    pq.write_table(new_ep_table, DATASET_PATH / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    print(f"  Episodes: {len(df_ep)}")

    # =====================
    # 3. raw_data 재번호
    # =====================
    print("\n[3/5] Re-indexing raw_data...")
    raw_dir = DATASET_PATH / "raw_data"
    tmp_dir = DATASET_PATH / "raw_data_tmp"
    tmp_dir.mkdir(exist_ok=True)

    for old_ep in sorted(ep_remap.keys()):
        new_ep = ep_remap[old_ep]
        for suffix in [".csv", "_video.mp4"]:
            src = raw_dir / f"episode_{old_ep:06d}{suffix}"
            dst = tmp_dir / f"episode_{new_ep:06d}{suffix}"
            if src.exists():
                shutil.copy2(src, dst)

    shutil.rmtree(raw_dir)
    tmp_dir.rename(raw_dir)

    csv_count = len(list(raw_dir.glob("*.csv")))
    vid_count = len(list(raw_dir.glob("*_video.mp4")))
    print(f"  CSV: {csv_count}, Video: {vid_count}")

    # =====================
    # 4. info.json 업데이트
    # =====================
    print("\n[4/5] Updating info.json...")
    info = json.load(open(DATASET_PATH / "meta" / "info.json"))
    info["total_episodes"] = len(old_episodes)
    info["total_frames"] = len(table)
    info["splits"]["train"] = f"0:{len(old_episodes)}"
    with open(DATASET_PATH / "meta" / "info.json", "w") as f:
        json.dump(info, f, indent=4)
    print(f"  Episodes: {len(old_episodes)}, Frames: {len(table)}")

    # =====================
    # 5. stats.json 유지
    # =====================
    print("\n[5/5] stats.json kept as-is (approximation)")

    print()
    print("=" * 60)
    print("Done!")
    print("=" * 60)
    print(f"Removed episodes: {EPISODES_TO_REMOVE}")
    print(f"Remaining: {len(old_episodes)} episodes, {len(table)} frames")


if __name__ == "__main__":
    main()
