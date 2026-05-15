# -*- coding: utf-8 -*-
"""
=============================================================
  od_extraction.py
  AIS 宏观语义轨迹划分 — 虚拟门禁 O-D 提取系统
  ------------------------------------------------------------
  Step 1 : 构建虚拟门禁 GeoDataFrame + STRtree 空间索引
  Step 2 : 轨迹端点提取与向量化空间匹配
  Step 3 : O-D 标签构建、哈希分组与低频 O-D 降噪

  输入:
    data/processed/preprocessed_result.csv

  输出:
    data/results/od_stats_all.csv
    data/results/od_stats_cleaned.csv
    data/results/od_trajectory_labels.csv
    data/results/virtual_gates.geojson

  坐标系:
    EPSG:4326, WGS-84
=============================================================
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import LineString
from shapely.ops import substring

warnings.filterwarnings("ignore")


# ============================================================
# 项目路径与配置导入
# ============================================================

THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parent
PROJECT_ROOT = SRC_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config import (
        PREPROCESSED_FILE,
        RESULT_DIR,
        OD_LABEL_FILE,
        OD_STATS_ALL_FILE,
        OD_STATS_CLEANED_FILE,
        VIRTUAL_GATES_FILE,
        GATE_SEGMENT_DEG,
        MATCH_TOLERANCE_DEG,
        OD_MIN_TRAJ,
    )
except Exception as exc:
    raise RuntimeError(
        "无法导入 config.py。请确认 config.py 位于项目根目录：\n"
        "D:/file/3临时任务/AIS_Anomaly_Detection/config.py\n"
        "并且包含 PREPROCESSED_FILE、RESULT_DIR、OD_LABEL_FILE、"
        "OD_STATS_ALL_FILE、OD_STATS_CLEANED_FILE、VIRTUAL_GATES_FILE、"
        "GATE_SEGMENT_DEG、MATCH_TOLERANCE_DEG、OD_MIN_TRAJ。"
    ) from exc


# ============================================================
# 研究水域虚拟边界
# ============================================================

BOUNDARIES = {
    # key : (边界名, 起点(lon, lat), 终点(lon, lat))
    "W": ("West",  (103.60, 1.095), (103.60, 1.200)),
    "E": ("East",  (103.80, 1.095), (103.80, 1.200)),
    "N": ("North", (103.60, 1.200), (103.80, 1.200)),
    "S": ("South", (103.60, 1.095), (103.80, 1.095)),
}


# ============================================================
# 基础工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 60) -> str:
    return char * width


def _ensure_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"输入数据缺少必要字段: {missing}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一 OD 提取阶段所需字段名。

    目标字段:
      mmsi, mmsi_mark, acq_time, longitude, latitude
    """
    df = df.copy()

    rename_map = {}

    if "lon" in df.columns and "longitude" not in df.columns:
        rename_map["lon"] = "longitude"
    if "lat" in df.columns and "latitude" not in df.columns:
        rename_map["lat"] = "latitude"
    if "time" in df.columns and "acq_time" not in df.columns:
        rename_map["time"] = "acq_time"
    if "timestamp" in df.columns and "acq_time" not in df.columns:
        rename_map["timestamp"] = "acq_time"

    # 如果之前某些文件用 traj_id 表示轨迹段，这里兼容到 mmsi_mark
    if "traj_id" in df.columns and "mmsi_mark" not in df.columns:
        rename_map["traj_id"] = "mmsi_mark"

    if rename_map:
        df = df.rename(columns=rename_map)

    _ensure_columns(df, ["mmsi", "mmsi_mark", "acq_time", "longitude", "latitude"])

    df["acq_time"] = pd.to_datetime(df["acq_time"], errors="coerce")
    df = df.dropna(subset=["mmsi", "mmsi_mark", "acq_time", "longitude", "latitude"]).copy()

    df["longitude"] = df["longitude"].astype(float)
    df["latitude"] = df["latitude"].astype(float)

    return df


# ============================================================
# Step 1: 构建虚拟门禁系统
# ============================================================

def build_virtual_gates(
    boundaries: dict = BOUNDARIES,
    seg_deg: float = GATE_SEGMENT_DEG,
) -> gpd.GeoDataFrame:
    """
    将研究水域四条边界 LineString 等间距切分为虚拟门禁线段。

    Parameters
    ----------
    boundaries : dict
        {方位代码: (边界名称, 起点, 终点)}
    seg_deg : float
        门禁切分粒度，单位为经纬度度数。

    Returns
    -------
    GeoDataFrame
        字段: gate_id, boundary, geometry
    """
    records = []

    for code, (name, p_start, p_end) in boundaries.items():
        line = LineString([p_start, p_end])
        total_len = line.length

        n_segs = max(1, int(np.ceil(total_len / seg_deg)))
        step = total_len / n_segs

        for i in range(n_segs):
            seg = substring(
                line,
                start_dist=i * step,
                end_dist=(i + 1) * step,
            )

            gate_id = f"Gate_{code}_{i + 1:02d}"

            records.append(
                {
                    "gate_id": gate_id,
                    "boundary": name,
                    "geometry": seg,
                }
            )

    gdf_gates = gpd.GeoDataFrame(records, crs="EPSG:4326")

    # 预热空间索引
    _ = gdf_gates.sindex

    return gdf_gates


# ============================================================
# Step 2: 轨迹端点提取与空间匹配
# ============================================================

def extract_endpoints(df: pd.DataFrame) -> gpd.GeoDataFrame:
    """
    从预处理轨迹中提取每条 mmsi_mark 的起点和终点。

    Returns
    -------
    GeoDataFrame
        字段:
          mmsi_mark, mmsi, acq_time, role, geometry
    """
    df = normalize_columns(df)
    df = df.sort_values(["mmsi_mark", "acq_time"]).reset_index(drop=True)

    grp = df.groupby("mmsi_mark", sort=False)

    idx_first = grp["acq_time"].idxmin()
    idx_last = grp["acq_time"].idxmax()

    def _build_endpoint_gdf(idx_series: pd.Series, role: str) -> gpd.GeoDataFrame:
        rows = df.loc[idx_series.values].copy()
        rows["role"] = role

        geoms = gpd.points_from_xy(rows["longitude"], rows["latitude"])

        return gpd.GeoDataFrame(
            rows[["mmsi_mark", "mmsi", "acq_time", "role"]].reset_index(drop=True),
            geometry=geoms,
            crs="EPSG:4326",
        )

    gdf_origins = _build_endpoint_gdf(idx_first, "origin")
    gdf_dests = _build_endpoint_gdf(idx_last, "destination")

    gdf_endpoints = pd.concat([gdf_origins, gdf_dests], ignore_index=True)

    return gdf_endpoints


def match_endpoints_to_gates(
    gdf_endpoints: gpd.GeoDataFrame,
    gdf_gates: gpd.GeoDataFrame,
    tolerance_deg: float = MATCH_TOLERANCE_DEG,
) -> gpd.GeoDataFrame:
    """
    将轨迹端点匹配到最近的虚拟门禁线段。

    注意:
    在 EPSG:4326 下，max_distance 的单位是度。
    """
    if gdf_endpoints.empty:
        raise ValueError("端点 GeoDataFrame 为空，无法执行空间匹配。")

    if gdf_gates.empty:
        raise ValueError("门禁 GeoDataFrame 为空，无法执行空间匹配。")

    matched = gpd.sjoin_nearest(
        gdf_endpoints,
        gdf_gates[["gate_id", "boundary", "geometry"]],
        how="left",
        max_distance=tolerance_deg,
        distance_col="distance_deg",
    )

    matched = (
        matched.sort_values("distance_deg")
        .drop_duplicates(subset=["mmsi_mark", "role"], keep="first")
        .drop(columns=["index_right"], errors="ignore")
    )

    return matched


# ============================================================
# Step 3: O-D 标签构建与低频 O-D 过滤
# ============================================================

def build_od_labels(matched: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    将起点 / 终点 gate_id 透视为轨迹级 O-D 标签。
    """
    if matched.empty:
        raise ValueError("空间匹配结果为空，无法构建 OD 标签。")

    pivot = (
        matched.pivot_table(
            index="mmsi_mark",
            columns="role",
            values="gate_id",
            aggfunc="first",
        )
        .reset_index()
    )

    pivot.columns.name = None

    rename_map = {}

    if "origin" in pivot.columns:
        rename_map["origin"] = "Origin_Gate"

    if "destination" in pivot.columns:
        rename_map["destination"] = "Destination_Gate"

    pivot = pivot.rename(columns=rename_map)

    required_cols = ["Origin_Gate", "Destination_Gate"]
    _ensure_columns(pivot, required_cols)

    pivot = pivot.dropna(subset=required_cols).copy()

    pivot["od_pair"] = pivot["Origin_Gate"] + " → " + pivot["Destination_Gate"]

    return pivot


def od_grouping_and_filter(
    od_df: pd.DataFrame,
    min_traj: int = OD_MIN_TRAJ,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    按 od_pair 统计轨迹数量，并过滤低频 OD 对。
    """
    _ensure_columns(od_df, ["mmsi_mark", "Origin_Gate", "Destination_Gate", "od_pair"])

    od_stats = (
        od_df.groupby(["od_pair", "Origin_Gate", "Destination_Gate"])
        .agg(traj_count=("mmsi_mark", "count"))
        .reset_index()
        .sort_values("traj_count", ascending=False)
        .reset_index(drop=True)
    )

    od_cleaned = od_stats[od_stats["traj_count"] >= min_traj].copy()

    if not od_cleaned.empty:
        od_cleaned["rank"] = range(1, len(od_cleaned) + 1)

        total_matched = od_stats["traj_count"].sum()

        od_cleaned["coverage_pct"] = (
            od_cleaned["traj_count"] / total_matched * 100
        ).round(2)

        od_cleaned["cumulative_pct"] = od_cleaned["coverage_pct"].cumsum().round(2)
    else:
        od_cleaned["rank"] = []
        od_cleaned["coverage_pct"] = []
        od_cleaned["cumulative_pct"] = []

    return od_stats, od_cleaned


# ============================================================
# 输出辅助函数
# ============================================================

def print_top_od_table(od_cleaned: pd.DataFrame, top_k: int = 10) -> None:
    """
    打印 Top-K 主流 OD 模式。
    """
    if od_cleaned.empty:
        print("  [WARN] 没有满足阈值的主流 OD 对。")
        return

    top_k = min(top_k, len(od_cleaned))

    print(f"\n{_sep()}")
    print(f"  Top-{top_k} 主流 O-D 交通模式:")
    print(f"  {'排名':<5} {'O-D 对':<40} {'轨迹数':>8} {'占比%':>8} {'累计%':>8}")
    print(f"  {'─' * 5} {'─' * 40} {'─' * 8} {'─' * 8} {'─' * 8}")

    for _, row in od_cleaned.head(top_k).iterrows():
        print(
            f"  {int(row['rank']):<5} "
            f"{row['od_pair']:<40} "
            f"{int(row['traj_count']):>8,} "
            f"{row['coverage_pct']:>8.2f} "
            f"{row['cumulative_pct']:>8.2f}"
        )


# ============================================================
# 主管线
# ============================================================

def od_extraction_pipeline(
    df: pd.DataFrame,
    gate_segment_deg: float = GATE_SEGMENT_DEG,
    match_tolerance_deg: float = MATCH_TOLERANCE_DEG,
    od_min_traj: int = OD_MIN_TRAJ,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    """
    完整 O-D 提取管线。

    Returns
    -------
    od_stats : DataFrame
        完整 OD 统计表，包含低频噪声 OD。
    od_cleaned : DataFrame
        过滤后的主流 OD 统计表。
    od_traj_labeled : DataFrame
        每条轨迹的有效 OD 标签。
    gdf_gates : GeoDataFrame
        虚拟门禁几何。
    """
    df = normalize_columns(df)

    t_total = time.time()

    print(f"\n{'═' * 60}")
    print("  Virtual Gate O-D Extraction Pipeline")
    print(f"  {_ts()}")
    print(f"{'═' * 60}")

    n_pts = len(df)
    n_segs = df["mmsi_mark"].nunique()
    n_ships = df["mmsi"].nunique()

    print(f"\n{_sep()}")
    print("  [Load] 预处理轨迹数据")
    print(f"         轨迹点: {n_pts:,}")
    print(f"         航段数: {n_segs:,}")
    print(f"         船舶数: {n_ships:,}")

    # Step 1. 构建门禁
    print(f"\n{_sep()}")
    print("  [Step 1] 构建虚拟门禁系统")

    t0 = time.time()

    gdf_gates = build_virtual_gates(BOUNDARIES, gate_segment_deg)

    print(f"  {_ts()} ✓ 门禁构建完成 ({time.time() - t0:.3f}s)")
    print(
        f"         共 {len(gdf_gates)} 个门禁线段，"
        f"粒度 {gate_segment_deg}° (~{gate_segment_deg * 111:.1f} km)"
    )

    for bname, grp in gdf_gates.groupby("boundary"):
        print(f"         {bname:8s}: {len(grp):2d} 个门禁")

    # Step 2. 端点提取与空间匹配
    print(f"\n{_sep()}")
    print("  [Step 2] 轨迹端点提取与向量化空间匹配")

    t0 = time.time()

    print(f"  {_ts()} → 提取 {n_segs:,} 条轨迹的起点和终点")

    gdf_endpoints = extract_endpoints(df)

    n_endpoints = len(gdf_endpoints)

    print(f"         端点总数: {n_endpoints:,}")

    print(f"  {_ts()} → 最近门禁空间匹配，容差 {match_tolerance_deg}°")

    matched = match_endpoints_to_gates(
        gdf_endpoints=gdf_endpoints,
        gdf_gates=gdf_gates,
        tolerance_deg=match_tolerance_deg,
    )

    n_matched = matched["gate_id"].notna().sum()
    n_unmatched = n_endpoints - n_matched
    match_rate = n_matched / n_endpoints * 100 if n_endpoints > 0 else 0.0

    print(f"  {_ts()} ✓ 空间匹配完成 ({time.time() - t0:.2f}s)")
    print(f"         匹配成功: {n_matched:,} / {n_endpoints:,} ({match_rate:.1f}%)")
    print(f"         超容差未匹配: {n_unmatched:,} 个端点")

    print(f"  {_ts()} → 构建 O-D 标签")

    od_df = build_od_labels(matched)

    print(f"         完整 O-D 轨迹数: {len(od_df):,}")

    # Step 3. OD 分组与过滤
    print(f"\n{_sep()}")
    print(f"  [Step 3] O-D 分组与低频降噪，阈值 ≥ {od_min_traj} 条")

    t0 = time.time()

    od_stats, od_cleaned = od_grouping_and_filter(
        od_df=od_df,
        min_traj=od_min_traj,
    )

    n_od_raw = len(od_stats)
    n_od_clean = len(od_cleaned)
    n_od_noise = n_od_raw - n_od_clean

    n_traj_kept = od_cleaned["traj_count"].sum() if not od_cleaned.empty else 0
    n_traj_noise = (
        od_stats[od_stats["traj_count"] < od_min_traj]["traj_count"].sum()
        if not od_stats.empty
        else 0
    )

    coverage = n_traj_kept / len(od_df) * 100 if len(od_df) > 0 else 0.0

    print(f"  {_ts()} ✓ 分组降噪完成 ({time.time() - t0:.3f}s)")
    print(f"         原始 O-D 对: {n_od_raw:,}")
    print(f"         噪声 O-D 对: {n_od_noise:,}，共 {n_traj_noise:,} 条轨迹")
    print(f"         保留 O-D 对: {n_od_clean:,}，涵盖 {n_traj_kept:,} 条轨迹")
    print(f"         轨迹覆盖率: {coverage:.1f}%")

    print_top_od_table(od_cleaned, top_k=10)

    # 构建轨迹级 OD 标签，仅保留主流 OD 对
    valid_od_pairs = set(od_cleaned["od_pair"])

    od_traj_labeled = od_df[od_df["od_pair"].isin(valid_od_pairs)].copy()

    print(f"\n{_sep()}")
    print(f"  O-D 提取完成，总耗时: {time.time() - t_total:.2f}s")
    print(f"  有效 O-D 标签轨迹数: {len(od_traj_labeled):,}")

    return od_stats, od_cleaned, od_traj_labeled, gdf_gates


# ============================================================
# main
# ============================================================

def main(
    input_file: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, gpd.GeoDataFrame]:
    """
    OD 提取入口函数。

    默认读取:
      data/processed/preprocessed_result.csv

    默认输出:
      data/results/
    """
    input_path = Path(input_file) if input_file is not None else Path(PREPROCESSED_FILE)
    result_dir = Path(output_dir) if output_dir is not None else Path(RESULT_DIR)

    if not input_path.exists():
        raise FileNotFoundError(
            f"找不到预处理轨迹文件:\n{input_path}\n"
            "请先运行 preprocessing.py，生成 data/processed/preprocessed_result.csv。"
        )

    result_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{_ts()}] 正在读取预处理轨迹: {input_path}")

    df = pd.read_csv(input_path)
    df = normalize_columns(df)

    od_stats, od_cleaned, od_traj_labeled, gdf_gates = od_extraction_pipeline(df)

    # 默认输出路径来自 config.py
    path_all = Path(OD_STATS_ALL_FILE)
    path_clean = Path(OD_STATS_CLEANED_FILE)
    path_labels = Path(OD_LABEL_FILE)
    path_gates = Path(VIRTUAL_GATES_FILE)

    # 如果用户显式传了 output_dir，则使用该 output_dir 下的固定文件名
    if output_dir is not None:
        path_all = result_dir / "od_stats_all.csv"
        path_clean = result_dir / "od_stats_cleaned.csv"
        path_labels = result_dir / "od_trajectory_labels.csv"
        path_gates = result_dir / "virtual_gates.geojson"

    path_all.parent.mkdir(parents=True, exist_ok=True)
    path_clean.parent.mkdir(parents=True, exist_ok=True)
    path_labels.parent.mkdir(parents=True, exist_ok=True)
    path_gates.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{_sep()}")
    print("  [Output] 保存 O-D 提取结果")

    od_stats.to_csv(path_all, index=False, encoding="utf-8-sig")
    print(f"         od_stats_all.csv → {path_all}")

    od_cleaned.to_csv(path_clean, index=False, encoding="utf-8-sig")
    print(f"         od_stats_cleaned.csv → {path_clean}")

    od_traj_labeled.to_csv(path_labels, index=False, encoding="utf-8-sig")
    print(f"         od_trajectory_labels.csv → {path_labels}")

    gdf_gates.to_file(path_gates, driver="GeoJSON")
    print(f"         virtual_gates.geojson → {path_gates}")

    print(f"\n{'═' * 60}")
    print("  OD 提取管线执行完毕")
    print(f"{'═' * 60}\n")

    return od_stats, od_cleaned, od_traj_labeled, gdf_gates


if __name__ == "__main__":
    main()