# -*- coding: utf-8 -*-
"""
=============================================================
  preprocessing.py
  AIS 轨迹预处理管线 — 论文级四阶段重构版
  ------------------------------------------------------------
  Step 1: 异常值剔除
          1a. 目标水域边界过滤
          1b. SOG < 1 节锚泊 / 停泊数据过滤
          1c. 向量化 Haversine 计算邻点航速，剔除超 30 节飞点

  Step 2: 轨迹切割
          以 MMSI 分组，时间间隙 > 30 min 或空间跨度 > 5 nm
          判定为轨迹断点，生成独立航段 mmsi_mark

  Step 3: 航段过滤
          点数 < 20 或总距离 < 5 nm 的碎片航段剔除

  Step 4: 球面运动学重采样
          统一时间分辨率为 3 分钟，在已切割的合法子段内插值，
          禁止跨断点连线，消除 AIS 时间异构性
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
        RAW_FILE,
        PREPROCESSED_FILE,
        LON_MIN,
        LON_MAX,
        LAT_MIN,
        LAT_MAX,
        SOG_MIN,
        MAX_SPEED,
        TIME_GAP_MIN,
        DIST_GAP_NM,
        MIN_POINTS,
        MIN_DIST_NM,
        RESAMPLE_INTERVAL_SEC,
        RANDOM_SEED,
    )
except Exception as exc:
    raise RuntimeError(
        "无法导入 config.py。请确认 config.py 位于项目根目录：\n"
        "D:/file/3临时任务/AIS_Anomaly_Detection/config.py\n"
        "并且包含 RAW_FILE、PREPROCESSED_FILE 及预处理参数。"
    ) from exc


# ============================================================
# 运行模式
# ============================================================

TEST_MODE = False
SAMPLE_MMSI_COUNT = 5


# ============================================================
# 基础工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 60) -> str:
    return char * width


def _ensure_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    """检查必要字段是否存在。"""
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"输入数据缺少必要字段: {missing}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一字段命名。

    目标字段：
      mmsi, acq_time, longitude, latitude, speed, cog, true_head
    """
    df = df.copy()

    rename_map = {}

    # 常见经纬度字段兼容
    if "lon" in df.columns and "longitude" not in df.columns:
        rename_map["lon"] = "longitude"
    if "lat" in df.columns and "latitude" not in df.columns:
        rename_map["lat"] = "latitude"

    # 时间字段兼容
    if "time" in df.columns and "acq_time" not in df.columns:
        rename_map["time"] = "acq_time"
    if "timestamp" in df.columns and "acq_time" not in df.columns:
        rename_map["timestamp"] = "acq_time"

    # 速度字段兼容：后续统一使用 speed
    if "sog" in df.columns and "speed" not in df.columns:
        rename_map["sog"] = "speed"

    # 航向字段兼容
    if "course" in df.columns and "cog" not in df.columns:
        rename_map["course"] = "cog"
    if "heading" in df.columns and "true_head" not in df.columns:
        rename_map["heading"] = "true_head"

    if rename_map:
        df = df.rename(columns=rename_map)

    _ensure_columns(df, ["mmsi", "acq_time", "longitude", "latitude"])

    df["acq_time"] = pd.to_datetime(df["acq_time"], errors="coerce")
    df = df.dropna(subset=["mmsi", "acq_time", "longitude", "latitude"]).copy()

    df["longitude"] = df["longitude"].astype(float)
    df["latitude"] = df["latitude"].astype(float)

    if "speed" in df.columns:
        df["speed"] = pd.to_numeric(df["speed"], errors="coerce")

    if "cog" in df.columns:
        df["cog"] = pd.to_numeric(df["cog"], errors="coerce") % 360.0

    if "true_head" in df.columns:
        df["true_head"] = pd.to_numeric(df["true_head"], errors="coerce") % 360.0

    return df


def haversine_vectorized(lon1, lat1, lon2, lat2) -> np.ndarray:
    """
    向量化 Haversine 公式，计算球面两点距离，单位为海里。
    """
    lon1 = np.asarray(lon1, dtype=float)
    lat1 = np.asarray(lat1, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)

    lon1r, lat1r, lon2r, lat2r = map(np.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2r - lon1r
    dlat = lat2r - lat1r

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2.0) ** 2
    )

    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

    # 地球半径 6371 km，1 海里 = 1.852 km
    return c * 6371.0 / 1.852


def bearing_deg(lon1, lat1, lon2, lat2) -> np.ndarray:
    """
    计算从点 1 到点 2 的初始方位角，单位为度，范围 [0, 360)。
    """
    lon1r, lat1r, lon2r, lat2r = map(np.radians, [lon1, lat1, lon2, lat2])

    dlon = lon2r - lon1r

    x = np.sin(dlon) * np.cos(lat2r)
    y = (
        np.cos(lat1r) * np.sin(lat2r)
        - np.sin(lat1r) * np.cos(lat2r) * np.cos(dlon)
    )

    brg = np.degrees(np.arctan2(x, y))
    return brg % 360.0


# ============================================================
# Step 1: 异常值剔除
# ============================================================

def step1_remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    三级异常剔除：
      1. 目标水域边界过滤；
      2. 低速锚泊 / 停泊点过滤；
      3. 邻点推算航速飞点过滤。
    """
    n0 = len(df)

    print(f"\n{_sep()}")
    print(f"[Step 1] 异常值剔除  原始点数: {n0:,}")
    print(_sep())

    # 1a. 空间范围过滤
    in_region = (
        (df["longitude"] >= LON_MIN)
        & (df["longitude"] <= LON_MAX)
        & (df["latitude"] >= LAT_MIN)
        & (df["latitude"] <= LAT_MAX)
    )

    df = df[in_region].copy()

    print(
        f"  1a 水域边界过滤: 保留 {len(df):,} 条，"
        f"剔除 {n0 - len(df):,} 条"
    )

    # 1b. 低速过滤
    n_before = len(df)

    if "speed" in df.columns:
        df = df[df["speed"] >= SOG_MIN].copy()
        print(
            f"  1b speed < {SOG_MIN} 节过滤: 保留 {len(df):,} 条，"
            f"剔除 {n_before - len(df):,} 条"
        )
    else:
        print("  [WARN] 未找到 speed/sog 字段，跳过低速过滤。")

    # 1c. 飞点过滤
    df = df.sort_values(["mmsi", "acq_time"]).reset_index(drop=True)

    df["_p_lon"] = df.groupby("mmsi")["longitude"].shift(1)
    df["_p_lat"] = df.groupby("mmsi")["latitude"].shift(1)
    df["_p_time"] = df.groupby("mmsi")["acq_time"].shift(1)

    dt_hr = (df["acq_time"] - df["_p_time"]).dt.total_seconds() / 3600.0

    dist_nm = haversine_vectorized(
        df["_p_lon"],
        df["_p_lat"],
        df["longitude"],
        df["latitude"],
    )

    df["_calc_speed"] = dist_nm / dt_hr.replace(0, np.nan)

    n_before = len(df)

    # 首点 _calc_speed 为 NaN，不剔除
    df = df[df["_calc_speed"].fillna(0) <= MAX_SPEED].copy()

    print(
        f"  1c 飞点过滤: 推算航速 > {MAX_SPEED} 节，"
        f"保留 {len(df):,} 条，剔除 {n_before - len(df):,} 条"
    )

    df = df.drop(
        columns=["_p_lon", "_p_lat", "_p_time", "_calc_speed"],
        errors="ignore",
    )

    print(
        f"  Step 1 完成: {n0:,} → {len(df):,} 条，"
        f"共剔除 {n0 - len(df):,} 条"
    )

    return df.reset_index(drop=True)


# ============================================================
# Step 2: 轨迹切割
# ============================================================

def step2_segment_trajectories(df: pd.DataFrame) -> pd.DataFrame:
    """
    基于 MMSI、时间间隔和空间间隔进行轨迹切割。
    """
    print(f"\n{_sep()}")
    print("[Step 2] 轨迹切割")
    print(f"  时间阈值: {TIME_GAP_MIN} min")
    print(f"  空间阈值: {DIST_GAP_NM} nm")
    print(_sep())

    df = df.sort_values(["mmsi", "acq_time"]).reset_index(drop=True)

    dt_min = df.groupby("mmsi")["acq_time"].diff().dt.total_seconds() / 60.0

    p_lon = df.groupby("mmsi")["longitude"].shift(1)
    p_lat = df.groupby("mmsi")["latitude"].shift(1)

    dd_nm = haversine_vectorized(
        p_lon,
        p_lat,
        df["longitude"],
        df["latitude"],
    )

    is_break = (
        (df["mmsi"] != df["mmsi"].shift(1))
        | (dt_min > TIME_GAP_MIN)
        | (np.nan_to_num(dd_nm, nan=0.0) > DIST_GAP_NM)
    )

    df["mmsi_mark"] = is_break.cumsum().astype(int)

    print(
        f"  切割完成: {df['mmsi'].nunique():,} 艘船 "
        f"→ {df['mmsi_mark'].nunique():,} 条原始航段"
    )

    return df


# ============================================================
# Step 3: 航段过滤
# ============================================================

def step3_filter_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    过滤点数过少或航程过短的碎片航段。
    """
    print(f"\n{_sep()}")
    print(
        f"[Step 3] 航段过滤  "
        f"点数 < {MIN_POINTS} 或距离 < {MIN_DIST_NM} nm"
    )
    print(_sep())

    df = df.sort_values(["mmsi_mark", "acq_time"]).reset_index(drop=True)

    df["_p_lon"] = df.groupby("mmsi_mark")["longitude"].shift(1)
    df["_p_lat"] = df.groupby("mmsi_mark")["latitude"].shift(1)

    df["_seg_d"] = haversine_vectorized(
        df["_p_lon"],
        df["_p_lat"],
        df["longitude"],
        df["latitude"],
    )

    seg_stats = df.groupby("mmsi_mark").agg(
        point_count=("mmsi", "count"),
        total_dist_nm=("_seg_d", "sum"),
    )

    valid_mask = (
        (seg_stats["point_count"] >= MIN_POINTS)
        & (seg_stats["total_dist_nm"] >= MIN_DIST_NM)
    )

    valid_marks = seg_stats[valid_mask].index

    n_before = df["mmsi_mark"].nunique()

    df = df[df["mmsi_mark"].isin(valid_marks)].copy()

    n_after = df["mmsi_mark"].nunique()

    df = df.drop(columns=["_p_lon", "_p_lat", "_seg_d"], errors="ignore")

    print(
        f"  过滤完成: {n_before:,} 条航段 → {n_after:,} 条，"
        f"剔除 {n_before - n_after:,} 条碎片航段"
    )
    print(f"  保留轨迹点: {len(df):,} 条")

    return df.reset_index(drop=True)


# ============================================================
# Step 4: 球面运动学重采样
# ============================================================

def _interp_angle(angle_arr: np.ndarray, t_orig: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """
    利用 sin/cos 分解实现循环角度插值。
    """
    rad = np.radians(angle_arr)
    sin_i = np.interp(t_new, t_orig, np.sin(rad))
    cos_i = np.interp(t_new, t_orig, np.cos(rad))
    return np.degrees(np.arctan2(sin_i, cos_i)) % 360.0


def _kinematic_interp_subsegment(
    sub_grp: pd.DataFrame,
    t0: pd.Timestamp,
    interval_hr: float,
) -> pd.DataFrame:
    """
    对单个合法子段执行球面运动学插值。
    """
    if len(sub_grp) < 2:
        return pd.DataFrame()

    elapsed = (sub_grp["acq_time"] - t0).dt.total_seconds().values / 3600.0

    lons = sub_grp["longitude"].values.astype(float)
    lats = sub_grp["latitude"].values.astype(float)

    t_start = elapsed[0]
    t_end = elapsed[-1]

    grid = np.arange(t_start, t_end + 1e-9, interval_hr)

    if len(grid) == 0:
        return pd.DataFrame()

    # 经纬度转单位球面坐标
    lat_r = np.radians(lats)
    lon_r = np.radians(lons)

    cx = np.cos(lat_r) * np.cos(lon_r)
    cy = np.cos(lat_r) * np.sin(lon_r)
    cz = np.sin(lat_r)

    cx_i = np.interp(grid, elapsed, cx)
    cy_i = np.interp(grid, elapsed, cy)
    cz_i = np.interp(grid, elapsed, cz)

    norm = np.sqrt(cx_i ** 2 + cy_i ** 2 + cz_i ** 2)
    norm = np.where(norm < 1e-12, 1.0, norm)

    cx_i /= norm
    cy_i /= norm
    cz_i /= norm

    lat_i = np.degrees(np.arcsin(np.clip(cz_i, -1.0, 1.0)))
    lon_i = np.degrees(np.arctan2(cy_i, cx_i))

    # 根据插值后的相邻点计算运动学 COG
    cog_i = np.zeros(len(grid))

    if len(grid) > 1:
        brg_seg = bearing_deg(
            lon_i[:-1],
            lat_i[:-1],
            lon_i[1:],
            lat_i[1:],
        )

        cog_i[:-1] = brg_seg
        cog_i[-1] = brg_seg[-1]
    elif "cog" in sub_grp.columns and not sub_grp["cog"].isna().all():
        cog_i[0] = float(sub_grp["cog"].iloc[0])
    else:
        cog_i[0] = 0.0

    res = pd.DataFrame(
        {
            "mmsi": sub_grp["mmsi"].iloc[0],
            "mmsi_mark": sub_grp["mmsi_mark"].iloc[0],
            "longitude": lon_i,
            "latitude": lat_i,
            "acq_time": pd.to_datetime(t0) + pd.to_timedelta(grid * 3600, unit="s"),
            "cog": cog_i,
        }
    )

    if "true_head" in sub_grp.columns and not sub_grp["true_head"].isna().all():
        res["true_head"] = _interp_angle(
            sub_grp["true_head"].values.astype(float),
            elapsed,
            grid,
        )

    if "speed" in sub_grp.columns:
        res["speed"] = np.interp(
            grid,
            elapsed,
            sub_grp["speed"].values.astype(float),
        )

    return res


def step4_kinematic_resample(
    df: pd.DataFrame,
    interval_sec: int = RESAMPLE_INTERVAL_SEC,
) -> pd.DataFrame:
    """
    对所有合法航段执行球面运动学重采样。
    """
    print(f"\n{_sep()}")
    print(
        f"[Step 4] 球面运动学重采样 "
        f"间隔 {interval_sec} s = {interval_sec // 60} min"
    )
    print(_sep())

    interval_hr = interval_sec / 3600.0

    all_res = []

    for mark, grp in df.groupby("mmsi_mark"):
        grp = grp.sort_values("acq_time").reset_index(drop=True)

        if len(grp) < 2:
            continue

        t0 = grp["acq_time"].iloc[0]

        elapsed = (grp["acq_time"] - t0).dt.total_seconds().values / 3600.0

        dt_arr = np.diff(elapsed)

        dd_arr = haversine_vectorized(
            grp["longitude"].values[:-1],
            grp["latitude"].values[:-1],
            grp["longitude"].values[1:],
            grp["latitude"].values[1:],
        )

        is_inner_break = (
            (dt_arr > TIME_GAP_MIN / 60.0)
            | (dd_arr > DIST_GAP_NM)
        )

        break_pos = np.where(is_inner_break)[0] + 1

        sub_starts = np.concatenate(([0], break_pos))
        sub_ends = np.concatenate((break_pos, [len(grp)]))

        for s, e in zip(sub_starts, sub_ends):
            sub = grp.iloc[s:e].copy()
            res = _kinematic_interp_subsegment(sub, t0, interval_hr)

            if not res.empty:
                all_res.append(res)

    if not all_res:
        print("  [WARN] 重采样结果为空。")
        return pd.DataFrame()

    df_out = pd.concat(all_res, ignore_index=True)

    print(
        f"  重采样完成: {df['mmsi_mark'].nunique():,} 条航段 "
        f"→ {len(df_out):,} 个等间距采样点"
    )

    return df_out


# ============================================================
# 主管线
# ============================================================

def ais_preprocessing_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    完整四阶段 AIS 轨迹预处理管线。
    """
    df = normalize_columns(df)

    n0 = len(df)

    print(f"\n{'=' * 60}")
    print("  AIS 预处理管线启动")
    print(f"  输入轨迹点: {n0:,}")
    print(f"  船舶数量: {df['mmsi'].nunique():,}")
    print(f"{'=' * 60}")

    df = step1_remove_outliers(df)

    if df.empty:
        print("[WARN] Step 1 后数据为空。")
        return df

    df = step2_segment_trajectories(df)

    if df.empty:
        print("[WARN] Step 2 后数据为空。")
        return df

    df = step3_filter_segments(df)

    if df.empty:
        print("[WARN] Step 3 后数据为空。")
        return df

    df_final = step4_kinematic_resample(df, RESAMPLE_INTERVAL_SEC)

    expected_cols = [
        "mmsi",
        "acq_time",
        "mmsi_mark",
        "longitude",
        "latitude",
        "cog",
        "speed",
        "true_head",
    ]

    if df_final.empty:
        print("[WARN] 管线输出为空，请检查数据与参数。")
        return pd.DataFrame(columns=expected_cols)

    df_final = df_final[[c for c in expected_cols if c in df_final.columns]]
    df_final = df_final.sort_values(["mmsi_mark", "acq_time"]).reset_index(drop=True)

    print(f"\n{'=' * 60}")
    print("  预处理完成")
    print(f"  原始输入: {n0:,} 条轨迹点")
    print(f"  最终输出: {len(df_final):,} 条等间距采样点")
    print(f"  保留航段: {df_final['mmsi_mark'].nunique():,} 条")
    print(f"  船舶数量: {df_final['mmsi'].nunique():,} 艘")
    print(f"  时间分辨率: {RESAMPLE_INTERVAL_SEC // 60} min")
    print(f"{'=' * 60}\n")

    return df_final


# ============================================================
# main
# ============================================================

def main(
    input_file: Optional[str | Path] = None,
    output_file: Optional[str | Path] = None,
    test_mode: bool = TEST_MODE,
) -> pd.DataFrame:
    """
    预处理入口函数。

    默认读取：
      data/raw/aqresult_处理后.csv

    默认输出：
      data/processed/preprocessed_result.csv
    """
    input_path = Path(input_file) if input_file is not None else Path(RAW_FILE)
    output_path = Path(output_file) if output_file is not None else Path(PREPROCESSED_FILE)

    if not input_path.exists():
        raise FileNotFoundError(
            f"找不到原始 AIS 数据文件:\n{input_path}\n"
            f"请将 aqresult_处理后.csv 放入 data/raw/ 目录，"
            f"或在 config.py 中修改 RAW_FILE。"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[{_ts()}] 正在读取数据: {input_path}")

    df = pd.read_csv(input_path)
    df = normalize_columns(df)

    if test_mode:
        np.random.seed(RANDOM_SEED)

        pick = np.random.choice(
            df["mmsi"].unique(),
            min(SAMPLE_MMSI_COUNT, df["mmsi"].nunique()),
            replace=False,
        )

        df = df[df["mmsi"].isin(pick)].copy()

        print(f"[TEST MODE] 随机选取 {len(pick)} 艘船: {pick.tolist()}")

    df = df.sort_values(["mmsi", "acq_time"]).reset_index(drop=True)

    t_start = time.time()

    result = ais_preprocessing_pipeline(df)

    elapsed = time.time() - t_start

    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"[{_ts()}] 预处理结果已保存至: {output_path}")
    print(f"[{_ts()}] 总耗时: {elapsed:.1f} 秒")

    return result


if __name__ == "__main__":
    main()