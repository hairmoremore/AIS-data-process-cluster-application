# -*- coding: utf-8 -*-
"""
=============================================================
  anomaly_injection.py
  半合成异常轨迹注入与 Ground Truth 构建模块
  ------------------------------------------------------------
  支持异常类型:
    1. Wrong-Way      : 逆向航行
    2. Snake          : 蛇形偏航
    3. Sharp-Turn     : 急转弯
    4. Speed-Anomaly  : 速度异常

  输入:
    data/processed/preprocessed_result.csv
    data/results/trajectory_cluster_labels.csv

  输出:
    data/results/ground_truth_synthetic.csv
    data/results/synthetic_test_points.csv

  说明:
    ground_truth_synthetic.csv 用于 evaluation.py 计算监督式指标。
    synthetic_test_points.csv 保存注入后的轨迹点，可用于后续模型检测。
=============================================================
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Callable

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

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from config import (
        PREPROCESSED_FILE,
        CLUSTER_LABEL_FILE,
        RESULT_DIR,
        GROUND_TRUTH_FILE,
        RANDOM_SEED,
        SYNTHETIC_N_BASE,
        SNAKE_AMP,
        SNAKE_FREQ,
        SHARP_ANGLE,
        SPEED_SPIKE,
        SPEED_ZERO_LEN,
    )
except Exception:
    PREPROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "preprocessed_result.csv"
    CLUSTER_LABEL_FILE = PROJECT_ROOT / "data" / "results" / "trajectory_cluster_labels.csv"
    RESULT_DIR = PROJECT_ROOT / "data" / "results"
    GROUND_TRUTH_FILE = RESULT_DIR / "ground_truth_synthetic.csv"

    RANDOM_SEED = 42
    SYNTHETIC_N_BASE = 100
    SNAKE_AMP = 0.012
    SNAKE_FREQ = 4
    SHARP_ANGLE = 90
    SPEED_SPIKE = 25.0
    SPEED_ZERO_LEN = 3

RESULT_DIR = Path(RESULT_DIR)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


from standard_pattern import normalize_traj_columns, normalize_cluster_columns


# ============================================================
# 工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 60) -> str:
    return char * width


def _ensure_file(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")


def _recompute_cog(df: pd.DataFrame) -> pd.DataFrame:
    """
    根据经纬度梯度重新计算 COG。
    """
    df = df.copy()

    lon = df["longitude"].values.astype(float)
    lat = df["latitude"].values.astype(float)

    dlon = np.gradient(lon)
    dlat = np.gradient(lat)

    df["cog"] = np.degrees(np.arctan2(dlon, dlat)) % 360.0

    return df


def _ensure_speed_col(df: pd.DataFrame) -> pd.DataFrame:
    """
    保证轨迹中存在 sog 字段。
    """
    df = df.copy()

    if "speed" in df.columns and "sog" not in df.columns:
        df = df.rename(columns={"speed": "sog"})

    if "sog" not in df.columns:
        df["sog"] = 0.0

    return df


# ============================================================
# AnomalyInjector
# ============================================================

class AnomalyInjector:
    """
    半合成异常注入器。

    所有注入函数接收单条正常轨迹 DataFrame，返回异常轨迹副本。
    """

    @staticmethod
    def inject_wrong_way(df: pd.DataFrame) -> pd.DataFrame:
        """
        逆向航行异常:
          坐标序列反转 + COG 加 180°。
        """
        df = normalize_traj_columns(df)
        df = df.sort_values("acq_time").reset_index(drop=True).copy()

        n = len(df)

        df_rev = df.iloc[::-1].reset_index(drop=True).copy()

        if "cog" in df_rev.columns:
            df_rev["cog"] = (df_rev["cog"] + 180.0) % 360.0

        t0 = df["acq_time"].iloc[0]
        total_sec = (df["acq_time"].iloc[-1] - t0).total_seconds()

        df_rev["acq_time"] = [
            t0 + pd.Timedelta(seconds=total_sec * i / max(n - 1, 1))
            for i in range(n)
        ]

        df_rev["anomaly_type"] = "Wrong-Way"
        df_rev["anomaly_label"] = 1

        return df_rev

    @staticmethod
    def inject_snake(
        df: pd.DataFrame,
        amp: float = SNAKE_AMP,
        freq: int = SNAKE_FREQ,
    ) -> pd.DataFrame:
        """
        蛇形偏航异常:
          沿轨迹法向施加正弦横向扰动。
        """
        df = normalize_traj_columns(df)
        df = df.sort_values("acq_time").reset_index(drop=True).copy()

        lon = df["longitude"].values.astype(float)
        lat = df["latitude"].values.astype(float)

        seg = np.sqrt(np.diff(lon) ** 2 + np.diff(lat) ** 2)
        cum = np.concatenate([[0.0], np.cumsum(seg)])

        if cum[-1] > 1e-12:
            u = cum / cum[-1]
        else:
            u = np.linspace(0, 1, len(df))

        dlon = np.gradient(lon)
        dlat = np.gradient(lat)

        n_lon = -dlat
        n_lat = dlon

        norm = np.sqrt(n_lon ** 2 + n_lat ** 2)
        norm = np.where(norm < 1e-12, 1.0, norm)

        n_lon /= norm
        n_lat /= norm

        pert = amp * np.sin(2.0 * np.pi * freq * u)

        df_s = df.copy()

        df_s["longitude"] = lon + pert * n_lon
        df_s["latitude"] = lat + pert * n_lat

        df_s = _recompute_cog(df_s)

        df_s["anomaly_type"] = "Snake"
        df_s["anomaly_label"] = 1

        return df_s

    @staticmethod
    def inject_sharp_turn(
        df: pd.DataFrame,
        turn_angle: float = SHARP_ANGLE,
    ) -> pd.DataFrame:
        """
        急转弯异常:
          在轨迹中段旋转局部点列，模拟异常转向。
        """
        df = normalize_traj_columns(df)
        df = df.sort_values("acq_time").reset_index(drop=True).copy()

        n = len(df)

        if n < 6:
            df["anomaly_type"] = "Sharp-Turn"
            df["anomaly_label"] = 1
            return df

        s = n // 3
        e = 2 * n // 3

        lon_c = df["longitude"].iloc[s:e].values.copy()
        lat_c = df["latitude"].iloc[s:e].values.copy()

        cx = lon_c.mean()
        cy = lat_c.mean()

        rad = np.radians(turn_angle)

        lon_r = cx + (lon_c - cx) * np.cos(rad) - (lat_c - cy) * np.sin(rad)
        lat_r = cy + (lon_c - cx) * np.sin(rad) + (lat_c - cy) * np.cos(rad)

        df_t = df.copy()

        df_t.loc[s:e - 1, "longitude"] = lon_r
        df_t.loc[s:e - 1, "latitude"] = lat_r

        df_t = _recompute_cog(df_t)

        df_t["anomaly_type"] = "Sharp-Turn"
        df_t["anomaly_label"] = 1

        return df_t

    @staticmethod
    def inject_speed_anomaly(
        df: pd.DataFrame,
        spike_val: float = SPEED_SPIKE,
        zero_len: int = SPEED_ZERO_LEN,
    ) -> pd.DataFrame:
        """
        速度异常:
          前段速度突跳 + 尾段静止。
        """
        df = normalize_traj_columns(df)
        df = _ensure_speed_col(df)
        df = df.sort_values("acq_time").reset_index(drop=True).copy()

        n = len(df)

        if n < 6:
            df["anomaly_type"] = "Speed-Anomaly"
            df["anomaly_label"] = 1
            return df

        df_a = df.copy()

        spike_e = max(2, n // 3)
        df_a.loc[:spike_e, "sog"] = spike_val

        z_start = max(spike_e + 1, n - zero_len - 1)
        df_a.loc[z_start:, "sog"] = 0.0

        df_a["anomaly_type"] = "Speed-Anomaly"
        df_a["anomaly_label"] = 1

        return df_a


# ============================================================
# 测试集构建
# ============================================================

def build_test_set(
    df_od: pd.DataFrame,
    normal_pool: list,
    n_base: int = SYNTHETIC_N_BASE,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    构建平衡半合成测试集。

    Parameters
    ----------
    df_od : DataFrame
        某个 O-D 航线内的轨迹点数据。
    normal_pool : list
        正常轨迹的 mmsi_mark 列表。
    n_base : int
        每类样本数量。
    seed : int
        随机种子。

    Returns
    -------
    points_df : DataFrame
        半合成轨迹点表。
    gt_df : DataFrame
        Ground Truth 轨迹级标签表。
    """
    df_od = normalize_traj_columns(df_od)

    np.random.seed(seed)

    injector = AnomalyInjector()

    inject_fns: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
        "Wrong-Way": injector.inject_wrong_way,
        "Snake": injector.inject_snake,
        "Sharp-Turn": injector.inject_sharp_turn,
        "Speed-Anomaly": injector.inject_speed_anomaly,
    }

    normal_pool = list(normal_pool)

    if len(normal_pool) == 0:
        raise ValueError("normal_pool 为空，无法构建半合成测试集。")

    sampled = np.random.choice(
        normal_pool,
        min(n_base * 5, len(normal_pool)),
        replace=False,
    )

    point_records = []
    gt_rows = []

    type_counter = {
        "Normal": 0,
        "Wrong-Way": 0,
        "Snake": 0,
        "Sharp-Turn": 0,
        "Speed-Anomaly": 0,
    }

    for mk in sampled:
        grp = (
            df_od[df_od["mmsi_mark"] == mk]
            .sort_values("acq_time")
            .reset_index(drop=True)
            .copy()
        )

        if len(grp) < 6:
            continue

        # 正常样本
        if type_counter["Normal"] < n_base:
            traj_id = f"syn_Normal_{type_counter['Normal']:04d}"

            df_n = grp.copy()
            df_n["source_mmsi_mark"] = mk
            df_n["traj_id"] = traj_id
            df_n["mmsi_mark"] = traj_id
            df_n["anomaly_type"] = "Normal"
            df_n["anomaly_label"] = 0

            point_records.append(df_n)

            gt_rows.append(
                {
                    "traj_id": traj_id,
                    "source_mmsi_mark": mk,
                    "y_true": 0,
                    "anomaly_type": "Normal",
                }
            )

            type_counter["Normal"] += 1

        # 四类异常样本
        for atype, fn in inject_fns.items():
            if type_counter[atype] >= n_base:
                continue

            try:
                df_inj = fn(grp.copy())

                traj_id = f"syn_{atype}_{type_counter[atype]:04d}"

                df_inj["source_mmsi_mark"] = mk
                df_inj["traj_id"] = traj_id
                df_inj["mmsi_mark"] = traj_id
                df_inj["anomaly_type"] = atype
                df_inj["anomaly_label"] = 1

                point_records.append(df_inj)

                gt_rows.append(
                    {
                        "traj_id": traj_id,
                        "source_mmsi_mark": mk,
                        "y_true": 1,
                        "anomaly_type": atype,
                    }
                )

                type_counter[atype] += 1

            except Exception as exc:
                print(f"[WARNING] 轨迹 {mk} 注入 {atype} 失败: {exc}")

        if all(v >= n_base for v in type_counter.values()):
            break

    if not point_records:
        raise RuntimeError("没有生成任何半合成轨迹。")

    points_df = pd.concat(point_records, ignore_index=True)
    gt_df = pd.DataFrame(gt_rows)

    print(f"  {_ts()} 半合成测试集构建完成:")
    for k, v in type_counter.items():
        label = 0 if k == "Normal" else 1
        print(f"    {k:<18}: {v:>4} 条  y_true={label}")

    print(f"    {'合计':<18}: {len(gt_df):>4} 条")

    return points_df, gt_df


# ============================================================
# 数据加载与正常池选择
# ============================================================

def load_merged_data(
    traj_file: str | Path = PREPROCESSED_FILE,
    cluster_file: str | Path = CLUSTER_LABEL_FILE,
) -> pd.DataFrame:
    """
    读取预处理轨迹与聚类标签，并合并。
    """
    traj_file = Path(traj_file)
    cluster_file = Path(cluster_file)

    _ensure_file(traj_file, "预处理轨迹文件")
    _ensure_file(cluster_file, "聚类标签文件")

    df_traj = pd.read_csv(traj_file)
    df_cluster = pd.read_csv(cluster_file)

    df_traj = normalize_traj_columns(df_traj)
    df_cluster = normalize_cluster_columns(df_cluster)

    merged = df_traj.merge(
        df_cluster[["mmsi_mark", "od_pair", "cluster_label"]],
        on="mmsi_mark",
        how="inner",
    )

    if merged.empty:
        raise ValueError("轨迹点数据与聚类标签合并后为空，请检查 mmsi_mark。")

    return merged


def auto_select_reference_group(
    merged: pd.DataFrame,
) -> tuple[str, int | str, pd.DataFrame, list]:
    """
    自动选择最大 O-D 航线和其中最大 DPC 簇作为正常轨迹池。
    """
    od_name = merged["od_pair"].value_counts().idxmax()

    df_od = merged[merged["od_pair"] == od_name].copy()

    ref_cluster = df_od["cluster_label"].value_counts().idxmax()

    df_ref = df_od[df_od["cluster_label"] == ref_cluster].copy()

    normal_pool = df_ref["mmsi_mark"].drop_duplicates().tolist()

    print(f"自动选择半合成实验 O-D: {od_name}")
    print(f"自动选择正常参考簇: {ref_cluster}")
    print(f"正常轨迹池规模: {len(normal_pool):,}")

    return od_name, ref_cluster, df_od, normal_pool


# ============================================================
# main
# ============================================================

def main(
    od_name: Optional[str] = None,
    ref_cluster: Optional[int | str] = None,
    n_base: int = SYNTHETIC_N_BASE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    半合成 Ground Truth 构建入口。
    """
    print(f"\n{'═' * 60}")
    print("  Synthetic Anomaly Injection & Ground Truth Construction")
    print(f"  {_ts()}")
    print(f"{'═' * 60}")

    merged = load_merged_data()

    if od_name is None or ref_cluster is None:
        od_auto, cluster_auto, df_od, normal_pool = auto_select_reference_group(merged)
        od_name = od_name or od_auto
        ref_cluster = ref_cluster if ref_cluster is not None else cluster_auto
    else:
        df_od = merged[merged["od_pair"] == od_name].copy()
        df_ref = df_od[df_od["cluster_label"] == ref_cluster].copy()
        normal_pool = df_ref["mmsi_mark"].drop_duplicates().tolist()

    if df_od.empty:
        raise ValueError(f"未找到指定 O-D: {od_name}")

    if not normal_pool:
        raise ValueError(f"O-D={od_name}, cluster={ref_cluster} 下没有正常轨迹池。")

    points_df, gt_df = build_test_set(
        df_od=df_od,
        normal_pool=normal_pool,
        n_base=n_base,
        seed=RANDOM_SEED,
    )

    synthetic_points_file = Path(RESULT_DIR) / "synthetic_test_points.csv"
    gt_file = Path(GROUND_TRUTH_FILE)

    synthetic_points_file.parent.mkdir(parents=True, exist_ok=True)
    gt_file.parent.mkdir(parents=True, exist_ok=True)

    points_df.to_csv(synthetic_points_file, index=False, encoding="utf-8-sig")
    gt_df.to_csv(gt_file, index=False, encoding="utf-8-sig")

    print(f"\n{_sep()}")
    print("  [Output] 半合成实验文件已保存")
    print(f"  轨迹点文件: {synthetic_points_file}")
    print(f"  Ground Truth: {gt_file}")

    print(f"\n{'═' * 60}")
    print("  Synthetic Ground Truth Finished")
    print(f"{'═' * 60}\n")

    return points_df, gt_df


if __name__ == "__main__":
    main()