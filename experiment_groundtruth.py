# -*- coding: utf-8 -*-
"""
=============================================================
  experiment_groundtruth.py
  半合成 Ground Truth 检测实验主控模块
  ------------------------------------------------------------
  功能：
    1. 读取 anomaly_injection.py 生成的半合成轨迹点
    2. 读取 ground_truth_synthetic.csv
    3. 使用真实正常轨迹构建 B 样条标准航行模式
    4. 对半合成轨迹逐条检测
    5. 输出 pred_proposed.csv，供 evaluation.py 计算监督式指标

  输入：
    data/results/synthetic_test_points.csv
    data/results/ground_truth_synthetic.csv
    data/processed/preprocessed_result.csv
    data/results/trajectory_cluster_labels.csv

  输出：
    data/results/pred_proposed.csv
    data/results/synthetic_point_detection_results.csv
    data/results/synthetic_segment_detection_results.csv
    data/results/synthetic_trajectory_detection_summary.csv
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

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


try:
    from config import (
        PREPROCESSED_FILE,
        CLUSTER_LABEL_FILE,
        RESULT_DIR,
        FIGURE_DIR,
        GROUND_TRUTH_FILE,
        SYNTHETIC_POINTS_FILE,
        RANDOM_SEED,
        K_SIGMA,
    )
except Exception:
    PREPROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "preprocessed_result.csv"
    CLUSTER_LABEL_FILE = PROJECT_ROOT / "data" / "results" / "trajectory_cluster_labels.csv"
    RESULT_DIR = PROJECT_ROOT / "data" / "results"
    FIGURE_DIR = PROJECT_ROOT / "figures"
    GROUND_TRUTH_FILE = RESULT_DIR / "ground_truth_synthetic.csv"
    SYNTHETIC_POINTS_FILE = RESULT_DIR / "synthetic_test_points.csv"
    RANDOM_SEED = 42
    K_SIGMA = 2.0


RESULT_DIR = Path(RESULT_DIR)
FIGURE_DIR = Path(FIGURE_DIR)

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 导入已有模块
# ============================================================

from anomaly_detection import AnomalyDetectionPipeline
from standard_pattern import normalize_traj_columns


# ============================================================
# 工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 70) -> str:
    return char * width


def _ensure_file(path: Path, name: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")


def _ensure_columns(df: pd.DataFrame, required_cols: list[str], name: str = "DataFrame") -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段: {missing}")


def _normalize_synthetic_points(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一半合成轨迹点字段。

    目标字段：
      traj_id, mmsi_mark, acq_time, longitude, latitude, sog, cog
    """
    df = df.copy()

    rename_map = {}

    if "speed" in df.columns and "sog" not in df.columns:
        rename_map["speed"] = "sog"

    if "lon" in df.columns and "longitude" not in df.columns:
        rename_map["lon"] = "longitude"

    if "lat" in df.columns and "latitude" not in df.columns:
        rename_map["lat"] = "latitude"

    if "time" in df.columns and "acq_time" not in df.columns:
        rename_map["time"] = "acq_time"

    if rename_map:
        df = df.rename(columns=rename_map)

    if "traj_id" not in df.columns:
        if "mmsi_mark" in df.columns:
            df["traj_id"] = df["mmsi_mark"].astype(str)
        else:
            raise ValueError("半合成轨迹点文件缺少 traj_id 或 mmsi_mark。")

    if "mmsi_mark" not in df.columns:
        df["mmsi_mark"] = df["traj_id"].astype(str)

    if "sog" not in df.columns:
        df["sog"] = 0.0

    if "cog" not in df.columns:
        df["cog"] = 0.0

    _ensure_columns(
        df,
        ["traj_id", "mmsi_mark", "acq_time", "longitude", "latitude", "sog", "cog"],
        "半合成轨迹点文件",
    )

    df["acq_time"] = pd.to_datetime(df["acq_time"], errors="coerce")
    df = df.dropna(subset=["traj_id", "acq_time", "longitude", "latitude"]).copy()

    df["longitude"] = df["longitude"].astype(float)
    df["latitude"] = df["latitude"].astype(float)
    df["sog"] = pd.to_numeric(df["sog"], errors="coerce").fillna(0.0)
    df["cog"] = pd.to_numeric(df["cog"], errors="coerce").fillna(0.0) % 360.0

    return df


def _infer_anomaly_from_segments(seg_df: pd.DataFrame, point_df: pd.DataFrame) -> tuple[int, str, float]:
    """
    根据段级归因和点级 CAS 得到轨迹级预测。

    Returns
    -------
    y_pred : int
        0=正常，1=异常。
    main_attribution : str
        主导异常解释。
    confidence : float
        置信度。
    """
    if seg_df.empty:
        max_cas = float(point_df["cas_score"].max()) if "cas_score" in point_df.columns else 0.0
        return 0, "正常 Normal", max(0.0, 1.0 - max_cas)

    abnormal_segments = seg_df[seg_df["attribution"] != "正常 Normal"].copy()

    if abnormal_segments.empty:
        mean_cas = float(point_df["cas_score"].mean()) if "cas_score" in point_df.columns else 0.0
        return 0, "正常 Normal", max(0.0, 1.0 - mean_cas)

    # 优先取平均 CAS 最高的异常段
    abnormal_segments = abnormal_segments.sort_values(
        by=["mean_cas", "confidence"],
        ascending=False,
    )

    top = abnormal_segments.iloc[0]

    return (
        1,
        str(top["attribution"]),
        float(top["confidence"]),
    )


# ============================================================
# 主实验函数
# ============================================================

def run_synthetic_groundtruth_experiment(
    od_name: Optional[str] = None,
    ref_cluster: Optional[int | str] = None,
    synthetic_points_file: str | Path = SYNTHETIC_POINTS_FILE,
    ground_truth_file: str | Path = GROUND_TRUTH_FILE,
    output_dir: str | Path = RESULT_DIR,
    n_limit: Optional[int] = None,
    use_cog: bool = True,
    k_sigma: float = K_SIGMA,
) -> dict[str, pd.DataFrame]:
    """
    对半合成 Ground Truth 测试集运行 Proposed 方法检测。

    Parameters
    ----------
    od_name : str, optional
        指定用于构建标准模式的 O-D 航线。None 时自动选择最大 O-D。
    ref_cluster : int or str, optional
        指定用于构建标准模式的参考簇。None 时自动选择最大簇。
    synthetic_points_file : Path
        半合成轨迹点文件。
    ground_truth_file : Path
        Ground Truth 文件。
    output_dir : Path
        输出目录。
    n_limit : int, optional
        调试时限制检测轨迹数量。None 表示全部检测。
    use_cog : bool
        是否优先使用 COG 构造运动方向。
    k_sigma : float
        自适应阈值参数。

    Returns
    -------
    dict
        包含 point_results、segment_results、trajectory_summary、prediction。
    """
    synthetic_points_file = Path(synthetic_points_file)
    ground_truth_file = Path(ground_truth_file)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    _ensure_file(synthetic_points_file, "半合成轨迹点文件")
    _ensure_file(ground_truth_file, "Ground Truth 文件")

    print(f"\n{'═' * 70}")
    print("  Synthetic Ground Truth Detection Experiment")
    print(f"  {_ts()}")
    print(f"{'═' * 70}")

    print(f"\n{_sep()}")
    print("[Load] 读取半合成测试集")
    print(f"轨迹点文件: {synthetic_points_file}")
    print(f"Ground Truth: {ground_truth_file}")

    df_syn = pd.read_csv(synthetic_points_file)
    gt_df = pd.read_csv(ground_truth_file)

    df_syn = _normalize_synthetic_points(df_syn)

    _ensure_columns(gt_df, ["traj_id", "y_true", "anomaly_type"], "Ground Truth 文件")

    gt_df["traj_id"] = gt_df["traj_id"].astype(str)
    df_syn["traj_id"] = df_syn["traj_id"].astype(str)
    df_syn["mmsi_mark"] = df_syn["mmsi_mark"].astype(str)

    valid_ids = gt_df["traj_id"].drop_duplicates().tolist()

    if n_limit is not None:
        valid_ids = valid_ids[:n_limit]

    df_syn = df_syn[df_syn["traj_id"].isin(valid_ids)].copy()

    if df_syn.empty:
        raise ValueError("半合成轨迹点与 Ground Truth 匹配后为空。")

    print(f"半合成轨迹点数: {len(df_syn):,}")
    print(f"半合成轨迹数量: {df_syn['traj_id'].nunique():,}")

    print("\nGround Truth 类型分布:")
    print(gt_df["anomaly_type"].value_counts())

    # --------------------------------------------------------
    # 1. 使用真实正常轨迹构建标准模式
    # --------------------------------------------------------

    print(f"\n{_sep()}")
    print("[Fit] 使用真实轨迹构建标准航行模式")

    detector_pipeline = AnomalyDetectionPipeline(
        traj_file=PREPROCESSED_FILE,
        cluster_file=CLUSTER_LABEL_FILE,
        output_dir=RESULT_DIR,
        figure_dir=FIGURE_DIR,
    )

    detector_pipeline.load_data()

    if od_name is None or ref_cluster is None:
        od_auto, cluster_auto = detector_pipeline.auto_select_od_and_cluster()
        od_name = od_name or od_auto
        ref_cluster = ref_cluster if ref_cluster is not None else cluster_auto

    detector_pipeline.fit_reference_pattern(
        od_name=od_name,
        ref_cluster=ref_cluster,
        k_sigma=k_sigma,
        plot_threshold=True,
    )

    # --------------------------------------------------------
    # 2. 逐条检测半合成轨迹
    # --------------------------------------------------------

    print(f"\n{_sep()}")
    print("[Detect] 对半合成轨迹逐条检测")
    print(f"使用 O-D: {od_name}")
    print(f"参考簇: {ref_cluster}")

    point_results = []
    segment_results = []
    summary_rows = []

    for idx, traj_id in enumerate(valid_ids, start=1):
        grp = (
            df_syn[df_syn["traj_id"] == traj_id]
            .sort_values("acq_time")
            .reset_index(drop=True)
            .copy()
        )

        if len(grp) < 3:
            print(f"[WARNING] {traj_id} 点数少于 3，跳过。")
            continue

        # 为了复用 detect_single_trajectory，保持 mmsi_mark 为 traj_id
        grp["mmsi_mark"] = traj_id

        try:
            point_df, seg_df = detector_pipeline.detect_single_trajectory(
                df_single=grp,
                mmsi_mark=traj_id,
                use_cog=use_cog,
            )

            point_df["traj_id"] = traj_id
            seg_df["traj_id"] = traj_id

            point_results.append(point_df)
            segment_results.append(seg_df)

            max_cas = float(point_df["cas_score"].max())
            mean_cas = float(point_df["cas_score"].mean())
            dominant_risk = point_df["risk_level"].value_counts().idxmax()

            y_pred, main_attr, main_conf = _infer_anomaly_from_segments(seg_df, point_df)

            gt_row = gt_df[gt_df["traj_id"] == traj_id].iloc[0]

            summary_rows.append(
                {
                    "traj_id": traj_id,
                    "source_mmsi_mark": gt_row.get("source_mmsi_mark", np.nan),
                    "y_true": int(gt_row["y_true"]),
                    "anomaly_type": gt_row["anomaly_type"],
                    "y_pred": int(y_pred),
                    "y_score": round(max_cas, 4),
                    "mean_cas": round(mean_cas, 4),
                    "max_cas": round(max_cas, 4),
                    "dominant_risk": dominant_risk,
                    "main_attribution": main_attr,
                    "main_confidence": round(main_conf, 4),
                    "od_pair": od_name,
                    "ref_cluster": ref_cluster,
                    "n_points": len(point_df),
                }
            )

        except Exception as exc:
            print(f"[WARNING] {traj_id} 检测失败: {exc}")
            continue

        if idx % 20 == 0:
            print(f"已完成 {idx}/{len(valid_ids)} 条轨迹")

    if not summary_rows:
        raise RuntimeError("没有生成任何半合成检测结果。")

    point_all = pd.concat(point_results, ignore_index=True) if point_results else pd.DataFrame()
    segment_all = pd.concat(segment_results, ignore_index=True) if segment_results else pd.DataFrame()
    summary_df = pd.DataFrame(summary_rows)

    pred_df = summary_df[["traj_id", "y_pred", "y_score"]].copy()

    # --------------------------------------------------------
    # 3. 保存结果
    # --------------------------------------------------------

    point_path = output_dir / "synthetic_point_detection_results.csv"
    segment_path = output_dir / "synthetic_segment_detection_results.csv"
    summary_path = output_dir / "synthetic_trajectory_detection_summary.csv"
    pred_path = output_dir / "pred_proposed.csv"

    point_all.to_csv(point_path, index=False, encoding="utf-8-sig")
    segment_all.to_csv(segment_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

    print(f"\n{_sep()}")
    print("[Output] 半合成检测结果已保存")
    print(f"点级结果: {point_path}")
    print(f"段级结果: {segment_path}")
    print(f"轨迹汇总: {summary_path}")
    print(f"评价预测文件: {pred_path}")

    print("\n预测结果分布:")
    print(summary_df["y_pred"].value_counts().rename({0: "Normal", 1: "Anomaly"}))

    print("\n按 Ground Truth 类型统计预测:")
    print(
        summary_df.groupby("anomaly_type")["y_pred"]
        .value_counts()
        .unstack(fill_value=0)
    )

    print(f"\n{'═' * 70}")
    print("  Synthetic Ground Truth Detection Finished")
    print(f"{'═' * 70}\n")

    return {
        "point_results": point_all,
        "segment_results": segment_all,
        "trajectory_summary": summary_df,
        "prediction": pred_df,
    }


# ============================================================
# main
# ============================================================

def main(
    n_limit: Optional[int] = None,
):
    """
    默认运行完整半合成 Ground Truth 检测实验。

    n_limit:
      调试时可设置为 20 或 50；
      正式实验设置为 None。
    """
    return run_synthetic_groundtruth_experiment(
        od_name=None,
        ref_cluster=None,
        n_limit=n_limit,
        use_cog=True,
        k_sigma=K_SIGMA,
    )


if __name__ == "__main__":
    main(n_limit=None)