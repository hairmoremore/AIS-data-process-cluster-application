# -*- coding: utf-8 -*-
"""
=============================================================
  anomaly_detection.py
  船舶轨迹异常检测主控模块
  ------------------------------------------------------------
  功能：
    1. 读取预处理轨迹与 DPC 聚类标签
    2. 针对指定 OD 航线和参考簇构建 B 样条标准航行模式
    3. 使用 WrongWayDetector 完成点级异常检测
    4. 使用 MultiDimFeatureExtractor 计算 CAS 风险评分
    5. 使用 SemanticAttributionEngine 生成结构化异常解释
    6. 输出：
        - 点级检测结果
        - 段级异常解释结果
        - 轨迹级异常汇总结果
        - Proposed 方法预测文件 pred_proposed.csv

  输入文件：
    data/processed/preprocessed_result.csv
    data/results/trajectory_cluster_labels.csv

  输出文件：
    data/results/anomaly_point_results_*.csv
    data/results/anomaly_segment_results_*.csv
    data/results/anomaly_trajectory_summary_*.csv
    data/results/pred_proposed.csv
=============================================================
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# 路径配置
# ============================================================

# 当前文件路径：
# AIS_Anomaly_Detection/src/anomaly_detection.py
THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parent
PROJECT_ROOT = SRC_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# 配置导入
# ============================================================

try:
    from config import (
        PREPROCESSED_FILE,
        CLUSTER_LABEL_FILE,
        RESULT_DIR,
        FIGURE_DIR,
        RANDOM_SEED,
        K_SIGMA,
    )
except Exception:
    PREPROCESSED_FILE = PROJECT_ROOT / "data" / "processed" / "preprocessed_result.csv"
    CLUSTER_LABEL_FILE = PROJECT_ROOT / "data" / "results" / "trajectory_cluster_labels.csv"
    RESULT_DIR = PROJECT_ROOT / "data" / "results"
    FIGURE_DIR = PROJECT_ROOT / "figures"
    RANDOM_SEED = 42
    K_SIGMA = 2.0

RESULT_DIR = Path(RESULT_DIR)
FIGURE_DIR = Path(FIGURE_DIR)

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 导入已有算法模块
# ============================================================

from standard_pattern import (
    BSplinePatternExtractor,
    WrongWayDetector,
    _build_resampled_tensor,
    normalize_traj_columns,
    normalize_cluster_columns,
    N_CTRL_PTS,
)

from anomaly_explanation import (
    AdaptiveThresholdEstimator,
    MultiDimFeatureExtractor,
    SemanticAttributionEngine,
    SituationPlotter,
)


# ============================================================
# 工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 70) -> str:
    return char * width


def _safe_name(name: str) -> str:
    return (
        str(name)
        .replace(" ", "_")
        .replace("→", "to")
        .replace("/", "-")
        .replace("\\", "-")
        .replace(":", "-")
    )


def _find_col(
    df: pd.DataFrame,
    candidates: List[str],
    required: bool = True,
) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col

    if required:
        raise ValueError(f"缺少必要字段，候选字段为: {candidates}")

    return None


def _ensure_file(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")


# ============================================================
# 主类：异常检测管线
# ============================================================

class AnomalyDetectionPipeline:
    """
    船舶轨迹异常检测主控管线。

    该类不重复实现 B 样条、逆行检测和语义归因算法，
    而是调用 standard_pattern.py 与 anomaly_explanation.py 中已有类。
    """

    def __init__(
        self,
        traj_file: Path | str = PREPROCESSED_FILE,
        cluster_file: Path | str = CLUSTER_LABEL_FILE,
        output_dir: Path | str = RESULT_DIR,
        figure_dir: Path | str = FIGURE_DIR,
    ):
        self.traj_file = Path(traj_file)
        self.cluster_file = Path(cluster_file)
        self.output_dir = Path(output_dir)
        self.figure_dir = Path(figure_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir.mkdir(parents=True, exist_ok=True)

        self.df_traj: Optional[pd.DataFrame] = None
        self.df_cluster: Optional[pd.DataFrame] = None
        self.df_merged: Optional[pd.DataFrame] = None

        self.extractor: Optional[BSplinePatternExtractor] = None
        self.detector: Optional[WrongWayDetector] = None
        self.threshold_estimator: Optional[AdaptiveThresholdEstimator] = None
        self.feature_extractor: Optional[MultiDimFeatureExtractor] = None
        self.attribution_engine: Optional[SemanticAttributionEngine] = None

        self.od_col: Optional[str] = None
        self.cluster_col: Optional[str] = None

    # --------------------------------------------------------
    # 1. 数据读取
    # --------------------------------------------------------

    def load_data(self) -> pd.DataFrame:
        """
        读取预处理轨迹与 DPC 聚类标签，并按 mmsi_mark 合并。
        """
        _ensure_file(self.traj_file, "预处理轨迹文件")
        _ensure_file(self.cluster_file, "聚类标签文件")

        print(f"\n{_sep()}")
        print(f"[{_ts()}] 加载轨迹与聚类标签")
        print(_sep())

        df_traj = pd.read_csv(self.traj_file)
        df_cluster = pd.read_csv(self.cluster_file)

        df_traj = normalize_traj_columns(df_traj)
        df_cluster = normalize_cluster_columns(df_cluster)

        self.od_col = "od_pair"
        self.cluster_col = "cluster_label"

        merged = df_traj.merge(
            df_cluster[["mmsi_mark", "od_pair", "cluster_label"]],
            on="mmsi_mark",
            how="inner",
        )

        if merged.empty:
            raise ValueError(
                "轨迹点数据与聚类标签合并后为空，请检查 mmsi_mark 是否一致。"
            )

        self.df_traj = df_traj
        self.df_cluster = df_cluster
        self.df_merged = merged

        print(f"轨迹点数量: {len(df_traj):,}")
        print(f"轨迹航段数量: {df_traj['mmsi_mark'].nunique():,}")
        print(f"聚类标签轨迹数: {df_cluster['mmsi_mark'].nunique():,}")
        print(f"合并后轨迹点数量: {len(merged):,}")
        print(f"有效 OD 数量: {merged['od_pair'].nunique():,}")
        print(f"OD 字段: {self.od_col}")
        print(f"簇字段: {self.cluster_col}")

        return merged

    # --------------------------------------------------------
    # 2. 构建标准航行模式
    # --------------------------------------------------------

    def fit_reference_pattern(
        self,
        od_name: str,
        ref_cluster: int | str = 0,
        k_sigma: float = K_SIGMA,
        plot_threshold: bool = True,
    ) -> Tuple[BSplinePatternExtractor, WrongWayDetector]:
        """
        对指定 OD 航线和参考簇构建 B 样条标准模式，并估计自适应航道阈值。
        """
        if self.df_merged is None:
            self.load_data()

        assert self.df_merged is not None
        assert self.od_col is not None
        assert self.cluster_col is not None

        print(f"\n{_sep()}")
        print(f"[{_ts()}] 构建标准航行模式")
        print(f"OD 航线: {od_name}")
        print(f"参考簇: {ref_cluster}")
        print(_sep())

        df_od = self.df_merged[self.df_merged[self.od_col] == od_name].copy()

        if df_od.empty:
            available = self.df_merged[self.od_col].value_counts().head(10)
            raise ValueError(
                f"未找到 OD 航线: {od_name}\n"
                f"当前数据中前 10 个 OD 航线为:\n{available}"
            )

        df_ref = df_od[df_od[self.cluster_col] == ref_cluster].copy()

        if df_ref.empty:
            available_clusters = df_od[self.cluster_col].value_counts()
            raise ValueError(
                f"OD={od_name} 中未找到参考簇 {ref_cluster}。\n"
                f"可用簇如下:\n{available_clusters}"
            )

        ref_marks = df_ref["mmsi_mark"].drop_duplicates().values

        print(f"参考簇轨迹数量: {len(ref_marks):,}")
        print(f"参考簇轨迹点数量: {len(df_ref):,}")

        tensor, valid_marks = _build_resampled_tensor(ref_marks, df_od, N_CTRL_PTS)

        if tensor is None or len(valid_marks) == 0:
            raise ValueError("参考簇无法构建有效重采样张量，请检查轨迹点数或时间字段。")

        extractor = BSplinePatternExtractor()
        extractor.fit(tensor)

        threshold_estimator = AdaptiveThresholdEstimator(k_sigma=k_sigma)
        threshold_estimator.fit(extractor, df_ref)

        lane_threshold = float(threshold_estimator.threshold_)

        if plot_threshold:
            safe_od = _safe_name(od_name)
            threshold_fig = self.figure_dir / f"threshold_distribution_{safe_od}.png"

            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#FFFFFF")
            threshold_estimator.plot_distribution(ax=ax, save_path=threshold_fig)
            plt.close(fig)

        detector = WrongWayDetector(
            pattern=extractor,
            lane_half_width=lane_threshold,
        )

        ref_sog, ref_tau = MultiDimFeatureExtractor.build_ref_curves(
            df_ref=df_ref,
            extractor=extractor,
        )

        feature_extractor = MultiDimFeatureExtractor(
            extractor=extractor,
            lane_threshold=lane_threshold,
            ref_sog=ref_sog,
            ref_tau=ref_tau,
        )

        attribution_engine = SemanticAttributionEngine(
            lane_threshold=lane_threshold,
        )

        self.extractor = extractor
        self.detector = detector
        self.threshold_estimator = threshold_estimator
        self.feature_extractor = feature_extractor
        self.attribution_engine = attribution_engine

        print(f"[{_ts()}] 标准模式构建完成")
        print(f"自适应航道阈值: {lane_threshold:.6f}°")

        return extractor, detector

    # --------------------------------------------------------
    # 3. 单条轨迹检测
    # --------------------------------------------------------

    def detect_single_trajectory(
        self,
        df_single: pd.DataFrame,
        mmsi_mark: Optional[str] = None,
        use_cog: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        对单条轨迹进行点级检测与段级解释。
        """
        if (
            self.detector is None
            or self.feature_extractor is None
            or self.attribution_engine is None
        ):
            raise RuntimeError("请先调用 fit_reference_pattern() 构建标准模式。")

        df_single = normalize_traj_columns(df_single)
        df_single = df_single.sort_values("acq_time").reset_index(drop=True)

        if len(df_single) < 3:
            raise ValueError("轨迹点数少于 3，无法进行检测。")

        base_result = self.detector.detect_trajectory(df_single, use_cog=use_cog)
        point_result = self.feature_extractor.extract(df_single, base_result)
        segment_result = self.attribution_engine.run(point_result)

        if mmsi_mark is not None:
            point_result["mmsi_mark"] = mmsi_mark
            segment_result["mmsi_mark"] = mmsi_mark

        return point_result, segment_result

    # --------------------------------------------------------
    # 4. 批量检测
    # --------------------------------------------------------

    def detect_od_batch(
        self,
        od_name: str,
        ref_cluster: int | str = 0,
        n_test_trajs: Optional[int] = None,
        random_seed: int = RANDOM_SEED,
        include_ref_cluster: bool = True,
        use_cog: bool = True,
        k_sigma: float = K_SIGMA,
        make_situation_plot: bool = True,
        show_plot: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """
        对指定 OD 航线中的多条轨迹进行批量异常检测。
        """
        if self.df_merged is None:
            self.load_data()

        assert self.df_merged is not None
        assert self.od_col is not None
        assert self.cluster_col is not None

        self.fit_reference_pattern(
            od_name=od_name,
            ref_cluster=ref_cluster,
            k_sigma=k_sigma,
            plot_threshold=True,
        )

        print(f"\n{_sep()}")
        print(f"[{_ts()}] 批量异常检测")
        print(f"OD 航线: {od_name}")
        print(_sep())

        df_od = self.df_merged[self.df_merged[self.od_col] == od_name].copy()

        if not include_ref_cluster:
            df_od = df_od[df_od[self.cluster_col] != ref_cluster].copy()

        all_marks = df_od["mmsi_mark"].drop_duplicates().values

        if len(all_marks) == 0:
            raise ValueError("待检测轨迹集合为空。")

        if n_test_trajs is not None:
            np.random.seed(random_seed)
            n = min(n_test_trajs, len(all_marks))
            test_marks = np.random.choice(all_marks, n, replace=False)
        else:
            test_marks = all_marks

        print(f"待检测轨迹数量: {len(test_marks):,}")

        point_results = []
        segment_results = []
        trajectory_rows = []

        safe_od = _safe_name(od_name)

        plotter = SituationPlotter()

        for idx, mk in enumerate(test_marks, start=1):
            grp = df_od[df_od["mmsi_mark"] == mk].sort_values("acq_time").copy()

            if len(grp) < 3:
                continue

            try:
                point_df, seg_df = self.detect_single_trajectory(
                    grp,
                    mmsi_mark=str(mk),
                    use_cog=use_cog,
                )

                point_results.append(point_df)
                segment_results.append(seg_df)

                max_cas = float(point_df["cas_score"].max())
                mean_cas = float(point_df["cas_score"].mean())
                dominant_risk = point_df["risk_level"].value_counts().idxmax()

                abnormal_segments = seg_df[seg_df["attribution"] != "正常 Normal"]

                if abnormal_segments.empty:
                    main_attr = "正常 Normal"
                    main_conf = max(0.0, 1.0 - mean_cas)
                    is_anomaly = 0
                else:
                    main_attr = abnormal_segments["attribution"].value_counts().idxmax()
                    main_conf = float(abnormal_segments["confidence"].max())
                    is_anomaly = 1

                trajectory_rows.append(
                    {
                        "traj_id": mk,
                        "mmsi_mark": mk,
                        "od_pair": od_name,
                        "ref_cluster": ref_cluster,
                        "n_points": len(point_df),
                        "mean_cas": round(mean_cas, 4),
                        "max_cas": round(max_cas, 4),
                        "dominant_risk": dominant_risk,
                        "is_anomaly": is_anomaly,
                        "y_pred": is_anomaly,
                        "y_score": round(max_cas, 4),
                        "main_attribution": main_attr,
                        "main_confidence": round(main_conf, 4),
                    }
                )

                # 只给前 1 条异常轨迹或前 1 条轨迹画态势图，避免批量运行生成过多图片
                if make_situation_plot and idx == 1 and self.extractor is not None:
                    fig_path = self.figure_dir / f"situation_{safe_od}_{mk}.png"

                    threshold = (
                        self.threshold_estimator.threshold_
                        if self.threshold_estimator is not None
                        else 0.008
                    )

                    plotter.plot(
                        result=point_df,
                        seg_df=seg_df,
                        extractor=self.extractor,
                        threshold=threshold,
                        od_name=f"{od_name} | {mk}",
                        save_path=fig_path,
                        show=show_plot,
                    )

            except Exception as exc:
                print(f"[WARNING] 轨迹 {mk} 检测失败: {exc}")
                continue

            if idx % 20 == 0:
                print(f"已完成 {idx}/{len(test_marks)} 条轨迹")

        if not point_results:
            raise RuntimeError("没有生成任何有效检测结果。")

        point_all = pd.concat(point_results, ignore_index=True)
        segment_all = pd.concat(segment_results, ignore_index=True)
        traj_summary = pd.DataFrame(trajectory_rows)

        point_path = self.output_dir / f"anomaly_point_results_{safe_od}.csv"
        segment_path = self.output_dir / f"anomaly_segment_results_{safe_od}.csv"
        summary_path = self.output_dir / f"anomaly_trajectory_summary_{safe_od}.csv"

        pred_path = self.output_dir / "pred_proposed.csv"

        point_all.to_csv(point_path, index=False, encoding="utf-8-sig")
        segment_all.to_csv(segment_path, index=False, encoding="utf-8-sig")
        traj_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

        # evaluation.py 直接读取这个文件
        pred_df = traj_summary[["traj_id", "y_pred", "y_score"]].copy()
        pred_df.to_csv(pred_path, index=False, encoding="utf-8-sig")

        print(f"\n[{_ts()}] 批量检测完成")
        print(f"点级结果: {point_path}")
        print(f"段级解释: {segment_path}")
        print(f"轨迹汇总: {summary_path}")
        print(f"评价预测文件: {pred_path}")

        print("\n轨迹级异常统计：")
        print(traj_summary["is_anomaly"].value_counts().rename({0: "Normal", 1: "Anomaly"}))

        print("\n主要归因类型统计：")
        print(traj_summary["main_attribution"].value_counts())

        return {
            "point_results": point_all,
            "segment_results": segment_all,
            "trajectory_summary": traj_summary,
            "prediction": pred_df,
        }

    # --------------------------------------------------------
    # 5. 自动选择最大 OD 和最大簇
    # --------------------------------------------------------

    def auto_select_od_and_cluster(self) -> Tuple[str, int | str]:
        """
        自动选择轨迹数量最多的 OD 航线，以及该 OD 下轨迹数量最多的 DPC 簇。
        """
        if self.df_merged is None:
            self.load_data()

        assert self.df_merged is not None
        assert self.od_col is not None
        assert self.cluster_col is not None

        od_name = self.df_merged[self.od_col].value_counts().idxmax()

        df_od = self.df_merged[self.df_merged[self.od_col] == od_name]

        ref_cluster = df_od[self.cluster_col].value_counts().idxmax()

        print(f"自动选择 OD 航线: {od_name}")
        print(f"自动选择参考簇: {ref_cluster}")

        return od_name, ref_cluster


# ============================================================
# main
# ============================================================

def main(
    od_name: Optional[str] = None,
    ref_cluster: Optional[int | str] = None,
    n_test_trajs: Optional[int] = 30,
    show_plot: bool = False,
):
    """
    直接运行 anomaly_detection.py 时的默认入口。

    若不指定 od_name 和 ref_cluster，则自动选择：
      - 轨迹数量最多的 OD 航线；
      - 该 OD 下轨迹数量最多的 DPC 簇。
    """
    pipeline = AnomalyDetectionPipeline()
    pipeline.load_data()

    if od_name is None or ref_cluster is None:
        od_auto, cluster_auto = pipeline.auto_select_od_and_cluster()
        od_name = od_name or od_auto
        ref_cluster = ref_cluster if ref_cluster is not None else cluster_auto

    results = pipeline.detect_od_batch(
        od_name=od_name,
        ref_cluster=ref_cluster,
        n_test_trajs=n_test_trajs,
        include_ref_cluster=True,
        use_cog=True,
        k_sigma=K_SIGMA,
        make_situation_plot=True,
        show_plot=show_plot,
    )

    return results


if __name__ == "__main__":
    main(show_plot=False)