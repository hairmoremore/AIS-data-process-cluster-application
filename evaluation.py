# -*- coding: utf-8 -*-
"""
=============================================================
  evaluation.py
  实验评价与可视化模块
  ------------------------------------------------------------
  功能：
    1. 读取 Ground Truth 与模型预测结果
    2. 计算 Accuracy / Precision / Recall / F1 / AUC
    3. 生成混淆矩阵、ROC 曲线、异常类型检测率图
    4. 导出论文用评价表格
    5. 支持多方法对比实验

  默认输入：
    data/results/ground_truth_synthetic.csv
    data/results/pred_proposed.csv

  Ground Truth 文件至少包含：
    traj_id, y_true, anomaly_type

  Prediction 文件至少包含：
    traj_id, y_pred, y_score

  输出：
    data/results/table_evaluation_metrics_*.csv
    data/results/table_detection_rate_by_type_*.csv
    data/results/classification_report_*.csv
    data/results/table_algorithm_comparison.csv
    figures/roc_curve_*.png
    figures/confusion_matrix_*.png
    figures/detection_rate_by_type_*.png
=============================================================
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = ["DejaVu Sans"]


# ============================================================
# 路径设置
# ============================================================

THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parent
PROJECT_ROOT = SRC_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from config import (
        RESULT_DIR,
        FIGURE_DIR,
        GROUND_TRUTH_FILE,
        EVALUATION_METRICS_FILE,
    )
except Exception:
    RESULT_DIR = PROJECT_ROOT / "data" / "results"
    FIGURE_DIR = PROJECT_ROOT / "figures"
    GROUND_TRUTH_FILE = RESULT_DIR / "ground_truth_synthetic.csv"
    EVALUATION_METRICS_FILE = RESULT_DIR / "evaluation_metrics.csv"

RESULT_DIR = Path(RESULT_DIR)
FIGURE_DIR = Path(FIGURE_DIR)
GROUND_TRUTH_FILE = Path(GROUND_TRUTH_FILE)

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 全局参数
# ============================================================

DEFAULT_SCORE_THRESHOLD = 0.30


def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 60) -> str:
    return char * width


def _safe_method_name(method_name: str) -> str:
    return (
        str(method_name)
        .replace(" ", "")
        .replace("+", "Plus")
        .replace("/", "-")
        .replace("\\", "-")
        .replace(":", "-")
    )


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    安全计算 AUC。

    如果 y_true 只有一个类别，AUC 无法定义，返回 NaN。
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)

    if len(np.unique(y_true)) < 2:
        return np.nan

    return float(roc_auc_score(y_true, y_score))


def _ensure_file(path: Path, name: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")


def _ensure_columns(df: pd.DataFrame, required_cols: list[str], name: str = "DataFrame") -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段: {missing}")


# ============================================================
# 1. 总体二分类评价指标
# ============================================================

def compute_overall_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
    method_name: str = "Proposed",
) -> pd.DataFrame:
    """
    计算总体二分类评价指标。

    Parameters
    ----------
    y_true : array-like
        Ground Truth 标签，0=正常，1=异常。
    y_pred : array-like
        模型预测标签，0=正常，1=异常。
    y_score : array-like, optional
        异常分数，值越大越异常。
    method_name : str
        方法名称。

    Returns
    -------
    DataFrame
        一行评价指标表。
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    acc = accuracy_score(y_true, y_pred)
    pre = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    far = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    mar = fn / (fn + tp) if (fn + tp) > 0 else np.nan

    result = {
        "Method": method_name,
        "Accuracy": acc,
        "Precision": pre,
        "Recall": rec,
        "F1-Score": f1,
        "False Alarm Rate": far,
        "Missing Alarm Rate": mar,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }

    if y_score is not None:
        y_score = np.asarray(y_score).astype(float)
        result["AUC"] = _safe_auc(y_true, y_score)
    else:
        result["AUC"] = np.nan

    return pd.DataFrame([result])


# ============================================================
# 2. 异常类型检测率统计
# ============================================================

def compute_detection_rate_by_type(
    df: pd.DataFrame,
    type_col: str = "anomaly_type",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    score_col: str = "y_score",
) -> pd.DataFrame:
    """
    按异常类型统计检测率。

    对 Normal 类，统计被正确识别为正常的比例；
    对异常类，统计被正确识别为异常的比例。
    """
    _ensure_columns(df, [type_col, y_true_col, y_pred_col], "评价合并表")

    rows = []

    for anomaly_type, sub in df.groupby(type_col):
        n = len(sub)

        if n == 0:
            continue

        if str(anomaly_type).lower() == "normal":
            detection_rate = (sub[y_pred_col] == 0).mean()
        else:
            detection_rate = (sub[y_pred_col] == 1).mean()

        row = {
            "Anomaly Type": anomaly_type,
            "N": n,
            "Detection Rate": detection_rate,
            "Precision": precision_score(sub[y_true_col], sub[y_pred_col], zero_division=0),
            "Recall": recall_score(sub[y_true_col], sub[y_pred_col], zero_division=0),
            "F1-Score": f1_score(sub[y_true_col], sub[y_pred_col], zero_division=0),
        }

        if score_col in sub.columns:
            row["Mean Score"] = sub[score_col].mean()
            row["Max Score"] = sub[score_col].max()

        rows.append(row)

    result = pd.DataFrame(rows)

    if not result.empty:
        order = ["Normal", "Wrong-Way", "Snake", "Sharp-Turn", "Speed-Anomaly"]

        result["_order"] = result["Anomaly Type"].apply(
            lambda x: order.index(x) if x in order else len(order)
        )

        result = (
            result.sort_values(["_order", "Anomaly Type"])
            .drop(columns=["_order"])
            .reset_index(drop=True)
        )

    return result


# ============================================================
# 3. 聚类评价指标
# ============================================================

def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    method_name: str = "DPC",
) -> pd.DataFrame:
    """
    计算聚类评价指标。

    Parameters
    ----------
    X : ndarray
        聚类特征矩阵。
    labels : ndarray
        聚类标签，-1 表示噪声。
    method_name : str
        聚类方法名称。

    Returns
    -------
    DataFrame
        聚类指标表。
    """
    X = np.asarray(X)
    labels = np.asarray(labels)

    valid_idx = labels >= 0

    X_valid = X[valid_idx]
    labels_valid = labels[valid_idx]

    n_valid = len(labels_valid)
    n_clusters = len(np.unique(labels_valid)) if n_valid > 0 else 0
    noise_ratio = 1.0 - n_valid / len(labels) if len(labels) > 0 else np.nan

    result = {
        "Method": method_name,
        "N": len(labels),
        "Valid N": n_valid,
        "Cluster Count": n_clusters,
        "Noise Ratio": noise_ratio,
        "Silhouette": np.nan,
        "Davies-Bouldin": np.nan,
        "Calinski-Harabasz": np.nan,
    }

    if n_valid >= 2 and n_clusters >= 2:
        result["Silhouette"] = silhouette_score(X_valid, labels_valid)
        result["Davies-Bouldin"] = davies_bouldin_score(X_valid, labels_valid)
        result["Calinski-Harabasz"] = calinski_harabasz_score(X_valid, labels_valid)

    return pd.DataFrame([result])


def trajectory_tensor_to_endpoint_features(tensor: np.ndarray) -> np.ndarray:
    """
    将轨迹张量转换为端点特征，用于聚类指标计算。

    tensor shape:
      (n_traj, n_points, n_features)

    返回:
      [start_lon, start_lat, end_lon, end_lat]
    """
    tensor = np.asarray(tensor)

    if tensor.ndim != 3 or tensor.shape[2] < 2:
        raise ValueError("tensor 必须为 shape=(n_traj, n_points, n_features)，且至少包含经纬度两维。")

    return np.hstack(
        [
            tensor[:, 0, :2],
            tensor[:, -1, :2],
        ]
    )


# ============================================================
# 4. 绘图函数
# ============================================================

def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_path: Path,
    title: str = "ROC Curve",
) -> None:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)

    if len(np.unique(y_true)) < 2:
        print(f"[WARNING] y_true 只有一个类别，无法绘制 ROC 曲线: {save_path}")
        return

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(6.5, 5.2), facecolor="white")

    ax.plot(fpr, tpr, linewidth=2.0, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, label="Random")

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=10)
    ax.set_ylabel("True Positive Rate", fontsize=10)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)
    ax.legend(fontsize=9)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[{_ts()}] ROC 曲线已保存: {save_path}")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Path,
    title: str = "Confusion Matrix",
) -> None:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Anomaly"],
    )

    fig, ax = plt.subplots(figsize=(5.8, 5.2), facecolor="white")
    disp.plot(ax=ax, colorbar=False, cmap="Blues")

    ax.set_title(title, fontsize=12, fontweight="bold")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[{_ts()}] 混淆矩阵已保存: {save_path}")


def plot_detection_rate_by_type(
    type_df: pd.DataFrame,
    save_path: Path,
    title: str = "Detection Rate by Anomaly Type",
) -> None:
    if type_df.empty:
        print("[WARNING] 异常类型统计为空，跳过绘图。")
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="white")

    x = type_df["Anomaly Type"].astype(str)
    y = type_df["Detection Rate"] * 100

    bars = ax.bar(x, y, alpha=0.85, edgecolor="black", linewidth=0.7)

    for bar, val in zip(bars, y):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Detection Rate (%)", fontsize=10)

    ax.set_ylim(0, 110)

    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.7)

    plt.xticks(rotation=15)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"[{_ts()}] 异常类型检测率图已保存: {save_path}")


# ============================================================
# 5. 文件读取与评价
# ============================================================

def load_and_merge_results(
    ground_truth_file: Path,
    prediction_file: Path,
    id_col: str = "traj_id",
) -> pd.DataFrame:
    """
    读取 Ground Truth 和预测结果，并按轨迹 ID 合并。
    """
    ground_truth_file = Path(ground_truth_file)
    prediction_file = Path(prediction_file)

    _ensure_file(ground_truth_file, "Ground Truth 文件")
    _ensure_file(prediction_file, "预测结果文件")

    gt = pd.read_csv(ground_truth_file)
    pred = pd.read_csv(prediction_file)

    _ensure_columns(gt, [id_col, "y_true"], "Ground Truth 文件")
    _ensure_columns(pred, [id_col, "y_pred"], "预测结果文件")

    if "y_score" not in pred.columns:
        pred["y_score"] = pred["y_pred"].astype(float)

    df = gt.merge(pred, on=id_col, how="inner")

    if df.empty:
        raise ValueError("Ground Truth 与预测结果合并后为空，请检查 traj_id 是否一致。")

    return df


def evaluate_prediction_file(
    ground_truth_file: Path,
    prediction_file: Path,
    method_name: str = "Proposed",
    id_col: str = "traj_id",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
    y_score_col: str = "y_score",
    type_col: str = "anomaly_type",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    对单个预测结果文件完成评价。
    """
    method_safe = _safe_method_name(method_name)

    df = load_and_merge_results(
        ground_truth_file=ground_truth_file,
        prediction_file=prediction_file,
        id_col=id_col,
    )

    _ensure_columns(df, [y_true_col, y_pred_col], "评价合并表")

    y_true = df[y_true_col].astype(int).values
    y_pred = df[y_pred_col].astype(int).values

    y_score = None

    if y_score_col in df.columns:
        y_score = df[y_score_col].astype(float).values

    metrics_df = compute_overall_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_score=y_score,
        method_name=method_name,
    )

    if type_col in df.columns:
        type_df = compute_detection_rate_by_type(
            df=df,
            type_col=type_col,
            y_true_col=y_true_col,
            y_pred_col=y_pred_col,
            score_col=y_score_col,
        )
    else:
        type_df = pd.DataFrame()

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Class"})

    metrics_path = RESULT_DIR / f"table_evaluation_metrics_{method_safe}.csv"
    type_path = RESULT_DIR / f"table_detection_rate_by_type_{method_safe}.csv"
    report_path = RESULT_DIR / f"classification_report_{method_safe}.csv"

    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    type_df.to_csv(type_path, index=False, encoding="utf-8-sig")
    report_df.to_csv(report_path, index=False, encoding="utf-8-sig")

    print(f"\n{_sep()}")
    print(f"[{_ts()}] 评价完成: {method_name}")
    print(f"总体评价指标: {metrics_path}")
    print(metrics_df.round(4))

    if not type_df.empty:
        print(f"\n异常类型检测率: {type_path}")
        print(type_df.round(4))

    print(f"\n分类报告: {report_path}")
    print(report_df.round(4))

    if y_score is not None:
        plot_roc_curve(
            y_true=y_true,
            y_score=y_score,
            save_path=FIGURE_DIR / f"roc_curve_{method_safe}.png",
            title=f"ROC Curve — {method_name}",
        )

    plot_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        save_path=FIGURE_DIR / f"confusion_matrix_{method_safe}.png",
        title=f"Confusion Matrix — {method_name}",
    )

    if not type_df.empty:
        plot_detection_rate_by_type(
            type_df=type_df,
            save_path=FIGURE_DIR / f"detection_rate_by_type_{method_safe}.png",
            title=f"Detection Rate by Anomaly Type — {method_name}",
        )

    return metrics_df, type_df, report_df


# ============================================================
# 6. 多方法对比
# ============================================================

def compare_methods(
    ground_truth_file: Path,
    prediction_files: Dict[str, Path],
    id_col: str = "traj_id",
    skip_missing: bool = True,
) -> pd.DataFrame:
    """
    多个方法的结果对比。

    prediction_files 示例:
    {
        "FixedThreshold": RESULT_DIR / "pred_fixed_threshold.csv",
        "Mean2Sigma": RESULT_DIR / "pred_mean_2sigma.csv",
        "KDE": RESULT_DIR / "pred_kde.csv",
        "IsolationForest": RESULT_DIR / "pred_isolation_forest.csv",
        "LOF": RESULT_DIR / "pred_lof.csv",
        "Proposed": RESULT_DIR / "pred_proposed.csv",
    }
    """
    rows = []

    for method_name, pred_file in prediction_files.items():
        pred_file = Path(pred_file)

        if not pred_file.exists():
            msg = f"[WARNING] 跳过 {method_name}，预测文件不存在: {pred_file}"

            if skip_missing:
                print(msg)
                continue

            raise FileNotFoundError(msg)

        metrics_df, _, _ = evaluate_prediction_file(
            ground_truth_file=ground_truth_file,
            prediction_file=pred_file,
            method_name=method_name,
            id_col=id_col,
        )

        rows.append(metrics_df)

    if not rows:
        raise RuntimeError("没有任何可用的预测文件用于多方法对比。")

    comparison_df = pd.concat(rows, ignore_index=True)

    out_path = RESULT_DIR / "table_algorithm_comparison.csv"

    comparison_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"\n{_sep()}")
    print(f"[{_ts()}] 多方法对比表已保存: {out_path}")
    print(comparison_df.round(4))

    return comparison_df


# ============================================================
# 7. main
# ============================================================

def main(
    mode: str = "single",
):
    """
    评价入口。

    Parameters
    ----------
    mode : str
        "single"  : 只评价 Proposed 方法；
        "compare" : 多方法对比，自动跳过缺失文件。
    """
    ground_truth_file = Path(GROUND_TRUTH_FILE)

    if mode == "single":
        prediction_file = RESULT_DIR / "pred_proposed.csv"

        return evaluate_prediction_file(
            ground_truth_file=ground_truth_file,
            prediction_file=prediction_file,
            method_name="Proposed",
            id_col="traj_id",
        )

    if mode == "compare":
        prediction_files = {
            "FixedThreshold": RESULT_DIR / "pred_fixed_threshold.csv",
            "Mean2Sigma": RESULT_DIR / "pred_mean_2sigma.csv",
            "KDE": RESULT_DIR / "pred_kde.csv",
            "IsolationForest": RESULT_DIR / "pred_isolation_forest.csv",
            "LOF": RESULT_DIR / "pred_lof.csv",
            "Proposed": RESULT_DIR / "pred_proposed.csv",
        }

        return compare_methods(
            ground_truth_file=ground_truth_file,
            prediction_files=prediction_files,
            id_col="traj_id",
            skip_missing=True,
        )

    raise ValueError("mode 只能取 'single' 或 'compare'。")


if __name__ == "__main__":
    main(mode="single")