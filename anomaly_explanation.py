# -*- coding: utf-8 -*-
"""
=============================================================
  anomaly_explanation.py
  异常检测解释增强模块
  ------------------------------------------------------------
  Module 1 : AdaptiveThresholdEstimator
             基于参考簇投影距离分布的自适应航道阈值估计

  Module 2 : MultiDimFeatureExtractor
             空间偏差、航向偏差、速度偏差、时间偏差提取
             CAS 综合异常评分与风险分级

  Module 3 : SemanticAttributionEngine
             段级时空定位与语义归因解释

  Module 4 : SituationPlotter
             五面板风险态势与归因综合图

  依赖:
    standard_pattern.py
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
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from scipy.interpolate import interp1d

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = ["DejaVu Sans"]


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
        N_CTRL_PTS,
        N_EVAL_PTS,
        LANE_HALF_WIDTH_DEG,
        CAS_GREEN,
        CAS_ORANGE,
        CAS_WEIGHT_DIST,
        CAS_WEIGHT_COS,
        CAS_WEIGHT_SOG,
        CAS_WEIGHT_TAU,
        RANDOM_SEED,
    )
except Exception:
    from config import (
        PREPROCESSED_FILE,
        CLUSTER_LABEL_FILE,
        RESULT_DIR,
        FIGURE_DIR,
        N_CTRL_PTS,
        N_EVAL_PTS,
        LANE_HALF_WIDTH_DEG,
        RANDOM_SEED,
    )

    CAS_GREEN = 0.30
    CAS_ORANGE = 0.65
    CAS_WEIGHT_DIST = 0.40
    CAS_WEIGHT_COS = 0.30
    CAS_WEIGHT_SOG = 0.20
    CAS_WEIGHT_TAU = 0.10


from standard_pattern import (
    BSplinePatternExtractor,
    WrongWayDetector,
    _haversine_cumulative,
    _build_resampled_tensor,
    normalize_traj_columns,
    normalize_cluster_columns,
)


# ============================================================
# 工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 60) -> str:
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


def _ensure_columns(df: pd.DataFrame, required_cols: list[str], name: str = "DataFrame") -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段: {missing}")


# ============================================================
# Module 1 : AdaptiveThresholdEstimator
# ============================================================

class AdaptiveThresholdEstimator:
    """
    基于参考簇轨迹到 B 样条标准航线的投影距离分布，
    估计自适应航道半宽阈值。

    默认方法:
      threshold = μ + kσ

    解释:
      μ 表示正常航行轨迹的平均横向偏离；
      σ 表示正常航行轨迹的横向波动强度；
      k 控制阈值保守程度。
    """

    def __init__(self, k_sigma: float = 2.0):
        self.k_sigma = k_sigma
        self.mu_: Optional[float] = None
        self.sigma_: Optional[float] = None
        self.threshold_: Optional[float] = None
        self.shapiro_p_: Optional[float] = None
        self.dist_samples_: Optional[np.ndarray] = None

    def fit(
        self,
        extractor: BSplinePatternExtractor,
        df_ref: pd.DataFrame,
        proj_grid: int = 200,
    ) -> "AdaptiveThresholdEstimator":
        """
        Parameters
        ----------
        extractor : BSplinePatternExtractor
            已拟合的 B 样条标准航线。
        df_ref : DataFrame
            参考簇轨迹点。
        proj_grid : int
            投影搜索网格精度。
        """
        print(f"  {_ts()} [Threshold] 自适应航道阈值估计")

        df_ref = normalize_traj_columns(df_ref)

        distances = []

        for mk in df_ref["mmsi_mark"].drop_duplicates():
            grp = df_ref[df_ref["mmsi_mark"] == mk].sort_values("acq_time")

            for _, row in grp.iterrows():
                p = np.array([row["longitude"], row["latitude"]], dtype=float)
                proj = extractor.project_point(p, grid_n=proj_grid)
                distances.append(proj["dist_deg"])

        if not distances:
            raise ValueError("参考簇投影距离样本为空，无法估计阈值。")

        d = np.asarray(distances, dtype=float)

        self.dist_samples_ = d
        self.mu_ = float(np.mean(d))
        self.sigma_ = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0

        if len(d) >= 3:
            sample = d if len(d) <= 5000 else np.random.choice(d, 5000, replace=False)
            _, p_value = stats.shapiro(sample)
            self.shapiro_p_ = float(p_value)
        else:
            self.shapiro_p_ = np.nan

        self.threshold_ = self.mu_ + self.k_sigma * self.sigma_

        # 极端情况下保护阈值，避免为 0
        self.threshold_ = max(float(self.threshold_), 1e-9)

        print(f"  {_ts()} ✓ 阈值估计完成")
        print(f"         样本量: {len(d):,}")
        print(f"         μ = {self.mu_:.6f}°")
        print(f"         σ = {self.sigma_:.6f}°")
        print(f"         Shapiro-Wilk p = {self.shapiro_p_:.4f}")
        print(
            f"         threshold = μ + {self.k_sigma}σ = "
            f"{self.threshold_:.6f}° (~{self.threshold_ * 111000:.0f} m)"
        )

        return self

    def plot_distribution(
        self,
        ax: Optional[plt.Axes] = None,
        save_path: Optional[str | Path] = None,
    ) -> plt.Axes:
        """
        绘制投影距离分布与自适应阈值。
        """
        if self.dist_samples_ is None:
            raise RuntimeError("请先调用 fit()。")

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#FFFFFF")

        d = self.dist_samples_

        ax.set_facecolor("#FFFFFF")

        ax.hist(
            d,
            bins=60,
            density=True,
            color="#1F77B4",
            alpha=0.5,
            label="Distance samples",
        )

        if self.sigma_ is not None and self.sigma_ > 1e-12:
            x = np.linspace(d.min(), d.max(), 400)
            pdf = stats.norm.pdf(x, self.mu_, self.sigma_)

            ax.plot(
                x,
                pdf,
                color="#D62728",
                lw=2.0,
                label=rf"$\mathcal{{N}}$($\mu$={self.mu_:.4f}, $\sigma$={self.sigma_:.4f})",
            )

        ax.axvline(
            self.mu_,
            color="#2CA02C",
            lw=1.5,
            ls="--",
            label=f"μ = {self.mu_:.4f}°",
        )

        ax.axvline(
            self.threshold_,
            color="#FF7F0E",
            lw=2.0,
            ls="-.",
            label=f"μ+{self.k_sigma}σ = {self.threshold_:.4f}°",
        )

        ax.set_xlabel("Projection distance to lane center (°)", fontsize=10)
        ax.set_ylabel("Probability density", fontsize=10)
        ax.set_title(
            "Adaptive Threshold via Distance Distribution",
            fontsize=11,
            fontweight="bold",
        )

        ax.legend(fontsize=8.5, facecolor="#FFFFFF", edgecolor="#AAAAAA")
        ax.grid(True, ls="--", lw=0.5, color="#CCCCCC", alpha=0.7)

        for sp in ax.spines.values():
            sp.set_color("#333333")
            sp.set_linewidth(0.8)

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")

        return ax


# ============================================================
# Module 2 : MultiDimFeatureExtractor
# ============================================================

class MultiDimFeatureExtractor:
    """
    多维偏差特征提取 + CAS 综合异常评分。

    特征:
      F1: dist_to_lane
      F2: -cos_theta，表示逆向航行贡献
      F3: delta_sog
      F4: delta_tau

    CAS:
      CAS = w1*f1 + w2*f2 + w3*f3 + w4*f4
    """

    RISK_COLOR = {
        "GREEN": "#2CA02C",
        "ORANGE": "#FF7F0E",
        "RED": "#D62728",
    }

    def __init__(
        self,
        extractor: BSplinePatternExtractor,
        lane_threshold: float,
        ref_sog: Optional[np.ndarray] = None,
        ref_tau: Optional[np.ndarray] = None,
        sog_range: float = 20.0,
    ):
        self.extractor = extractor
        self.threshold = max(float(lane_threshold), 1e-9)
        self.ref_sog = ref_sog
        self.ref_tau = ref_tau
        self.sog_range = sog_range
        self._u_eval = extractor.u_eval_

    @classmethod
    def build_ref_curves(
        cls,
        df_ref: pd.DataFrame,
        extractor: BSplinePatternExtractor,
        max_trajs: int = 200,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        从参考簇构建参考 SOG 曲线和参考时间进度曲线。
        """
        df_ref = normalize_traj_columns(df_ref)

        u_eval = extractor.u_eval_

        if u_eval is None:
            raise RuntimeError("extractor.u_eval_ 为空，请先拟合 B 样条。")

        marks = df_ref["mmsi_mark"].drop_duplicates().values[:max_trajs]

        sog_mat = []
        tau_mat = []

        for mk in marks:
            grp = df_ref[df_ref["mmsi_mark"] == mk].sort_values("acq_time")

            if len(grp) < 3:
                continue

            lon = grp["longitude"].values.astype(float)
            lat = grp["latitude"].values.astype(float)
            sog = grp["sog"].values.astype(float)

            s = _haversine_cumulative(lon, lat)

            if s[-1] < 1e-6:
                continue

            unique_s, unique_idx = np.unique(s, return_index=True)

            if len(unique_s) < 3:
                continue

            s = unique_s
            u_traj = s / s[-1]

            sog = sog[unique_idx]
            grp_unique = grp.iloc[unique_idx].copy()

            t = (
                grp_unique["acq_time"] - grp_unique["acq_time"].iloc[0]
            ).dt.total_seconds().values

            tmax = t[-1]
            tau = t / tmax if tmax > 0 else np.linspace(0, 1, len(grp_unique))

            try:
                sog_i = interp1d(
                    u_traj,
                    sog,
                    kind="linear",
                    bounds_error=False,
                    fill_value=(sog[0], sog[-1]),
                )(u_eval)

                tau_i = interp1d(
                    u_traj,
                    tau,
                    kind="linear",
                    bounds_error=False,
                    fill_value=(0.0, 1.0),
                )(u_eval)

                sog_mat.append(sog_i)
                tau_mat.append(tau_i)

            except Exception:
                continue

        if not sog_mat:
            return np.zeros(len(u_eval)), np.linspace(0, 1, len(u_eval))

        return (
            np.median(np.asarray(sog_mat), axis=0),
            np.median(np.asarray(tau_mat), axis=0),
        )

    def extract(
        self,
        df_test: pd.DataFrame,
        base_result: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        在 WrongWayDetector 结果基础上补充:
          delta_sog, delta_tau, cas_score, risk_level
        """
        df_test = normalize_traj_columns(df_test)
        df_test = df_test.sort_values("acq_time").reset_index(drop=True)

        result = base_result.copy().reset_index(drop=True)

        n = min(len(df_test), len(result))
        df_test = df_test.iloc[:n].copy()
        result = result.iloc[:n].copy()

        sog_vals = df_test["sog"].values.astype(float)

        t = (
            df_test["acq_time"] - df_test["acq_time"].iloc[0]
        ).dt.total_seconds().values

        tmax = t[-1]
        tau_vals = t / tmax if tmax > 0 else np.linspace(0, 1, n)

        delta_sog = np.zeros(n)
        delta_tau = np.zeros(n)

        for i in range(n):
            idx_u = int(np.argmin(np.abs(self._u_eval - result["u_star"].iloc[i])))

            if self.ref_sog is not None:
                delta_sog[i] = sog_vals[i] - self.ref_sog[idx_u]

            if self.ref_tau is not None:
                delta_tau[i] = tau_vals[i] - self.ref_tau[idx_u]

        result["delta_sog"] = delta_sog
        result["delta_tau"] = delta_tau

        # 四维归一化特征
        f1 = np.clip(result["dist_to_lane"].values / self.threshold, 0, 1)
        f2 = np.clip(-result["cos_theta"].values, 0, 1)
        f3 = np.clip(np.abs(delta_sog) / max(self.sog_range, 1.0), 0, 1)
        f4 = np.clip(np.abs(delta_tau), 0, 1)

        cas = (
            CAS_WEIGHT_DIST * f1
            + CAS_WEIGHT_COS * f2
            + CAS_WEIGHT_SOG * f3
            + CAS_WEIGHT_TAU * f4
        )

        result["cas_score"] = np.round(cas, 4)

        result["risk_level"] = np.where(
            cas < CAS_GREEN,
            "GREEN",
            np.where(cas < CAS_ORANGE, "ORANGE", "RED"),
        )

        print(f"  {_ts()} [Feature] 多维特征提取完成")

        vc = result["risk_level"].value_counts()

        print(
            f"         GREEN={vc.get('GREEN', 0)}  "
            f"ORANGE={vc.get('ORANGE', 0)}  "
            f"RED={vc.get('RED', 0)}"
        )

        return result


# ============================================================
# Module 3 : SemanticAttributionEngine
# ============================================================

class SemanticAttributionEngine:
    """
    段级时空定位与语义归因决策引擎。
    """

    ATTR_COLOR = {
        "正常 Normal": "#2CA02C",
        "逆行 Wrong-Way": "#D62728",
        "偏航出界 Deviate": "#FF7F0E",
        "超速异常 Overspeed": "#9467BD",
        "等泊减速 Berthing": "#1F77B4",
        "绕行规避 Detour": "#8C564B",
        "轻度偏离 Minor": "#BCBD22",
    }

    def __init__(self, lane_threshold: float):
        self.threshold = max(float(lane_threshold), 1e-9)

    def run(self, result: pd.DataFrame) -> pd.DataFrame:
        """
        对点级检测结果进行连续风险段合并与语义归因。
        """
        required_cols = [
            "acq_time",
            "risk_level",
            "u_star",
            "cas_score",
            "cos_theta",
            "dist_to_lane",
            "delta_sog",
            "delta_tau",
        ]

        _ensure_columns(result, required_cols, "点级检测结果")

        df = result.copy().reset_index(drop=True)
        df["acq_time"] = pd.to_datetime(df["acq_time"])

        df["_seg"] = (df["risk_level"] != df["risk_level"].shift(1)).cumsum()

        rows = []

        for seg_id, grp in df.groupby("_seg"):
            rows.append(
                {
                    "segment_id": int(seg_id),
                    "dominant_risk": grp["risk_level"].iloc[0],
                    "n_points": len(grp),
                    "u_start": round(float(grp["u_star"].min()), 3),
                    "u_end": round(float(grp["u_star"].max()), 3),
                    "time_start": grp["acq_time"].iloc[0],
                    "time_end": grp["acq_time"].iloc[-1],
                    "mean_cas": round(float(grp["cas_score"].mean()), 4),
                    "cos_theta_mean": round(float(grp["cos_theta"].mean()), 4),
                    "dist_mean": round(float(grp["dist_to_lane"].mean()), 6),
                    "delta_sog_mean": round(float(grp["delta_sog"].mean()), 3),
                    "delta_tau_mean": round(float(grp["delta_tau"].mean()), 4),
                }
            )

        seg_df = pd.DataFrame(rows)

        attrs = []
        confs = []

        for _, r in seg_df.iterrows():
            cos = r["cos_theta_mean"]
            dist = r["dist_mean"]
            dsog = r["delta_sog_mean"]
            risk = r["dominant_risk"]
            mean_cas = r["mean_cas"]

            if risk == "GREEN":
                attr = "正常 Normal"
                conf = round(max(0.0, 1.0 - mean_cas), 3)
            elif cos < -0.5:
                attr = "逆行 Wrong-Way"
                conf = round(min(1.0, abs(cos)), 3)
            elif dist > 2.0 * self.threshold:
                attr = "偏航出界 Deviate"
                conf = round(min(1.0, dist / (3.0 * self.threshold)), 3)
            elif dsog > 5.0:
                attr = "超速异常 Overspeed"
                conf = round(min(1.0, dsog / 10.0), 3)
            elif dsog < -5.0:
                attr = "等泊减速 Berthing"
                conf = round(min(1.0, abs(dsog) / 10.0), 3)
            elif dist > self.threshold and cos > 0:
                attr = "绕行规避 Detour"
                conf = round(min(1.0, dist / (2.0 * self.threshold)), 3)
            else:
                attr = "轻度偏离 Minor"
                conf = round(mean_cas, 3)

            attrs.append(attr)
            confs.append(conf)

        seg_df["attribution"] = attrs
        seg_df["confidence"] = confs

        seg_df["explanation"] = seg_df.apply(self._make_explanation, axis=1)

        print(f"  {_ts()} [Attribution] 段级归因完成，共 {len(seg_df)} 段")

        for _, r in seg_df.iterrows():
            sym = {"GREEN": "G", "ORANGE": "O", "RED": "R"}.get(r["dominant_risk"], "-")
            print(
                f"    Seg{int(r['segment_id']):>2d} [{sym}] "
                f"u=[{r['u_start']:.2f},{r['u_end']:.2f}] "
                f"CAS={r['mean_cas']:.3f} "
                f"→ {r['attribution']} (conf={r['confidence']:.2f})"
            )

        return seg_df

    @staticmethod
    def _make_explanation(row: pd.Series) -> str:
        attr = row["attribution"]
        cos = row["cos_theta_mean"]
        dist = row["dist_mean"]
        dsog = row["delta_sog_mean"]

        if "Wrong-Way" in attr:
            return (
                f"航向与标准航行方向显著相反，平均 cosθ={cos:.2f}，"
                "可能存在逆向航行行为。"
            )

        if "Deviate" in attr:
            return (
                f"轨迹相对标准航道出现持续横向偏离，平均偏离距离={dist:.5f}°，"
                "可能存在偏航、绕行或避让行为。"
            )

        if "Overspeed" in attr:
            return (
                f"航速显著高于参考模式，平均 ΔSOG={dsog:.1f} kt，"
                "可能存在异常加速或超速航行。"
            )

        if "Berthing" in attr:
            return (
                f"航速显著低于参考模式，平均 ΔSOG={dsog:.1f} kt，"
                "可能处于靠泊、等待或低速避让状态。"
            )

        if "Detour" in attr:
            return (
                f"航向基本一致但空间偏离较大，平均偏离距离={dist:.5f}°，"
                "可能存在绕行或规避行为。"
            )

        if "Normal" in attr:
            return "航迹与标准模式基本一致，未检测到明显异常。"

        return "存在轻度偏离，但尚未满足明确异常类型判据。"


# ============================================================
# Module 4 : SituationPlotter
# ============================================================

class SituationPlotter:
    """
    五面板风险态势与归因综合图。
    """

    RISK_COLOR = MultiDimFeatureExtractor.RISK_COLOR
    ATTR_COLOR = SemanticAttributionEngine.ATTR_COLOR

    def plot(
        self,
        result: pd.DataFrame,
        seg_df: pd.DataFrame,
        extractor: BSplinePatternExtractor,
        threshold: float,
        od_name: str,
        save_path: Optional[str | Path] = None,
        show: bool = True,
    ) -> None:
        fig = plt.figure(figsize=(22, 11), facecolor="#FFFFFF")

        gs = gridspec.GridSpec(
            2,
            3,
            figure=fig,
            left=0.06,
            right=0.97,
            top=0.91,
            bottom=0.08,
            hspace=0.42,
            wspace=0.30,
        )

        ax_a = fig.add_subplot(gs[0, 0])
        ax_b = fig.add_subplot(gs[0, 1])
        ax_c = fig.add_subplot(gs[0, 2])
        ax_d = fig.add_subplot(gs[1, 0])
        ax_e = fig.add_subplot(gs[1, 1:])

        self._panel_a(ax_a, result, extractor, threshold)
        self._panel_b(ax_b, result)
        self._panel_c(ax_c, seg_df)
        self._panel_d(ax_d, result, threshold)
        self._panel_e(ax_e, result)

        fig.suptitle(
            f"Risk Situation & Semantic Attribution Dashboard | {od_name}",
            fontsize=14,
            fontweight="bold",
            y=0.97,
        )

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
            print(f"  {_ts()} [Plot] 图像已保存: {save_path}")

        if show:
            plt.show()

        plt.close(fig)

    @staticmethod
    def _style(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
        ax.set_facecolor("#FFFFFF")
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8)

        if xlabel:
            ax.set_xlabel(xlabel, fontsize=9)

        if ylabel:
            ax.set_ylabel(ylabel, fontsize=9)

        ax.tick_params(labelsize=8, direction="in", length=3)
        ax.grid(True, ls="--", lw=0.5, color="#CCCCCC", alpha=0.7)

        for sp in ax.spines.values():
            sp.set_color("#333333")
            sp.set_linewidth(0.8)

    def _panel_a(self, ax, result, extractor, threshold):
        curve = extractor.curve_pts_
        tangent = extractor.tangent_pts_

        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

        upper = curve + threshold * normal
        lower = curve - threshold * normal

        px = np.concatenate([upper[:, 0], lower[::-1, 0]])
        py = np.concatenate([upper[:, 1], lower[::-1, 1]])

        ax.fill(px, py, color="#2CA02C", alpha=0.10, zorder=1)
        ax.plot(curve[:, 0], curve[:, 1], color="#333333", lw=2.0, zorder=4, label="Lane C(u)")

        for risk, grp in result.groupby("risk_level"):
            ax.scatter(
                grp["longitude"],
                grp["latitude"],
                c=self.RISK_COLOR.get(risk, "#999999"),
                s=8,
                alpha=0.6,
                zorder=3,
                label=f"{risk} (N={len(grp)})",
            )

        step = max(1, len(curve) // 10)

        for i in range(0, len(curve), step):
            ax.annotate(
                "",
                xy=(curve[i, 0] + tangent[i, 0] * 0.002, curve[i, 1] + tangent[i, 1] * 0.002),
                xytext=(curve[i, 0], curve[i, 1]),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0),
            )

        ax.legend(fontsize=7.5, loc="upper left", facecolor="#FFFFFF", edgecolor="#AAAAAA")
        self._style(ax, "Panel A — Geographic Risk Distribution", "Longitude (°E)", "Latitude (°N)")

    def _panel_b(self, ax, result):
        u = result["u_star"].values
        cas = result["cas_score"].values
        risk = result["risk_level"].values

        ax.axhspan(0, CAS_GREEN, color="#2CA02C", alpha=0.07)
        ax.axhspan(CAS_GREEN, CAS_ORANGE, color="#FF7F0E", alpha=0.07)
        ax.axhspan(CAS_ORANGE, 1.05, color="#D62728", alpha=0.07)

        ax.axhline(CAS_GREEN, color="#FF7F0E", lw=1.0, ls="--", alpha=0.8)
        ax.axhline(CAS_ORANGE, color="#D62728", lw=1.0, ls="--", alpha=0.8)

        for i in range(len(u) - 1):
            ax.plot(
                u[i:i + 2],
                cas[i:i + 2],
                color=self.RISK_COLOR.get(risk[i], "#999999"),
                lw=1.5,
                alpha=0.85,
            )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)

        self._style(ax, "Panel B — CAS Score along Trajectory", "Normalized arc-length u", "CAS Score")

    def _panel_c(self, ax, seg_df):
        anom = seg_df[seg_df["attribution"] != "正常 Normal"]

        if anom.empty:
            ax.text(
                0.5,
                0.5,
                "No anomaly segments detected",
                ha="center",
                va="center",
                fontsize=10,
                transform=ax.transAxes,
                color="#2CA02C",
            )
            self._style(ax, "Panel C — Segment Attribution (Gantt)")
            return

        y_labels = anom["attribution"].unique().tolist()
        y_map = {lb: i for i, lb in enumerate(y_labels)}

        for _, r in anom.iterrows():
            y = y_map[r["attribution"]]
            x0 = r["u_start"]
            x1 = r["u_end"]

            c = self.ATTR_COLOR.get(r["attribution"], "#AAAAAA")

            ax.barh(
                y,
                max(x1 - x0, 0.01),
                left=x0,
                height=0.5,
                color=c,
                alpha=0.78,
                edgecolor="#333333",
                lw=0.5,
            )

            if x1 - x0 > 0.04:
                ax.text(
                    (x0 + x1) / 2,
                    y,
                    f"{r['confidence']:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white",
                    fontweight="bold",
                )

        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels, fontsize=7.5)
        ax.set_xlim(0, 1)

        self._style(ax, "Panel C — Segment Attribution (Gantt)", "Normalized arc-length u")

    def _panel_d(self, ax, result, threshold):
        dist = result["dist_to_lane"].values

        ax.hist(dist, bins=50, density=True, color="#1F77B4", alpha=0.55, label="dist_to_lane")

        ax.axvline(
            threshold,
            color="#D62728",
            lw=2.0,
            ls="-.",
            label=f"Threshold = {threshold:.4f}°",
        )

        ax.legend(fontsize=8.5, facecolor="#FFFFFF", edgecolor="#AAAAAA")

        self._style(ax, "Panel D — Distance Distribution & Threshold", "Projection distance (°)", "Density")

    def _panel_e(self, ax, result):
        features = ["dist_to_lane", "delta_sog", "delta_tau", "cas_score"]
        f_labels = ["Dist (°)", "ΔSOG (kt)", "Δτ", "CAS"]
        risks = ["GREEN", "ORANGE", "RED"]

        x = np.arange(len(features))
        width = 0.22

        glb_max = [max(float(result[f].abs().max()), 1e-9) for f in features]

        for ri, risk in enumerate(risks):
            grp = result[result["risk_level"] == risk]

            if grp.empty:
                continue

            means = [float(grp[f].mean()) for f in features]
            stds = [float(grp[f].std()) if len(grp) > 1 else 0.0 for f in features]

            mean_norm = [m / gm for m, gm in zip(means, glb_max)]
            std_norm = [s / gm for s, gm in zip(stds, glb_max)]

            ax.bar(
                x + ri * width,
                mean_norm,
                width,
                color=self.RISK_COLOR[risk],
                alpha=0.72,
                yerr=std_norm,
                capsize=3,
                error_kw={"lw": 0.8, "ecolor": "#333333"},
                label=f"{risk} (N={len(grp)})",
            )

        ax.set_xticks(x + width)
        ax.set_xticklabels(f_labels, fontsize=9)
        ax.set_ylabel("Normalized feature value (mean ± std)", fontsize=9)

        ax.legend(fontsize=8.5, facecolor="#FFFFFF", edgecolor="#AAAAAA")

        self._style(ax, "Panel E — Multi-dimensional Feature by Risk Level")


# ============================================================
# 演示型 main
# ============================================================

def main(
    od_name: Optional[str] = None,
    ref_cluster: int | str = 0,
    show_plot: bool = False,
):
    """
    独立运行 anomaly_explanation.py 时的演示入口。

    正式批量检测建议由 anomaly_detection.py 调用本模块。
    """
    traj_file = Path(PREPROCESSED_FILE)
    cluster_file = Path(CLUSTER_LABEL_FILE)

    if not traj_file.exists():
        raise FileNotFoundError(f"找不到预处理轨迹文件: {traj_file}")

    if not cluster_file.exists():
        raise FileNotFoundError(f"找不到聚类标签文件: {cluster_file}")

    print(f"\n{'═' * 60}")
    print("  Anomaly Explanation Demo")
    print(f"  {_ts()}")
    print(f"{'═' * 60}")

    df_traj = pd.read_csv(traj_file)
    df_cl = pd.read_csv(cluster_file)

    df_traj = normalize_traj_columns(df_traj)
    df_cl = normalize_cluster_columns(df_cl)

    merged = df_traj.merge(df_cl, on="mmsi_mark", how="inner")

    if merged.empty:
        raise ValueError("轨迹数据与聚类标签合并后为空。")

    if od_name is None:
        od_name = merged["od_pair"].value_counts().idxmax()
        df_od_tmp = merged[merged["od_pair"] == od_name]
        ref_cluster = df_od_tmp["cluster_label"].value_counts().idxmax()

    print(f"  O-D: {od_name}")
    print(f"  Reference cluster: {ref_cluster}")

    df_od = merged[merged["od_pair"] == od_name].copy()
    df_ref = df_od[df_od["cluster_label"] == ref_cluster].copy()

    ref_marks = df_ref["mmsi_mark"].drop_duplicates().values

    tensor, _ = _build_resampled_tensor(ref_marks, df_od, N_CTRL_PTS)

    if tensor is None:
        raise ValueError("参考簇无有效轨迹。")

    extractor = BSplinePatternExtractor()
    extractor.fit(tensor)

    est = AdaptiveThresholdEstimator(k_sigma=2.0)
    est.fit(extractor, df_ref, proj_grid=200)
    threshold = est.threshold_

    threshold_fig = Path(FIGURE_DIR) / "threshold_distribution.png"

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#FFFFFF")
    est.plot_distribution(ax=ax, save_path=threshold_fig)
    plt.close(fig)

    detector_tmp = WrongWayDetector(extractor, lane_half_width=threshold)

    # 选择参考簇中点数最多的一条轨迹作为演示
    candidate_marks = (
        df_ref.groupby("mmsi_mark")["acq_time"]
        .count()
        .sort_values(ascending=False)
        .head(30)
        .index
        .tolist()
    )

    if not candidate_marks:
        raise ValueError("没有可用于演示的轨迹。")

    best_mark = candidate_marks[0]

    df_test = (
        df_od[df_od["mmsi_mark"] == best_mark]
        .sort_values("acq_time")
        .reset_index(drop=True)
    )

    print(f"  Demo trajectory: mmsi_mark={best_mark}, points={len(df_test)}")

    ref_sog, ref_tau = MultiDimFeatureExtractor.build_ref_curves(df_ref, extractor)

    base_res = detector_tmp.detect_trajectory(df_test, use_cog=True)

    feat = MultiDimFeatureExtractor(
        extractor=extractor,
        lane_threshold=threshold,
        ref_sog=ref_sog,
        ref_tau=ref_tau,
        sog_range=20.0,
    )

    full_result = feat.extract(df_test, base_res)

    engine = SemanticAttributionEngine(lane_threshold=threshold)
    seg_df = engine.run(full_result)

    safe = _safe_name(od_name)

    point_path = Path(RESULT_DIR) / f"explanation_point_{safe}.csv"
    seg_path = Path(RESULT_DIR) / f"explanation_segment_{safe}.csv"

    full_result.to_csv(point_path, index=False, encoding="utf-8-sig")
    seg_df.to_csv(seg_path, index=False, encoding="utf-8-sig")

    print(f"  点级解释结果已保存: {point_path}")
    print(f"  段级解释结果已保存: {seg_path}")

    plotter = SituationPlotter()

    fig_path = Path(FIGURE_DIR) / f"situation_{safe}.png"

    plotter.plot(
        result=full_result,
        seg_df=seg_df,
        extractor=extractor,
        threshold=threshold,
        od_name=od_name,
        save_path=fig_path,
        show=show_plot,
    )

    print(f"\n{'═' * 60}")
    print("  Anomaly Explanation Demo Finished")
    print(f"{'═' * 60}\n")

    return full_result, seg_df


if __name__ == "__main__":
    main(show_plot=False)