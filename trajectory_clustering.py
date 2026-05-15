# -*- coding: utf-8 -*-
"""
=============================================================
  trajectory_clustering.py
  3TD-TSM + DPC 轨迹语义聚类系统
  ------------------------------------------------------------
  Module 1 : SpatioTemporalNormalizer
             轨迹时空参数化归一化

  Module 2 : ThreeTDSimilarity
             三维时空方向感知相似度矩阵计算

  Module 3 : DensityPeakClusterer
             DPC 密度峰值聚类

  Module 4 : ODClusterPipeline
             O-D 分组端到端聚类管线

  输入:
    data/processed/preprocessed_result.csv
    data/results/od_trajectory_labels.csv

  输出:
    data/results/trajectory_cluster_labels.csv
    figures/dg_*.png
    figures/cluster_*.png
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
from matplotlib.lines import Line2D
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

try:
    from config import (
        PREPROCESSED_FILE,
        OD_LABEL_FILE,
        CLUSTER_LABEL_FILE,
        RESULT_DIR,
        FIGURE_DIR,
        N_RESAMPLE,
        W_XY,
        W_TAU,
        W_SOG,
        W_COG,
        DC_PERCENTILE,
        DPC_MIN_CLUSTER_SIZE,
        OD_MIN_TRAJ,
    )
except Exception as exc:
    raise RuntimeError(
        "无法导入 config.py。请确认 config.py 位于项目根目录：\n"
        "D:/file/3临时任务/AIS_Anomaly_Detection/config.py\n"
        "并且包含 PREPROCESSED_FILE、OD_LABEL_FILE、CLUSTER_LABEL_FILE、"
        "RESULT_DIR、FIGURE_DIR、N_RESAMPLE、W_XY、W_TAU、W_SOG、"
        "W_COG、DC_PERCENTILE、DPC_MIN_CLUSTER_SIZE、OD_MIN_TRAJ。"
    ) from exc


# ============================================================
# 工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _sep(char: str = "─", width: int = 60) -> str:
    return char * width


def _ensure_columns(df: pd.DataFrame, required_cols: list[str], name: str = "DataFrame") -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 缺少必要字段: {missing}")


def _safe_name(name: str) -> str:
    return (
        str(name)
        .replace(" ", "_")
        .replace("→", "to")
        .replace("/", "-")
        .replace("\\", "-")
        .replace(":", "-")
    )


def normalize_traj_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一聚类阶段的轨迹字段名。

    目标字段:
      mmsi_mark, longitude, latitude, acq_time, sog, cog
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

    if "traj_id" in df.columns and "mmsi_mark" not in df.columns:
        rename_map["traj_id"] = "mmsi_mark"

    # 聚类阶段统一使用 sog
    if "speed" in df.columns and "sog" not in df.columns:
        rename_map["speed"] = "sog"

    if rename_map:
        df = df.rename(columns=rename_map)

    _ensure_columns(
        df,
        ["mmsi_mark", "longitude", "latitude", "acq_time", "sog", "cog"],
        "预处理轨迹文件",
    )

    df["acq_time"] = pd.to_datetime(df["acq_time"], errors="coerce")

    df = df.dropna(
        subset=["mmsi_mark", "longitude", "latitude", "acq_time", "sog", "cog"]
    ).copy()

    df["longitude"] = df["longitude"].astype(float)
    df["latitude"] = df["latitude"].astype(float)
    df["sog"] = pd.to_numeric(df["sog"], errors="coerce").fillna(0.0)
    df["cog"] = pd.to_numeric(df["cog"], errors="coerce").fillna(0.0) % 360.0

    return df


# ============================================================
# Module 1 : SpatioTemporalNormalizer
# ============================================================

class SpatioTemporalNormalizer:
    """
    轨迹时空参数化归一化器。

    输出张量:
      shape = (n_trajectories, n_resample, 5)

    特征顺序:
      [longitude, latitude, tau, sog, cog]
    """

    def __init__(self, n_resample: int = N_RESAMPLE):
        self.n_resample = n_resample
        self.marks_: list = []

    @staticmethod
    def _haversine_cumulative(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """
        向量化 Haversine 累积弧长，单位为海里。
        """
        lon_r = np.radians(lon)
        lat_r = np.radians(lat)

        dlon = np.diff(lon_r)
        dlat = np.diff(lat_r)

        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(lat_r[:-1]) * np.cos(lat_r[1:]) * np.sin(dlon / 2.0) ** 2
        )

        seg_dist = 2 * 6371.0 / 1.852 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

        return np.concatenate([[0.0], np.cumsum(seg_dist)])

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Parameters
        ----------
        df : DataFrame
            单个 O-D 组内的轨迹点数据。

        Returns
        -------
        tensor : ndarray
            shape = (M, N, 5)
        """
        df = normalize_traj_columns(df)
        df = df.sort_values(["mmsi_mark", "acq_time"]).copy()

        marks = df["mmsi_mark"].drop_duplicates().tolist()

        tensor_list = []
        valid_marks = []

        for mk in marks:
            grp = df[df["mmsi_mark"] == mk].sort_values("acq_time").reset_index(drop=True)

            if len(grp) < 3:
                continue

            lon = grp["longitude"].values.astype(float)
            lat = grp["latitude"].values.astype(float)
            sog = grp["sog"].values.astype(float)
            cog = grp["cog"].values.astype(float)

            # 时间归一化
            t_sec = (
                grp["acq_time"] - grp["acq_time"].iloc[0]
            ).dt.total_seconds().values

            t_max = t_sec[-1]
            tau = t_sec / t_max if t_max > 0 else np.linspace(0, 1, len(grp))

            # 累积弧长参数化
            s = self._haversine_cumulative(lon, lat)
            s_max = s[-1]

            if s_max < 1e-6:
                continue

            # 去除重复弧长点，避免 interp1d 报错
            unique_s, unique_idx = np.unique(s, return_index=True)

            if len(unique_s) < 3:
                continue

            lon = lon[unique_idx]
            lat = lat[unique_idx]
            tau = tau[unique_idx]
            sog = sog[unique_idx]
            cog = cog[unique_idx]
            s = unique_s

            s_grid = np.linspace(0, s[-1], self.n_resample)

            lon_i = interp1d(s, lon, kind="linear", fill_value="extrapolate")(s_grid)
            lat_i = interp1d(s, lat, kind="linear", fill_value="extrapolate")(s_grid)
            tau_i = interp1d(s, tau, kind="linear", fill_value="extrapolate")(s_grid)
            sog_i = interp1d(s, sog, kind="linear", fill_value="extrapolate")(s_grid)

            # COG 循环插值
            cog_r = np.radians(cog)
            sin_i = interp1d(s, np.sin(cog_r), kind="linear", fill_value="extrapolate")(s_grid)
            cos_i = interp1d(s, np.cos(cog_r), kind="linear", fill_value="extrapolate")(s_grid)
            cog_i = np.degrees(np.arctan2(sin_i, cos_i)) % 360.0

            traj_arr = np.column_stack([lon_i, lat_i, tau_i, sog_i, cog_i])

            tensor_list.append(traj_arr)
            valid_marks.append(mk)

        self.marks_ = valid_marks

        if not tensor_list:
            raise ValueError("无有效轨迹，请检查输入数据或 O-D 分组。")

        tensor = np.stack(tensor_list, axis=0)

        return tensor


# ============================================================
# Module 2 : ThreeTDSimilarity
# ============================================================

class ThreeTDSimilarity:
    """
    方向感知 3TD-TSM 距离矩阵计算器。

    距离定义:
      d = w_xy·Δxy + w_tau·Δτ + w_sog·Δsog + w_cog·Δcog
    """

    def __init__(
        self,
        w_xy: float = W_XY,
        w_tau: float = W_TAU,
        w_sog: float = W_SOG,
        w_cog: float = W_COG,
    ):
        weight_sum = w_xy + w_tau + w_sog + w_cog

        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(f"权重之和必须为 1.0，当前为 {weight_sum}")

        self.w_xy = w_xy
        self.w_tau = w_tau
        self.w_sog = w_sog
        self.w_cog = w_cog

        self.dist_matrix_: Optional[np.ndarray] = None
        self.sim_matrix_: Optional[np.ndarray] = None
        self.d_xy_nm_: Optional[np.ndarray] = None

    @staticmethod
    def _haversine_broadcast(
        lon_i: np.ndarray,
        lat_i: np.ndarray,
        lon_j: np.ndarray,
        lat_j: np.ndarray,
    ) -> np.ndarray:
        """
        广播 Haversine，返回距离，单位为海里。
        """
        lon_i_r = np.radians(lon_i)
        lat_i_r = np.radians(lat_i)
        lon_j_r = np.radians(lon_j)
        lat_j_r = np.radians(lat_j)

        dlon = lon_j_r - lon_i_r
        dlat = lat_j_r - lat_i_r

        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(lat_i_r) * np.cos(lat_j_r) * np.sin(dlon / 2.0) ** 2
        )

        return 2 * 6371.0 / 1.852 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    def compute(self, tensor: np.ndarray) -> np.ndarray:
        """
        计算轨迹间 3TD 距离矩阵。
        """
        m, n, f = tensor.shape

        if f < 5:
            raise ValueError("输入张量最后一维至少需要 5 个特征: [lon, lat, tau, sog, cog]")

        print(
            f"  {_ts()} 构建 {m}×{m} 3TD 距离矩阵 "
            f"(张量 {m}×{n}×{f})"
        )

        t0 = time.time()

        lon = tensor[:, :, 0]
        lat = tensor[:, :, 1]
        tau = tensor[:, :, 2]
        sog = tensor[:, :, 3]
        cog = tensor[:, :, 4]

        lon_i = lon[:, np.newaxis, :]
        lon_j = lon[np.newaxis, :, :]

        lat_i = lat[:, np.newaxis, :]
        lat_j = lat[np.newaxis, :, :]

        tau_i = tau[:, np.newaxis, :]
        tau_j = tau[np.newaxis, :, :]

        sog_i = sog[:, np.newaxis, :]
        sog_j = sog[np.newaxis, :, :]

        cog_i = cog[:, np.newaxis, :]
        cog_j = cog[np.newaxis, :, :]

        d_xy = self._haversine_broadcast(lon_i, lat_i, lon_j, lat_j)

        d_tau = np.abs(tau_i - tau_j)

        sog_range = sog.max() - sog.min()
        sog_range = sog_range if sog_range > 1e-6 else 1.0
        d_sog = np.abs(sog_i - sog_j) / sog_range

        raw_cog_diff = np.abs(cog_i - cog_j)
        d_cog_deg = np.minimum(raw_cog_diff, 360.0 - raw_cog_diff)
        d_cog = d_cog_deg / 180.0

        xy_max = d_xy.max()
        xy_max = xy_max if xy_max > 1e-9 else 1.0
        d_xy_norm = d_xy / xy_max

        dist = (
            self.w_xy * d_xy_norm.mean(axis=2)
            + self.w_tau * d_tau.mean(axis=2)
            + self.w_sog * d_sog.mean(axis=2)
            + self.w_cog * d_cog.mean(axis=2)
        )

        dist = (dist + dist.T) / 2.0
        np.fill_diagonal(dist, 0.0)

        positive = dist[dist > 0]
        sigma = positive.mean() if len(positive) > 0 else 1.0

        sim = np.exp(-dist / sigma)

        self.dist_matrix_ = dist
        self.sim_matrix_ = sim
        self.d_xy_nm_ = d_xy.mean(axis=2)

        d_mean = positive.mean() if len(positive) > 0 else 0.0

        print(
            f"  {_ts()} ✓ 距离矩阵完成 ({time.time() - t0:.2f}s) "
            f"d_mean={d_mean:.4f} d_max={dist.max():.4f}"
        )

        return dist


# ============================================================
# Module 3 : DensityPeakClusterer
# ============================================================

class DensityPeakClusterer:
    """
    DPC 密度峰值聚类器。
    """

    def __init__(
        self,
        dc_percentile: float = DC_PERCENTILE,
        min_cluster_size: int = DPC_MIN_CLUSTER_SIZE,
    ):
        self.dc_percentile = dc_percentile
        self.min_cluster_size = min_cluster_size

        self.dc_: Optional[float] = None
        self.rho_: Optional[np.ndarray] = None
        self.delta_: Optional[np.ndarray] = None
        self.nneigh_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.centers_: Optional[list[int]] = None

    def _compute_rho(self, dist: np.ndarray, dc: float) -> np.ndarray:
        """
        高斯核局部密度。
        """
        if dc <= 1e-12:
            dc = 1e-12

        kernel = np.exp(-((dist / dc) ** 2))
        np.fill_diagonal(kernel, 0.0)

        return kernel.sum(axis=1)

    def _compute_delta(
        self,
        dist: np.ndarray,
        rho: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        计算相对距离 delta 与最近高密度邻居。
        """
        m = dist.shape[0]

        rho_i = rho[:, np.newaxis]
        rho_j = rho[np.newaxis, :]

        mask = rho_j > rho_i

        masked = np.where(mask, dist, np.inf)

        delta = masked.min(axis=1)
        nneigh = masked.argmin(axis=1)

        max_rho_idx = int(np.argmax(rho))
        delta[max_rho_idx] = dist[max_rho_idx].max()
        nneigh[max_rho_idx] = max_rho_idx

        # 对没有高密度邻居的点做保护
        invalid = ~np.isfinite(delta)
        delta[invalid] = dist[invalid].max(axis=1)
        nneigh[invalid] = np.argmax(dist[invalid], axis=1)

        return delta, nneigh

    def fit(
        self,
        dist: np.ndarray,
        center_indices: Optional[list[int]] = None,
    ) -> np.ndarray:
        """
        执行 DPC 聚类。
        """
        m = dist.shape[0]

        if m < 2:
            self.labels_ = np.zeros(m, dtype=int)
            self.centers_ = [0] if m == 1 else []
            return self.labels_

        upper_tri = dist[np.triu_indices(m, k=1)]

        if len(upper_tri) == 0:
            dc = 1.0
        else:
            dc = np.percentile(upper_tri, self.dc_percentile)

        dc = dc if dc > 1e-12 else 1e-12

        self.dc_ = float(dc)

        print(f"  {_ts()} dc = {dc:.6f} (第 {self.dc_percentile}% 分位)")

        rho = self._compute_rho(dist, dc)
        self.rho_ = rho

        delta, nneigh = self._compute_delta(dist, rho)
        self.delta_ = delta
        self.nneigh_ = nneigh

        if center_indices is None:
            rho_n = rho / (rho.max() + 1e-12)
            delta_n = delta / (delta.max() + 1e-12)
            gamma = rho_n * delta_n

            gamma_sorted = np.sort(gamma)[::-1]

            if m <= 3:
                n_centers = min(2, m)
            else:
                diffs = np.diff(gamma_sorted)
                search_len = max(1, min(len(diffs), m // 2))
                elbow = int(np.argmin(diffs[:search_len]) + 1)
                n_centers = max(2, min(elbow, max(2, m // 5)))

            center_indices = np.argsort(gamma)[::-1][:n_centers].tolist()

            print(f"  {_ts()} 自动识别 {n_centers} 个密度峰值中心: {center_indices}")

        self.centers_ = center_indices

        labels = np.full(m, -1, dtype=int)
        order = np.argsort(rho)[::-1]

        for k, idx in enumerate(center_indices):
            labels[idx] = k

        for idx in order:
            if labels[idx] == -1:
                labels[idx] = labels[nneigh[idx]]

        # 小簇归为噪声
        unique, counts = np.unique(labels[labels >= 0], return_counts=True)

        noise_clusters = unique[counts < self.min_cluster_size]

        for nc in noise_clusters:
            labels[labels == nc] = -1

        valid_labels = sorted(set(labels[labels >= 0]))

        remap = {old: new for new, old in enumerate(valid_labels)}

        new_labels = np.full_like(labels, -1)

        for old, new in remap.items():
            new_labels[labels == old] = new

        self.labels_ = new_labels

        return new_labels

    def plot_decision_graph(
        self,
        ax: Optional[plt.Axes] = None,
        title: str = "DPC Decision Graph",
        save_path: Optional[str | Path] = None,
    ) -> plt.Axes:
        """
        绘制 DPC 决策图。
        """
        if self.rho_ is None or self.delta_ is None:
            raise RuntimeError("请先调用 fit() 方法。")

        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6), facecolor="#FFFFFF")
            ax.set_facecolor("#FFFFFF")

        rho = self.rho_
        delta = self.delta_

        centers = self.centers_ or []
        non_center = [i for i in range(len(rho)) if i not in centers]

        ax.scatter(
            rho[non_center],
            delta[non_center],
            c="#1F77B4",
            s=30,
            alpha=0.65,
            linewidths=0.3,
            edgecolors="#0D4F8B",
            label="Trajectories",
            zorder=2,
        )

        if centers:
            cx = np.array(centers)

            ax.scatter(
                rho[cx],
                delta[cx],
                c="#D62728",
                s=120,
                marker="*",
                linewidths=0.5,
                edgecolors="#8B0000",
                label=f"Cluster Centers (k={len(centers)})",
                zorder=4,
            )

            for k, idx in enumerate(centers):
                ax.annotate(
                    f"C{k}",
                    (rho[idx], delta[idx]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8,
                    color="#D62728",
                    fontweight="bold",
                )

        ax.set_xlabel(r"Local Density $\rho$", fontsize=12)
        ax.set_ylabel(r"Relative Distance $\delta$", fontsize=12)
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)

        ax.grid(True, linestyle="--", color="#CCCCCC", alpha=0.6, linewidth=0.8)

        for sp in ax.spines.values():
            sp.set_color("#333333")
            sp.set_linewidth(1.0)

        ax.legend(
            fontsize=10,
            loc="upper left",
            facecolor="#FFFFFF",
            edgecolor="#AAAAAA",
        )

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")

        return ax


# ============================================================
# Module 4 : ODClusterPipeline
# ============================================================

class ODClusterPipeline:
    """
    O-D 轨迹语义聚类端到端管线。
    """

    def __init__(
        self,
        traj_file: str | Path = PREPROCESSED_FILE,
        od_file: str | Path = OD_LABEL_FILE,
        od_label_file: Optional[str | Path] = None,
        output_dir: str | Path = RESULT_DIR,
        figure_dir: str | Path = FIGURE_DIR,
        n_resample: int = N_RESAMPLE,
        od_min_traj: int = OD_MIN_TRAJ,
    ):
        # 兼容 run_pipeline.py 里可能使用 od_label_file 参数
        if od_label_file is not None:
            od_file = od_label_file

        self.traj_file = Path(traj_file)
        self.od_file = Path(od_file)
        self.output_dir = Path(output_dir)
        self.figure_dir = Path(figure_dir)

        self.n_resample = n_resample
        self.od_min_traj = od_min_traj

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir.mkdir(parents=True, exist_ok=True)

    def _load(self) -> pd.DataFrame:
        """
        读取轨迹点数据与 OD 标签，并合并。
        """
        if not self.traj_file.exists():
            raise FileNotFoundError(f"找不到预处理轨迹文件: {self.traj_file}")

        if not self.od_file.exists():
            raise FileNotFoundError(f"找不到 OD 标签文件: {self.od_file}")

        print(f"\n{_sep()}")
        print("  [Load] 读取轨迹与 O-D 标签")

        df_traj = pd.read_csv(self.traj_file)
        df_od = pd.read_csv(self.od_file)

        df_traj = normalize_traj_columns(df_traj)

        _ensure_columns(df_od, ["mmsi_mark", "od_pair"], "OD 标签文件")

        merged = df_traj.merge(
            df_od[["mmsi_mark", "od_pair"]],
            on="mmsi_mark",
            how="inner",
        )

        if merged.empty:
            raise ValueError("轨迹点数据与 OD 标签合并后为空，请检查 mmsi_mark 是否一致。")

        print(
            f"  {_ts()} ✓ 载入 {len(df_traj):,} 条点 / "
            f"{df_traj['mmsi_mark'].nunique():,} 条航段"
        )
        print(f"         合并后轨迹点: {len(merged):,}")
        print(f"         有效 O-D 数: {merged['od_pair'].nunique():,}")

        return merged

    def run_single_od(
        self,
        df_od_group: pd.DataFrame,
        od_name: str,
        center_indices: Optional[list[int]] = None,
        show_plot: bool = True,
    ) -> pd.DataFrame:
        """
        对单个 O-D 组执行完整聚类流程。
        """
        safe_name = _safe_name(od_name)
        n_traj = df_od_group["mmsi_mark"].nunique()

        print(f"\n{'═' * 60}")
        print(f"  O-D: {od_name} ({n_traj:,} 条轨迹)")
        print(f"{'═' * 60}")

        if n_traj < self.od_min_traj:
            print(f"  [SKIP] 轨迹数 {n_traj} < 阈值 {self.od_min_traj}")
            return pd.DataFrame()

        # Module 1. 归一化
        print(f"\n{_sep()}")
        print(f"  [M1] 时空归一化，等弧长重采样 N={self.n_resample}")

        t0 = time.time()

        normalizer = SpatioTemporalNormalizer(n_resample=self.n_resample)
        tensor = normalizer.fit_transform(df_od_group)
        marks = normalizer.marks_

        m = tensor.shape[0]

        print(
            f"  {_ts()} ✓ 张量 shape={tensor.shape} "
            f"有效轨迹 {m:,} ({time.time() - t0:.2f}s)"
        )

        if m < self.od_min_traj:
            print(f"  [SKIP] 有效归一化轨迹数 {m} < 阈值 {self.od_min_traj}")
            return pd.DataFrame()

        # Module 2. 3TD 距离矩阵
        print(f"\n{_sep()}")
        print("  [M2] 3TD-TSM 距离矩阵计算")

        sim_calc = ThreeTDSimilarity()
        dist_matrix = sim_calc.compute(tensor)

        # Module 3. DPC 聚类
        print(f"\n{_sep()}")
        print("  [M3] DPC 密度峰值聚类")

        t0 = time.time()

        dpc = DensityPeakClusterer()
        labels = dpc.fit(dist_matrix, center_indices=center_indices)

        dg_path = self.figure_dir / f"dg_{safe_name}.png"

        fig_dg, ax_dg = plt.subplots(figsize=(8, 6), facecolor="#FFFFFF")
        dpc.plot_decision_graph(
            ax=ax_dg,
            title=f"Decision Graph — {od_name}",
            save_path=dg_path,
        )
        plt.close(fig_dg)

        n_clusters = len(set(labels[labels >= 0]))
        n_noise = int((labels == -1).sum())

        print(f"  {_ts()} ✓ 聚类完成 ({time.time() - t0:.2f}s)")
        print(f"         簇数: {n_clusters} | 噪声点: {n_noise} | 有效: {m - n_noise}")

        # 可视化聚类结果
        cluster_fig_path = self.figure_dir / f"cluster_{safe_name}.png"

        self._plot_cluster_result(
            df_od_group=df_od_group,
            od_name=od_name,
            marks=marks,
            labels=labels,
            dpc=dpc,
            n_clusters=n_clusters,
            n_noise=n_noise,
            output_path=cluster_fig_path,
            show_plot=show_plot,
        )

        result_df = pd.DataFrame(
            {
                "mmsi_mark": marks,
                "od_pair": od_name,
                "cluster_label": labels,
            }
        )

        return result_df

    def _plot_cluster_result(
        self,
        df_od_group: pd.DataFrame,
        od_name: str,
        marks: list,
        labels: np.ndarray,
        dpc: DensityPeakClusterer,
        n_clusters: int,
        n_noise: int,
        output_path: Path,
        show_plot: bool = False,
    ) -> None:
        """
        绘制单个 O-D 的聚类结果图。
        """
        fig = plt.figure(figsize=(18, 7), facecolor="#FFFFFF")

        gs = gridspec.GridSpec(
            1,
            3,
            figure=fig,
            left=0.06,
            right=0.97,
            top=0.90,
            bottom=0.10,
            wspace=0.30,
        )

        ax_raw = fig.add_subplot(gs[0])
        ax_dg = fig.add_subplot(gs[1])
        ax_cl = fig.add_subplot(gs[2])

        ax_raw.set_facecolor("#F8F9FA")
        ax_cl.set_facecolor("#F8F9FA")

        ax_raw.set_title(
            "Normalized Trajectories\n(Input)",
            fontsize=11,
            fontweight="bold",
        )

        dpc.plot_decision_graph(
            ax=ax_dg,
            title=f"DPC Decision Graph\n{od_name}",
        )

        ax_cl.set_title(
            f"Clustering Result\n({n_clusters} clusters)",
            fontsize=11,
            fontweight="bold",
        )

        cmap_tab = plt.get_cmap("tab10")
        noise_color = "#AAAAAA"

        legend_handles = []

        mark2label = dict(zip(marks, labels))
        unique_labels = sorted(set(labels[labels >= 0]))

        for mk in marks:
            grp = df_od_group[df_od_group["mmsi_mark"] == mk].sort_values("acq_time")
            lbl = mark2label[mk]

            ax_raw.plot(
                grp["longitude"],
                grp["latitude"],
                color="#1F77B4",
                lw=0.5,
                alpha=0.25,
            )

            if lbl == -1:
                color = noise_color
                alpha = 0.15
            else:
                color = cmap_tab(lbl % 10)
                alpha = 0.45

            ax_cl.plot(
                grp["longitude"],
                grp["latitude"],
                color=color,
                lw=0.6,
                alpha=alpha,
            )

        for lbl in unique_labels:
            cnt = int((labels == lbl).sum())
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=cmap_tab(lbl % 10),
                    lw=2,
                    label=f"Cluster {lbl} (N={cnt})",
                )
            )

        if n_noise > 0:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color=noise_color,
                    lw=1.5,
                    linestyle="--",
                    label=f"Noise (N={n_noise})",
                )
            )

        for ax in [ax_raw, ax_cl]:
            ax.set_xlabel("Longitude (°E)", fontsize=10)
            ax.set_ylabel("Latitude (°N)", fontsize=10)
            ax.grid(True, linestyle="--", color="#CCCCCC", alpha=0.5)

            for sp in ax.spines.values():
                sp.set_color("#333333")
                sp.set_linewidth(1.0)

        ax_cl.legend(
            handles=legend_handles,
            loc="best",
            fontsize=8.5,
            facecolor="#FFFFFF",
            edgecolor="#AAAAAA",
        )

        fig.suptitle(
            f"3TD-DPC Trajectory Clustering | {od_name}",
            fontsize=13,
            fontweight="bold",
            y=0.97,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="#FFFFFF",
        )

        print(f"  {_ts()} 聚类图已保存: {output_path}")

        if show_plot:
            plt.show()

        plt.close(fig)

    def run_all(
        self,
        top_k: Optional[int] = 10,
        show_plot: bool = False,
    ) -> pd.DataFrame:
        """
        对所有或 Top-K O-D 组执行聚类。
        """
        t_all = time.time()

        merged = self._load()

        od_counts = (
            merged.groupby("od_pair")["mmsi_mark"]
            .nunique()
            .sort_values(ascending=False)
        )

        od_counts = od_counts[od_counts >= self.od_min_traj]

        if top_k is not None:
            od_counts = od_counts.head(top_k)

        print(f"\n  待处理 O-D 组: {len(od_counts):,} 个")

        all_results = []

        for od_name, cnt in od_counts.items():
            df_group = merged[merged["od_pair"] == od_name].copy()

            try:
                res = self.run_single_od(
                    df_od_group=df_group,
                    od_name=od_name,
                    center_indices=None,
                    show_plot=show_plot,
                )

                if not res.empty:
                    all_results.append(res)

            except Exception as exc:
                print(f"  [WARNING] O-D {od_name} 聚类失败: {exc}")
                continue

        if not all_results:
            print("\n[WARN] 无有效聚类结果。")
            return pd.DataFrame()

        final_df = pd.concat(all_results, ignore_index=True)

        out_csv = Path(CLUSTER_LABEL_FILE)

        # 如果 output_dir 被用户覆盖，则输出到 output_dir 下
        if self.output_dir != Path(RESULT_DIR):
            out_csv = self.output_dir / "trajectory_cluster_labels.csv"

        out_csv.parent.mkdir(parents=True, exist_ok=True)

        final_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

        print(f"\n{'═' * 60}")
        print(f"  全部聚类完成，总耗时: {time.time() - t_all:.1f}s")
        print(f"  结果已保存: {out_csv}")
        print(f"  涵盖 {len(all_results)} 个 O-D 组 / {len(final_df):,} 条轨迹")
        print(f"{'═' * 60}\n")

        return final_df


# ============================================================
# main
# ============================================================

def main(
    top_k: int = 10,
    show_plot: bool = False,
) -> pd.DataFrame:
    """
    3TD-DPC 聚类入口函数。
    """
    pipeline = ODClusterPipeline(
        traj_file=PREPROCESSED_FILE,
        od_file=OD_LABEL_FILE,
        output_dir=RESULT_DIR,
        figure_dir=FIGURE_DIR,
        n_resample=N_RESAMPLE,
        od_min_traj=OD_MIN_TRAJ,
    )

    return pipeline.run_all(
        top_k=top_k,
        show_plot=show_plot,
    )


if __name__ == "__main__":
    results = main(top_k=10, show_plot=False)
    print(results.head(20))