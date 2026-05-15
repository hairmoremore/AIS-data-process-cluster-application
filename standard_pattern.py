# -*- coding: utf-8 -*-
"""
=============================================================
  standard_pattern.py
  航道标准模式提取 + 基于向量内积的在线异常检测
  ------------------------------------------------------------
  Module 1 : BSplinePatternExtractor
             B 样条标准航线提取

  Module 2 : WrongWayDetector
             基于标准切线向量与船舶运动向量内积的逆向航行检测

  Module 3 : DetectionPipeline
             标准模式构建、抽样检测与可视化输出

  输入:
    data/processed/preprocessed_result.csv
    data/results/trajectory_cluster_labels.csv

  输出:
    data/results/detection_*.csv
    figures/wrongway_*.png

  数学约定:
    标准航线曲线 C(u), u ∈ [0,1]
    切线向量 C'(u) 表示标准通行方向
    cosθ = V_std · V_test
    cosθ < 0 表示运动方向与标准航向相反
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
from scipy.interpolate import splprep, splev, interp1d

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
        CLUSTER_LABEL_FILE,
        RESULT_DIR,
        FIGURE_DIR,
        SPLINE_DEGREE,
        N_CTRL_PTS,
        N_EVAL_PTS,
        LANE_HALF_WIDTH_DEG,
        WRONG_WAY_COS_THRESH,
        PROJ_GRID_N,
        RANDOM_SEED,
    )
except Exception as exc:
    raise RuntimeError(
        "无法导入 config.py。请确认 config.py 位于项目根目录：\n"
        "D:/file/3临时任务/AIS_Anomaly_Detection/config.py\n"
        "并且包含 PREPROCESSED_FILE、CLUSTER_LABEL_FILE、RESULT_DIR、"
        "FIGURE_DIR、SPLINE_DEGREE、N_CTRL_PTS、N_EVAL_PTS、"
        "LANE_HALF_WIDTH_DEG、WRONG_WAY_COS_THRESH、PROJ_GRID_N。"
    ) from exc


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


def normalize_traj_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一标准模式构建阶段的轨迹字段名。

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

    if "speed" in df.columns and "sog" not in df.columns:
        rename_map["speed"] = "sog"

    if rename_map:
        df = df.rename(columns=rename_map)

    _ensure_columns(
        df,
        ["mmsi_mark", "longitude", "latitude", "acq_time", "sog", "cog"],
        "轨迹数据",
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


def normalize_cluster_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    统一聚类标签字段。

    目标字段:
      mmsi_mark, od_pair, cluster_label
    """
    df = df.copy()

    rename_map = {}

    if "traj_id" in df.columns and "mmsi_mark" not in df.columns:
        rename_map["traj_id"] = "mmsi_mark"

    if "route_id" in df.columns and "od_pair" not in df.columns:
        rename_map["route_id"] = "od_pair"

    if "dpc_cluster" in df.columns and "cluster_label" not in df.columns:
        rename_map["dpc_cluster"] = "cluster_label"

    if "cluster" in df.columns and "cluster_label" not in df.columns:
        rename_map["cluster"] = "cluster_label"

    if rename_map:
        df = df.rename(columns=rename_map)

    _ensure_columns(df, ["mmsi_mark", "od_pair", "cluster_label"], "聚类标签文件")

    return df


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

    seg = 2 * 6371.0 / 1.852 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    return np.concatenate([[0.0], np.cumsum(seg)])


def _build_resampled_tensor(
    df_marks,
    df_od: pd.DataFrame,
    n_pts: int,
) -> tuple[Optional[np.ndarray], list]:
    """
    将指定 mmsi_mark 集合的轨迹等弧长重采样为 (M, n_pts, 2) 张量。

    Returns
    -------
    tensor : ndarray or None
        shape = (M, n_pts, 2)
    valid_marks : list
        成功重采样的轨迹 ID。
    """
    df_od = normalize_traj_columns(df_od)

    tensor_list = []
    valid_marks = []

    for mk in df_marks:
        grp = df_od[df_od["mmsi_mark"] == mk].sort_values("acq_time").reset_index(drop=True)

        if len(grp) < 3:
            continue

        lon = grp["longitude"].values.astype(float)
        lat = grp["latitude"].values.astype(float)

        s = _haversine_cumulative(lon, lat)

        if s[-1] < 1e-6:
            continue

        unique_s, unique_idx = np.unique(s, return_index=True)

        if len(unique_s) < 3:
            continue

        lon = lon[unique_idx]
        lat = lat[unique_idx]
        s = unique_s

        s_grid = np.linspace(0, s[-1], n_pts)

        lon_i = interp1d(s, lon, kind="linear", fill_value="extrapolate")(s_grid)
        lat_i = interp1d(s, lat, kind="linear", fill_value="extrapolate")(s_grid)

        tensor_list.append(np.column_stack([lon_i, lat_i]))
        valid_marks.append(mk)

    if not tensor_list:
        return None, []

    return np.stack(tensor_list, axis=0), valid_marks


# ============================================================
# Module 1 : BSplinePatternExtractor
# ============================================================

class BSplinePatternExtractor:
    """
    B 样条标准航线提取器。

    输入:
      tensor_cluster shape = (M, N, 2)

    输出:
      curve_pts_   : 标准航线离散点
      tangent_pts_ : 标准航线单位切线向量
    """

    def __init__(
        self,
        n_ctrl_pts: int = N_CTRL_PTS,
        n_eval_pts: int = N_EVAL_PTS,
        spline_degree: int = SPLINE_DEGREE,
    ):
        self.n_ctrl_pts = n_ctrl_pts
        self.n_eval_pts = n_eval_pts
        self.k = spline_degree

        self.tck_ = None
        self.u_eval_: Optional[np.ndarray] = None
        self.curve_pts_: Optional[np.ndarray] = None
        self.tangent_pts_: Optional[np.ndarray] = None
        self.lane_width_: Optional[float] = None

    def fit(self, tensor_cluster: np.ndarray) -> "BSplinePatternExtractor":
        """
        拟合 B 样条标准航线。
        """
        if tensor_cluster.ndim != 3 or tensor_cluster.shape[2] != 2:
            raise ValueError("tensor_cluster 必须为 shape=(M, N, 2) 的数组。")

        m, n, _ = tensor_cluster.shape

        print(f"  {_ts()} B 样条拟合: {m} 条轨迹 × {n} 节点")

        center_line = np.median(tensor_cluster, axis=0)

        lateral_std = np.std(tensor_cluster, axis=0)
        self.lane_width_ = float(np.mean(np.linalg.norm(lateral_std, axis=1)))

        print(f"  {_ts()} 中心线估计完成，横向离散度 σ = {self.lane_width_:.6f}°")

        n_ctrl = min(self.n_ctrl_pts, n)

        idx = np.round(np.linspace(0, n - 1, n_ctrl)).astype(int)
        ctrl_pts = center_line[idx]

        lon_ctrl = ctrl_pts[:, 0]
        lat_ctrl = ctrl_pts[:, 1]

        # 去除重复控制点
        dists = np.sqrt(np.diff(lon_ctrl) ** 2 + np.diff(lat_ctrl) ** 2)
        keep = np.concatenate([[True], dists > 1e-10])

        lon_ctrl = lon_ctrl[keep]
        lat_ctrl = lat_ctrl[keep]

        if len(lon_ctrl) < 4:
            raise ValueError("有效控制点数量不足，无法拟合三次 B 样条。")

        k_fit = min(self.k, len(lon_ctrl) - 1)

        s_smooth = len(lon_ctrl) * 1e-6

        tck, _ = splprep(
            [lon_ctrl, lat_ctrl],
            k=k_fit,
            s=s_smooth,
            quiet=True,
        )

        self.tck_ = tck
        self.u_eval_ = np.linspace(0, 1, self.n_eval_pts)

        xy = np.array(splev(self.u_eval_, tck, der=0)).T
        dxy = np.array(splev(self.u_eval_, tck, der=1)).T

        norms = np.linalg.norm(dxy, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)

        self.curve_pts_ = xy
        self.tangent_pts_ = dxy / norms

        print(
            f"  {_ts()} ✓ 样条拟合完成 "
            f"(k={k_fit}, 控制点={len(lon_ctrl)}, 评估点={self.n_eval_pts})"
        )

        return self

    def evaluate(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        在参数 u 处返回坐标和单位切线。
        """
        if self.tck_ is None:
            raise RuntimeError("请先调用 fit()。")

        coords = np.array(splev(u, self.tck_, der=0)).T
        dcoords = np.array(splev(u, self.tck_, der=1)).T

        norms = np.linalg.norm(dcoords, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)

        return coords, dcoords / norms

    def project_point(
        self,
        p: np.ndarray,
        grid_n: int = PROJ_GRID_N,
    ) -> dict:
        """
        将点 p 投影到 B 样条曲线上。

        返回:
          u_star, proj_pt, tangent, dist_deg
        """
        if self.tck_ is None:
            raise RuntimeError("请先调用 fit()。")

        p = np.asarray(p, dtype=float)

        u_grid = np.linspace(0, 1, grid_n)
        pts = np.array(splev(u_grid, self.tck_, der=0)).T

        dists = np.linalg.norm(pts - p[np.newaxis, :], axis=1)

        idx_min = int(np.argmin(dists))
        u_star = float(u_grid[idx_min])

        proj_pt, tangent = self.evaluate(np.array([u_star]))

        return {
            "u_star": u_star,
            "proj_pt": proj_pt[0],
            "tangent": tangent[0],
            "dist_deg": float(dists[idx_min]),
        }


# ============================================================
# Module 2 : WrongWayDetector
# ============================================================

class WrongWayDetector:
    """
    基于向量内积的在线逆行与偏航检测器。
    """

    NORMAL = "NORMAL"
    WRONG_WAY = "WRONG_WAY"
    DEVIATE = "DEVIATE"

    def __init__(
        self,
        pattern: BSplinePatternExtractor,
        lane_half_width: float = LANE_HALF_WIDTH_DEG,
        wrong_way_cos_thresh: float = WRONG_WAY_COS_THRESH,
    ):
        self.pattern = pattern
        self.lane_half_width = lane_half_width
        self.wrong_way_cos_thresh = wrong_way_cos_thresh

    @staticmethod
    def _motion_vector(
        row_prev: dict,
        row_curr: dict,
        row_next: dict,
        use_cog: bool = True,
    ) -> np.ndarray:
        """
        构造归一化船舶运动向量。
        """
        if use_cog:
            cog_val = row_curr.get("cog", np.nan)

            if cog_val is not None and not np.isnan(float(cog_val)):
                cog_rad = np.radians(float(cog_val))
                return np.array([np.sin(cog_rad), np.cos(cog_rad)])

        dlon = float(row_next["longitude"]) - float(row_prev["longitude"])
        dlat = float(row_next["latitude"]) - float(row_prev["latitude"])

        v = np.array([dlon, dlat])
        norm = np.linalg.norm(v)

        return v / norm if norm > 1e-12 else v

    def detect_trajectory(
        self,
        df_test: pd.DataFrame,
        use_cog: bool = True,
    ) -> pd.DataFrame:
        """
        对一条轨迹逐点检测。
        """
        df = normalize_traj_columns(df_test)
        df = df.sort_values("acq_time").reset_index(drop=True)

        n = len(df)
        records = []

        for i in range(n):
            i_prev = max(0, i - 1)
            i_next = min(n - 1, i + 1)

            row_curr = df.iloc[i]
            row_prev = df.iloc[i_prev]
            row_next = df.iloc[i_next]

            p_test = np.array(
                [
                    float(row_curr["longitude"]),
                    float(row_curr["latitude"]),
                ]
            )

            proj = self.pattern.project_point(p_test)

            u_star = proj["u_star"]
            dist_deg = proj["dist_deg"]
            v_std = proj["tangent"]

            v_test = self._motion_vector(
                row_prev.to_dict(),
                row_curr.to_dict(),
                row_next.to_dict(),
                use_cog=use_cog,
            )

            cos_theta = float(np.clip(np.dot(v_std, v_test), -1.0, 1.0))
            angle_deg = float(np.degrees(np.arccos(cos_theta)))

            if dist_deg > self.lane_half_width:
                status = self.DEVIATE
                confidence = dist_deg / max(self.lane_half_width, 1e-12)
            elif cos_theta < self.wrong_way_cos_thresh:
                status = self.WRONG_WAY
                confidence = -cos_theta
            else:
                status = self.NORMAL
                confidence = cos_theta

            records.append(
                {
                    "longitude": p_test[0],
                    "latitude": p_test[1],
                    "acq_time": row_curr.get("acq_time", np.nan),
                    "u_star": u_star,
                    "dist_to_lane": dist_deg,
                    "v_std_lon": v_std[0],
                    "v_std_lat": v_std[1],
                    "v_test_lon": v_test[0],
                    "v_test_lat": v_test[1],
                    "cos_theta": cos_theta,
                    "angle_deg": angle_deg,
                    "status": status,
                    "confidence": confidence,
                }
            )

        return pd.DataFrame(records)

    def detect_point(
        self,
        lon: float,
        lat: float,
        cog_deg: float,
        verbose: bool = True,
    ) -> dict:
        """
        单点实时检测接口。
        """
        p_test = np.array([lon, lat], dtype=float)

        proj = self.pattern.project_point(p_test)
        v_std = proj["tangent"]

        cog_rad = np.radians(cog_deg)
        v_test = np.array([np.sin(cog_rad), np.cos(cog_rad)])

        cos_theta = float(np.clip(np.dot(v_std, v_test), -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(cos_theta)))

        if proj["dist_deg"] > self.lane_half_width:
            status = self.DEVIATE
            confidence = proj["dist_deg"] / max(self.lane_half_width, 1e-12)
        elif cos_theta < self.wrong_way_cos_thresh:
            status = self.WRONG_WAY
            confidence = -cos_theta
        else:
            status = self.NORMAL
            confidence = cos_theta

        result = {
            "status": status,
            "cos_theta": cos_theta,
            "angle_deg": angle_deg,
            "confidence": confidence,
            "dist_to_lane": proj["dist_deg"],
            "proj_pt": proj["proj_pt"],
            "u_star": proj["u_star"],
            "v_std": v_std,
            "v_test": v_test,
        }

        if verbose:
            print("\n  ── 单点检测报告 ──────────────────────────")
            print(f"  位置     : ({lon:.5f}°E, {lat:.5f}°N)")
            print(f"  COG      : {cog_deg:.1f}°")
            print(f"  投影参数 : u* = {proj['u_star']:.4f}")
            print(
                f"  偏离距离 : {proj['dist_deg']:.5f}° "
                f"({'超界' if proj['dist_deg'] > self.lane_half_width else '在航道内'})"
            )
            print(f"  V_std    : ({v_std[0]:+.4f}, {v_std[1]:+.4f})")
            print(f"  V_test   : ({v_test[0]:+.4f}, {v_test[1]:+.4f})")
            print(f"  cos θ    : {cos_theta:+.4f} → θ = {angle_deg:.1f}°")
            print(f"  判定结果 : [{status}]  置信度 = {confidence:.4f}")
            print("  ─────────────────────────────────────────")

        return result


# ============================================================
# Module 3 : DetectionPipeline
# ============================================================

class DetectionPipeline:
    """
    标准模式提取与基础检测管线。
    """

    def __init__(
        self,
        traj_file: str | Path = PREPROCESSED_FILE,
        cluster_file: str | Path = CLUSTER_LABEL_FILE,
        output_dir: str | Path = RESULT_DIR,
        figure_dir: str | Path = FIGURE_DIR,
    ):
        self.traj_file = Path(traj_file)
        self.cluster_file = Path(cluster_file)
        self.output_dir = Path(output_dir)
        self.figure_dir = Path(figure_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figure_dir.mkdir(parents=True, exist_ok=True)

    def _load(self) -> pd.DataFrame:
        """
        读取轨迹数据与聚类标签，并合并。
        """
        if not self.traj_file.exists():
            raise FileNotFoundError(f"找不到预处理轨迹文件: {self.traj_file}")

        if not self.cluster_file.exists():
            raise FileNotFoundError(f"找不到聚类标签文件: {self.cluster_file}")

        df_traj = pd.read_csv(self.traj_file)
        df_cluster = pd.read_csv(self.cluster_file)

        df_traj = normalize_traj_columns(df_traj)
        df_cluster = normalize_cluster_columns(df_cluster)

        merged = df_traj.merge(df_cluster, on="mmsi_mark", how="inner")

        if merged.empty:
            raise ValueError("轨迹点数据与聚类标签合并后为空，请检查 mmsi_mark 是否一致。")

        return merged

    def fit_standard_pattern(
        self,
        od_name: str,
        ref_cluster: int | str = 0,
    ) -> tuple[BSplinePatternExtractor, pd.DataFrame, np.ndarray]:
        """
        对指定 O-D 与参考簇拟合标准航行模式。
        """
        merged = self._load()

        df_od = merged[merged["od_pair"] == od_name].copy()

        if df_od.empty:
            available = merged["od_pair"].value_counts().head(10)
            raise ValueError(f"未找到 O-D: {od_name}\n可用 Top-10 O-D:\n{available}")

        df_ref = df_od[df_od["cluster_label"] == ref_cluster].copy()

        if df_ref.empty:
            available_clusters = df_od["cluster_label"].value_counts()
            raise ValueError(
                f"O-D={od_name} 中未找到参考簇 {ref_cluster}\n"
                f"可用簇如下:\n{available_clusters}"
            )

        ref_marks = df_ref["mmsi_mark"].drop_duplicates().values

        print(f"  {_ts()} 参考簇轨迹数: {len(ref_marks):,}")

        tensor, valid_ref = _build_resampled_tensor(ref_marks, df_od, N_CTRL_PTS)

        if tensor is None:
            raise ValueError("参考簇无有效轨迹，无法提取标准模式。")

        extractor = BSplinePatternExtractor()
        extractor.fit(tensor)

        return extractor, df_od, np.array(valid_ref)

    def run_od(
        self,
        od_name: str,
        ref_cluster: int | str = 0,
        n_test_trajs: int = 30,
        show_plot: bool = True,
    ) -> pd.DataFrame:
        """
        对指定 O-D 对执行标准模式提取和基础检测。
        """
        safe_name = _safe_name(od_name)

        t_start = time.time()

        print(f"\n{'═' * 60}")
        print(f"  O-D: {od_name}")
        print(f"  参考簇: Cluster {ref_cluster}")
        print(f"{'═' * 60}")

        print(f"\n{_sep()}")
        print("  [M1] B 样条标准航线提取")

        extractor, df_od, ref_marks = self.fit_standard_pattern(
            od_name=od_name,
            ref_cluster=ref_cluster,
        )

        print(f"\n{_sep()}")
        print(f"  [M2] 在线逆行检测，抽样 {n_test_trajs} 条")

        detector = WrongWayDetector(extractor)

        all_marks = df_od["mmsi_mark"].drop_duplicates().values

        np.random.seed(RANDOM_SEED)

        sample_marks = np.random.choice(
            all_marks,
            min(n_test_trajs, len(all_marks)),
            replace=False,
        )

        all_results = []

        summary = {
            "NORMAL": 0,
            "WRONG_WAY": 0,
            "DEVIATE": 0,
        }

        for mk in sample_marks:
            grp = df_od[df_od["mmsi_mark"] == mk].sort_values("acq_time")

            if len(grp) < 3:
                continue

            res = detector.detect_trajectory(grp, use_cog=True)
            res["mmsi_mark"] = mk
            res["od_pair"] = od_name

            all_results.append(res)

            dominant = res["status"].value_counts().idxmax()
            summary[dominant] += 1

        if not all_results:
            raise RuntimeError("没有生成任何检测结果。")

        result_all = pd.concat(all_results, ignore_index=True)

        print(f"  {_ts()} ✓ 检测完成")
        print(f"         NORMAL    : {summary['NORMAL']:>4} 条轨迹")
        print(f"         WRONG_WAY : {summary['WRONG_WAY']:>4} 条轨迹")
        print(f"         DEVIATE   : {summary['DEVIATE']:>4} 条轨迹")

        self._plot(
            extractor=extractor,
            detector=detector,
            result_all=result_all,
            df_od=df_od,
            ref_marks=ref_marks,
            od_name=od_name,
            safe_name=safe_name,
            show_plot=show_plot,
        )

        out_csv = self.output_dir / f"detection_{safe_name}.csv"
        result_all.to_csv(out_csv, index=False, encoding="utf-8-sig")

        print(f"  {_ts()} 检测结果已保存: {out_csv}")
        print(f"  总耗时: {time.time() - t_start:.1f}s")

        return result_all

    def _plot(
        self,
        extractor: BSplinePatternExtractor,
        detector: WrongWayDetector,
        result_all: pd.DataFrame,
        df_od: pd.DataFrame,
        ref_marks,
        od_name: str,
        safe_name: str,
        show_plot: bool = True,
    ) -> None:
        """
        绘制标准航线与检测结果图。
        """
        curve = extractor.curve_pts_
        tangent = extractor.tangent_pts_
        hw = detector.lane_half_width

        if curve is None or tangent is None:
            raise RuntimeError("标准模式尚未构建，无法绘图。")

        color_map = {
            "NORMAL": "#2CA02C",
            "WRONG_WAY": "#D62728",
            "DEVIATE": "#FF7F0E",
        }

        fig = plt.figure(figsize=(20, 7), facecolor="#FFFFFF")

        gs = gridspec.GridSpec(
            1,
            3,
            figure=fig,
            left=0.05,
            right=0.97,
            top=0.88,
            bottom=0.10,
            wspace=0.28,
        )

        # 左图：标准航道
        ax1 = fig.add_subplot(gs[0])
        ax1.set_facecolor("#FFFFFF")
        ax1.set_title(
            "B-Spline Standard Lane\n(Reference Cluster)",
            fontsize=11,
            fontweight="bold",
        )

        for mk in list(ref_marks)[:80]:
            grp = df_od[df_od["mmsi_mark"] == mk].sort_values("acq_time")
            ax1.plot(
                grp["longitude"],
                grp["latitude"],
                color="#AEC6E8",
                lw=0.4,
                alpha=0.4,
            )

        ax1.plot(
            curve[:, 0],
            curve[:, 1],
            color="#D62728",
            lw=2.5,
            zorder=5,
            label="B-Spline C(u)",
        )

        # 简化版航道边界：仅用于可视化
        ax1.plot(
            curve[:, 0],
            curve[:, 1] + hw,
            color="#D62728",
            lw=0.9,
            ls="--",
            alpha=0.5,
            label=f"Lane boundary (±{hw:.4f}°)",
        )

        ax1.plot(
            curve[:, 0],
            curve[:, 1] - hw,
            color="#D62728",
            lw=0.9,
            ls="--",
            alpha=0.5,
        )

        step = max(1, len(curve) // 12)

        for i in range(0, len(curve), step):
            ax1.annotate(
                "",
                xy=(
                    curve[i, 0] + tangent[i, 0] * 0.003,
                    curve[i, 1] + tangent[i, 1] * 0.003,
                ),
                xytext=(curve[i, 0], curve[i, 1]),
                arrowprops=dict(arrowstyle="->", color="#D62728", lw=1.2),
            )

        ax1.legend(
            fontsize=8.5,
            loc="best",
            facecolor="#FFFFFF",
            edgecolor="#AAAAAA",
        )

        # 中图：逐点检测结果
        ax2 = fig.add_subplot(gs[1])
        ax2.set_facecolor("#FFFFFF")
        ax2.set_title(
            "Per-Point Detection Result\n(Sampled Trajectories)",
            fontsize=11,
            fontweight="bold",
        )

        for status, grp_s in result_all.groupby("status"):
            n_traj = grp_s["mmsi_mark"].nunique()

            ax2.scatter(
                grp_s["longitude"],
                grp_s["latitude"],
                c=color_map.get(status, "#333333"),
                s=4,
                alpha=0.5,
                label=f"{status} ({n_traj} trajs)",
                rasterized=True,
            )

        ax2.plot(
            curve[:, 0],
            curve[:, 1],
            color="#333333",
            lw=1.8,
            zorder=5,
            label="Standard Lane",
        )

        ax2.legend(
            fontsize=8,
            loc="best",
            facecolor="#FFFFFF",
            edgecolor="#AAAAAA",
        )

        # 右图：cosθ 分布
        ax3 = fig.add_subplot(gs[2])
        ax3.set_facecolor("#FFFFFF")
        ax3.set_title(
            r"$\cos\theta$ Distribution" + "\n(Direction Alignment)",
            fontsize=11,
            fontweight="bold",
        )

        cos_vals = result_all["cos_theta"].values

        ax3.hist(
            cos_vals[cos_vals >= 0],
            bins=30,
            range=(0, 1),
            color="#2CA02C",
            alpha=0.75,
            label="Normal (cos θ ≥ 0)",
        )

        ax3.hist(
            cos_vals[cos_vals < 0],
            bins=30,
            range=(-1, 0),
            color="#D62728",
            alpha=0.75,
            label="Wrong-Way (cos θ < 0)",
        )

        ax3.axvline(
            x=0,
            color="#333333",
            lw=1.5,
            ls="--",
            label="Threshold (θ = 90°)",
        )

        ax3.set_xlabel(
            r"$\cos\theta$  ($\vec{V}_{std} \cdot \vec{V}_{test}$)",
            fontsize=11,
        )

        ax3.set_ylabel("Count", fontsize=11)

        ax3.legend(
            fontsize=8.5,
            facecolor="#FFFFFF",
            edgecolor="#AAAAAA",
        )

        for ax in [ax1, ax2]:
            ax.set_xlabel("Longitude (°E)", fontsize=10)
            ax.set_ylabel("Latitude (°N)", fontsize=10)

        for ax in [ax1, ax2, ax3]:
            ax.grid(True, ls="--", color="#CCCCCC", alpha=0.5, lw=0.7)

            for sp in ax.spines.values():
                sp.set_color("#333333")
                sp.set_linewidth(1.0)

        fig.suptitle(
            f"Wrong-Way Detection | {od_name}",
            fontsize=13,
            fontweight="bold",
            y=0.97,
        )

        out_fig = self.figure_dir / f"wrongway_{safe_name}.png"

        fig.savefig(
            out_fig,
            dpi=300,
            bbox_inches="tight",
            facecolor="#FFFFFF",
        )

        print(f"  {_ts()} 图像已保存: {out_fig}")

        if show_plot:
            plt.show()

        plt.close(fig)


# ============================================================
# main
# ============================================================

def main(
    od_name: Optional[str] = None,
    ref_cluster: int | str = 0,
    n_test_trajs: int = 30,
    show_plot: bool = False,
) -> pd.DataFrame:
    """
    标准模式提取与基础检测入口。

    如果未指定 od_name，则自动选择轨迹数量最多的 O-D。
    """
    pipeline = DetectionPipeline(
        traj_file=PREPROCESSED_FILE,
        cluster_file=CLUSTER_LABEL_FILE,
        output_dir=RESULT_DIR,
        figure_dir=FIGURE_DIR,
    )

    if od_name is None:
        merged = pipeline._load()
        od_name = merged["od_pair"].value_counts().idxmax()

        df_od = merged[merged["od_pair"] == od_name]
        ref_cluster = df_od["cluster_label"].value_counts().idxmax()

        print(f"自动选择 O-D: {od_name}")
        print(f"自动选择参考簇: {ref_cluster}")

    return pipeline.run_od(
        od_name=od_name,
        ref_cluster=ref_cluster,
        n_test_trajs=n_test_trajs,
        show_plot=show_plot,
    )


if __name__ == "__main__":
    main(show_plot=False)