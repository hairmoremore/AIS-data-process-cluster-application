# -*- coding: utf-8 -*-
"""
=============================================================
  od_visualization.py
  O-D 宏观语义划分检验 — 虚拟门禁与 Top-K 主流航迹可视化
  ------------------------------------------------------------
  输入:
    data/processed/preprocessed_result.csv
    data/results/od_trajectory_labels.csv
    data/results/virtual_gates.geojson

  输出:
    figures/od_verification_topK.png
=============================================================
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Optional

import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection

warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Sans"]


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
        VIRTUAL_GATES_FILE,
        FIGURE_DIR,
    )
except Exception as exc:
    raise RuntimeError(
        "无法导入 config.py。请确认 config.py 位于项目根目录：\n"
        "D:/file/3临时任务/AIS_Anomaly_Detection/config.py\n"
        "并且包含 PREPROCESSED_FILE、OD_LABEL_FILE、"
        "VIRTUAL_GATES_FILE、FIGURE_DIR。"
    ) from exc


# ============================================================
# 工具函数
# ============================================================

def _ts() -> str:
    return time.strftime("%H:%M:%S")


def _ensure_file(path: Path, name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")


def _ensure_columns(df: pd.DataFrame, required_cols: list[str], file_name: str = "") -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{file_name} 缺少必要字段: {missing}")


def _safe_short_od_label(od_name: str) -> str:
    """
    将 Gate_S_15 → Gate_E_07 简写为 S_15→E_07。
    """
    parts = str(od_name).split(" → ")
    return "→".join([p.replace("Gate_", "") for p in parts])


# ============================================================
# 绘图主函数
# ============================================================

def plot_od_verification(
    top_k: int = 10,
    clean_file: Optional[str | Path] = None,
    od_label_file: Optional[str | Path] = None,
    gates_file: Optional[str | Path] = None,
    output_png: Optional[str | Path] = None,
    show_plot: bool = True,
) -> Path:
    """
    绘制 Top-K O-D 主流航迹与虚拟门禁。

    Parameters
    ----------
    top_k : int
        绘制轨迹数量最多的前 K 个 OD 流向。
    clean_file : Path, optional
        预处理轨迹点文件。
    od_label_file : Path, optional
        OD 轨迹标签文件。
    gates_file : Path, optional
        虚拟门禁 GeoJSON 文件。
    output_png : Path, optional
        输出图片路径。
    show_plot : bool
        是否显示图片窗口。

    Returns
    -------
    Path
        输出图片路径。
    """
    clean_path = Path(clean_file) if clean_file is not None else Path(PREPROCESSED_FILE)
    od_path = Path(od_label_file) if od_label_file is not None else Path(OD_LABEL_FILE)
    gates_path = Path(gates_file) if gates_file is not None else Path(VIRTUAL_GATES_FILE)

    if output_png is None:
        out_path = Path(FIGURE_DIR) / f"od_verification_top{top_k}.png"
    else:
        out_path = Path(output_png)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    _ensure_file(clean_path, "预处理轨迹文件")
    _ensure_file(od_path, "OD 标签文件")
    _ensure_file(gates_path, "虚拟门禁文件")

    print(f"[{_ts()}] 加载 O-D 可视化数据")
    print(f"  轨迹文件: {clean_path}")
    print(f"  OD 标签: {od_path}")
    print(f"  门禁文件: {gates_path}")

    df_pts = pd.read_csv(
        clean_path,
        usecols=lambda c: c in ["mmsi_mark", "longitude", "latitude"],
    )

    df_od = pd.read_csv(od_path)
    gates_gdf = gpd.read_file(gates_path)

    _ensure_columns(df_pts, ["mmsi_mark", "longitude", "latitude"], "预处理轨迹文件")
    _ensure_columns(df_od, ["mmsi_mark", "od_pair"], "OD 标签文件")
    _ensure_columns(gates_gdf, ["gate_id", "boundary", "geometry"], "虚拟门禁文件")

    if df_pts.empty:
        raise ValueError("预处理轨迹文件为空，无法绘图。")

    if df_od.empty:
        raise ValueError("OD 标签文件为空，无法绘图。")

    top_ods = df_od["od_pair"].value_counts().nlargest(top_k).index.tolist()

    if not top_ods:
        raise ValueError("未找到可绘制的 O-D 对。")

    print(f"[{_ts()}] Top-{len(top_ods)} O-D 流向:")
    for i, od in enumerate(top_ods, start=1):
        print(f"  {i:>2}. {od}")

    df_top = df_od[df_od["od_pair"].isin(top_ods)].copy()
    merged_df = pd.merge(df_pts, df_top, on="mmsi_mark", how="inner")

    if merged_df.empty:
        raise ValueError("轨迹点与 OD 标签合并后为空，请检查 mmsi_mark 是否一致。")

    lon_min, lon_max = df_pts["longitude"].min(), df_pts["longitude"].max()
    lat_min, lat_max = df_pts["latitude"].min(), df_pts["latitude"].max()

    fig, ax = plt.subplots(figsize=(14, 9), facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # 绘制虚拟门禁
    gates_gdf.plot(
        ax=ax,
        color="#1A1A1A",
        linewidth=2.0,
        alpha=0.85,
    )

    colors = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#8C564B",
        "#F0E442",
        "#377EB8",
        "#E41A1C",
    ]

    od_info = []

    for idx, od_name in enumerate(top_ods):
        color = colors[idx % len(colors)]

        subset = merged_df[merged_df["od_pair"] == od_name].copy()

        segs = [
            grp[["longitude", "latitude"]].values
            for _, grp in subset.groupby("mmsi_mark")
            if len(grp) >= 2
        ]

        if not segs:
            continue

        lc = LineCollection(
            segs,
            colors=color,
            linewidths=0.35,
            alpha=0.35,
        )

        ax.add_collection(lc)

        count = subset["mmsi_mark"].nunique()
        od_info.append((od_name, count, color))

        print(f"  已绘制 {od_name}，共 {count:,} 条轨迹")

    ax.set_title(
        f"Macro-semantic Traffic Flows (Top-{len(od_info)})",
        fontsize=16,
        fontweight="bold",
        pad=15,
        color="#000000",
    )

    ax.set_xlabel("Longitude (°E)", fontsize=12, color="#000000")
    ax.set_ylabel("Latitude (°N)", fontsize=12, color="#000000")

    ax.tick_params(axis="both", labelsize=10, colors="#000000")

    ax.grid(
        True,
        linestyle=":",
        color="#A0A0A0",
        alpha=0.6,
        linewidth=0.6,
    )

    for spine in ax.spines.values():
        spine.set_color("#000000")
        spine.set_linewidth(1.2)

    ax.set_xlim(lon_min - 0.008, lon_max + 0.008)
    ax.set_ylim(lat_min - 0.008, lat_max + 0.008)

    # 图例 1：虚拟门禁统计
    gate_counts = gates_gdf["boundary"].value_counts().sort_index()

    boundary_colors = {
        "West": "#B22222",
        "East": "#003366",
        "North": "#006400",
        "South": "#B8860B",
    }

    gate_handles = []
    gate_labels_text = []

    for boundary, count in gate_counts.items():
        color = boundary_colors.get(boundary, "#333333")
        gate_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                lw=3,
                solid_capstyle="round",
            )
        )
        gate_labels_text.append(f"{boundary} ({count})")

    legend1 = ax.legend(
        handles=gate_handles,
        labels=gate_labels_text,
        loc="lower left",
        bbox_to_anchor=(0.02, 0.03),
        fontsize=10,
        title="Virtual Gates",
        title_fontsize=11,
        facecolor="#FFFFFF",
        edgecolor="#666666",
        framealpha=0.95,
        borderpad=0.8,
        labelspacing=0.5,
        handlelength=1.8,
        handletextpad=0.8,
        borderaxespad=0.3,
    )

    legend1.get_title().set_fontweight("bold")
    ax.add_artist(legend1)

    # 图例 2：O-D 流向
    od_handles = []
    od_labels_text = []

    for od_name, count, color in od_info:
        od_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                lw=3.5,
                solid_capstyle="round",
            )
        )

        od_labels_text.append(f"{_safe_short_od_label(od_name)} (N={count})")

    legend2 = ax.legend(
        handles=od_handles,
        labels=od_labels_text,
        loc="lower left",
        bbox_to_anchor=(0.28, 0.03),
        fontsize=10,
        title="Traffic Flows",
        title_fontsize=11,
        facecolor="#FFFFFF",
        edgecolor="#666666",
        framealpha=0.95,
        borderpad=0.8,
        labelspacing=0.5,
        handlelength=1.8,
        handletextpad=0.8,
        borderaxespad=0.3,
    )

    legend2.get_title().set_fontweight("bold")

    plt.tight_layout()

    fig.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    print(f"[{_ts()}] O-D 验证图已保存至: {out_path}")

    if show_plot:
        plt.show()

    plt.close(fig)

    return out_path


# ============================================================
# main
# ============================================================

def main(top_k: int = 10, show_plot: bool = True) -> Path:
    """
    OD 可视化入口函数。
    """
    return plot_od_verification(
        top_k=top_k,
        show_plot=show_plot,
    )


if __name__ == "__main__":
    main(top_k=10, show_plot=True)