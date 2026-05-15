# -*- coding: utf-8 -*-
"""
=============================================================
  run_pipeline.py
  AIS 船舶轨迹异常检测实验总入口
  ------------------------------------------------------------
  运行顺序：
    Step 0. 检查项目环境
    Step 1. AIS 数据预处理
    Step 2. OD 航线大类提取
    Step 3. OD 航线可视化检验
    Step 4. 3TD-DPC 轨迹子类聚类
    Step 5. B 样条标准航行模式提取，可选
    Step 6. 真实轨迹异常检测与解释，可选
    Step 7. 半合成 Ground Truth 异常注入
    Step 7.5 半合成 Ground Truth 检测实验
    Step 8. 评价指标计算

  项目路径：
    D:/file/3临时任务/AIS_Anomaly_Detection
=============================================================
"""

from pathlib import Path
import sys
import time
import traceback


# ============================================================
# 0. 项目路径设置
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ============================================================
# 1. 导入配置
# ============================================================

try:
    from config import (
        RAW_FILE,
        PREPROCESSED_FILE,
        OD_LABEL_FILE,
        CLUSTER_LABEL_FILE,
        RESULT_DIR,
        FIGURE_DIR,
        RUN_PREPROCESSING,
        RUN_OD_EXTRACTION,
        RUN_OD_VISUALIZATION,
        RUN_CLUSTERING,
        RUN_STANDARD_PATTERN,
        RUN_ANOMALY_DETECTION,
        RUN_ANOMALY_INJECTION,
        RUN_GROUNDTRUTH_DETECTION,
        RUN_EVALUATION,
        GROUNDTRUTH_DETECTION_LIMIT,
        K_SIGMA,
    )
except Exception as e:
    raise RuntimeError(
        "无法导入 config.py。请确认 config.py 位于项目根目录，"
        "并且包含 RAW_FILE、PREPROCESSED_FILE、OD_LABEL_FILE、"
        "CLUSTER_LABEL_FILE、RESULT_DIR、FIGURE_DIR 以及运行控制变量。"
    ) from e


# ============================================================
# 2. 工具函数
# ============================================================

def _ts():
    return time.strftime("%H:%M:%S")


def _sep(char="=", width=80):
    return char * width


def run_step(step_name, func, enabled=True):
    """
    统一运行每个步骤。
    enabled=False 时跳过。
    """
    print("\n" + _sep())
    print(f"[{_ts()}] {step_name}")
    print(_sep())

    if not enabled:
        print(f"[SKIP] {step_name}")
        return None

    try:
        result = func()
        print(f"[DONE] {step_name}")
        return result

    except Exception as e:
        print(f"[ERROR] {step_name} 运行失败")
        print(str(e))
        traceback.print_exc()
        raise


def check_file_exists(path, name):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")
    print(f"[OK] {name}: {path}")


def check_optional_file(path, name):
    path = Path(path)
    if path.exists():
        print(f"[OK] {name}: {path}")
    else:
        print(f"[WARN] {name} 暂不存在: {path}")


# ============================================================
# 3. 各步骤调用函数
# ============================================================

def step_0_check_environment():
    """
    检查关键路径和文件。
    """
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"代码目录: {SRC_DIR}")
    print(f"结果目录: {RESULT_DIR}")
    print(f"图片目录: {FIGURE_DIR}")

    Path(RESULT_DIR).mkdir(parents=True, exist_ok=True)
    Path(FIGURE_DIR).mkdir(parents=True, exist_ok=True)

    check_file_exists(RAW_FILE, "原始 AIS 文件")
    check_optional_file(PREPROCESSED_FILE, "预处理结果文件")
    check_optional_file(OD_LABEL_FILE, "OD 标签文件")
    check_optional_file(CLUSTER_LABEL_FILE, "聚类标签文件")


def step_1_preprocessing():
    """
    Step 1. AIS 数据预处理。
    对应 src/preprocessing.py
    """
    import preprocessing
    return preprocessing.main()


def step_2_od_extraction():
    """
    Step 2. OD 航线大类提取。
    对应 src/od_extraction.py
    """
    import od_extraction
    return od_extraction.main()


def step_3_od_visualization():
    """
    Step 3. OD 航线可视化检验。
    对应 src/od_visualization.py
    """
    import od_visualization
    return od_visualization.main(top_k=10, show_plot=False)


def step_4_trajectory_clustering():
    """
    Step 4. 3TD-DPC 轨迹子类聚类。
    对应 src/trajectory_clustering.py
    """
    import trajectory_clustering
    return trajectory_clustering.main(top_k=10, show_plot=False)


def step_5_standard_pattern():
    """
    Step 5. B 样条标准航行模式提取。
    对应 src/standard_pattern.py

    该步骤主要用于单独检查标准模式构建效果。
    anomaly_detection.py 和 experiment_groundtruth.py 内部也会自动构建标准模式。
    """
    import standard_pattern
    return standard_pattern.main(show_plot=False)


def step_6_anomaly_detection():
    """
    Step 6. 真实轨迹异常检测与解释。
    对应 src/anomaly_detection.py

    注意：
      该步骤用于真实轨迹展示检测，不用于监督式评价。
      监督式评价应使用 Step 7 → Step 7.5 → Step 8。
    """
    import anomaly_detection

    return anomaly_detection.main(
        n_test_trajs=30,
        show_plot=False,
    )


def step_7_anomaly_injection():
    """
    Step 7. 半合成 Ground Truth 异常注入实验。
    对应 src/anomaly_injection.py
    """
    import anomaly_injection
    return anomaly_injection.main()


def step_75_groundtruth_detection():
    """
    Step 7.5. 半合成 Ground Truth 检测实验。
    对应 src/experiment_groundtruth.py

    该步骤读取 synthetic_test_points.csv 和 ground_truth_synthetic.csv，
    输出 pred_proposed.csv。
    """
    import experiment_groundtruth

    return experiment_groundtruth.main(
        n_limit=GROUNDTRUTH_DETECTION_LIMIT,
    )


def step_8_evaluation():
    """
    Step 8. 评价指标计算。
    对应 src/evaluation.py
    """
    import evaluation
    return evaluation.main(mode="single")


# ============================================================
# 4. 主程序
# ============================================================

def main():
    print("\n" + _sep())
    print("AIS Vessel Trajectory Anomaly Detection Pipeline")
    print(_sep())

    RUN_CHECK = True

    run_step("Step 0. 检查项目环境", step_0_check_environment, RUN_CHECK)

    run_step("Step 1. AIS 数据预处理", step_1_preprocessing, RUN_PREPROCESSING)

    run_step("Step 2. OD 航线大类提取", step_2_od_extraction, RUN_OD_EXTRACTION)

    run_step("Step 3. OD 航线可视化检验", step_3_od_visualization, RUN_OD_VISUALIZATION)

    run_step("Step 4. 3TD-DPC 轨迹子类聚类", step_4_trajectory_clustering, RUN_CLUSTERING)

    run_step("Step 5. B 样条标准航行模式提取", step_5_standard_pattern, RUN_STANDARD_PATTERN)

    run_step("Step 6. 真实轨迹异常检测与解释", step_6_anomaly_detection, RUN_ANOMALY_DETECTION)

    run_step("Step 7. 半合成 Ground Truth 异常注入实验", step_7_anomaly_injection, RUN_ANOMALY_INJECTION)

    run_step("Step 7.5. 半合成 Ground Truth 检测实验", step_75_groundtruth_detection, RUN_GROUNDTRUTH_DETECTION)

    run_step("Step 8. 评价指标计算", step_8_evaluation, RUN_EVALUATION)

    print("\n" + _sep())
    print(f"[{_ts()}] 全流程运行结束")
    print(_sep())


if __name__ == "__main__":
    main()