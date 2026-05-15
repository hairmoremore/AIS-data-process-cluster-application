# -*- coding: utf-8 -*-
"""
config.py
AIS_Anomaly_Detection 项目统一路径与参数配置
"""

from pathlib import Path


# ============================================================
# 1. 项目路径
# ============================================================

PROJECT_ROOT = Path(r"D:/file/3临时任务/AIS_Anomaly_Detection")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULT_DIR = DATA_DIR / "results"
FIGURE_DIR = PROJECT_ROOT / "figures"

for folder in [RAW_DIR, PROCESSED_DIR, RESULT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. 核心输入输出文件
# ============================================================

RAW_FILE = RAW_DIR / "aqresult_处理后.csv"
PREPROCESSED_FILE = PROCESSED_DIR / "preprocessed_result.csv"

OD_LABEL_FILE = RESULT_DIR / "od_trajectory_labels.csv"
OD_STATS_ALL_FILE = RESULT_DIR / "od_stats_all.csv"
OD_STATS_CLEANED_FILE = RESULT_DIR / "od_stats_cleaned.csv"
VIRTUAL_GATES_FILE = RESULT_DIR / "virtual_gates.geojson"

CLUSTER_LABEL_FILE = RESULT_DIR / "trajectory_cluster_labels.csv"


# ============================================================
# 3. 异常检测与实验输出
# ============================================================

ANOMALY_POINT_RESULT_FILE = RESULT_DIR / "anomaly_point_results.csv"
ANOMALY_SEGMENT_RESULT_FILE = RESULT_DIR / "anomaly_segment_results.csv"
ANOMALY_TRAJECTORY_SUMMARY_FILE = RESULT_DIR / "anomaly_trajectory_summary.csv"

GROUND_TRUTH_FILE = RESULT_DIR / "ground_truth_synthetic.csv"
SYNTHETIC_POINTS_FILE = RESULT_DIR / "synthetic_test_points.csv"

PRED_PROPOSED_FILE = RESULT_DIR / "pred_proposed.csv"
EVALUATION_METRICS_FILE = RESULT_DIR / "evaluation_metrics.csv"


# ============================================================
# 4. 全局参数
# ============================================================

RANDOM_SEED = 42


# ============================================================
# 5. AIS 数据预处理参数
# ============================================================

# 研究水域经纬度范围
LON_MIN, LON_MAX = 103.6, 103.8
LAT_MIN, LAT_MAX = 1.1, 1.2

# 低速点与飞点过滤
SOG_MIN = 1.0
MAX_SPEED = 30.0

# 轨迹切割阈值
TIME_GAP_MIN = 30.0
DIST_GAP_NM = 5.0

# 航段过滤阈值
MIN_POINTS = 20
MIN_DIST_NM = 5.0

# 重采样时间间隔
RESAMPLE_INTERVAL_SEC = 180


# ============================================================
# 6. OD 航线划分参数
# ============================================================

GATE_SEGMENT_DEG = 0.01
MATCH_TOLERANCE_DEG = 0.05
OD_MIN_TRAJ = 5


# ============================================================
# 7. 3TD-DPC 聚类参数
# ============================================================

N_RESAMPLE = 100

# 3TD 融合权重，四项之和必须为 1
W_XY = 0.50
W_TAU = 0.20
W_SOG = 0.15
W_COG = 0.15

DC_PERCENTILE = 2.0
DPC_MIN_CLUSTER_SIZE = 3


# ============================================================
# 8. B 样条标准航行模式参数
# ============================================================

SPLINE_DEGREE = 3
N_CTRL_PTS = 50
N_EVAL_PTS = 500

LANE_HALF_WIDTH_DEG = 0.008
WRONG_WAY_COS_THRESH = 0.0
PROJ_GRID_N = 1000


# ============================================================
# 9. 异常检测与 CAS 风险评分参数
# ============================================================

K_SIGMA = 2.0

CAS_GREEN = 0.30
CAS_ORANGE = 0.65
CAS_ANOMALY_THRESH = 0.30

CAS_WEIGHT_DIST = 0.40
CAS_WEIGHT_COS = 0.30
CAS_WEIGHT_SOG = 0.20
CAS_WEIGHT_TAU = 0.10


# ============================================================
# 10. 半合成 Ground Truth 异常注入参数
# ============================================================

SYNTHETIC_N_BASE = 100

SNAKE_AMP = 0.012
SNAKE_FREQ = 4

SHARP_ANGLE = 90

SPEED_SPIKE = 25.0
SPEED_ZERO_LEN = 3


# ============================================================
# 11. 运行控制参数
# ============================================================

# run_pipeline.py 可读取这些开关，也可以在 run_pipeline.py 内部单独控制
RUN_PREPROCESSING = True
RUN_OD_EXTRACTION = True
RUN_OD_VISUALIZATION = True
RUN_CLUSTERING = True

# standard_pattern.py 和 anomaly_detection.py 偏展示，可按需要打开
RUN_STANDARD_PATTERN = False
RUN_ANOMALY_DETECTION = False

# 监督评价链条：建议一起打开
RUN_ANOMALY_INJECTION = True
RUN_GROUNDTRUTH_DETECTION = True
RUN_EVALUATION = True

# 调试时可限制半合成检测数量；正式实验设为 None
GROUNDTRUTH_DETECTION_LIMIT = None