import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_PATH = os.path.join(BASE_DIR, "data", "defects.db")

MODEL_PATH = os.path.join(BASE_DIR, "models", "yolov10n.pt")

DETECT_CLASSES = {
    0: "风筝",
    1: "鸟巢",
    2: "绝缘子破损",
    3: "导线断股",
    4: "金具锈蚀",
    5: "塔材锈蚀",
    6: "树木隐患"
}

RISK_LEVELS = {
    "low": {"name": "低风险", "color": (0, 255, 0), "threshold": 0.5},
    "medium": {"name": "中风险", "color": (0, 255, 255), "threshold": 0.7},
    "high": {"name": "高风险", "color": (0, 165, 255), "threshold": 0.85},
    "critical": {"name": "紧急", "color": (0, 0, 255), "threshold": 1.0}
}

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
VIDEO_EXTENSIONS = [".mp4", ".avi", ".mkv", ".mov", ".wmv"]

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 900

ENABLE_CHANNEL_FILTER = True
CHANNEL_OVERLAP_THRESHOLD = 0.3

ENABLE_DISTANCE_ESTIMATION = True

CRITICAL_DISTANCE_M = 0.5
WARNING_DISTANCE_M = 1.0
CAUTION_DISTANCE_M = 2.0

STANDARD_WIRE_DIAMETER_M = 0.025
STANDARD_TOWER_WIDTH_M = 0.5
STANDARD_INSULATOR_LENGTH_M = 0.3

DEFAULT_FOCAL_LENGTH_PX = 500.0
DEFAULT_IMAGE_WIDTH_PX = 640
DEFAULT_IMAGE_HEIGHT_PX = 640

DEFAULT_SENSOR_WIDTH_MM = 36.0
DEFAULT_SENSOR_HEIGHT_MM = 24.0

DEFAULT_WORKING_DISTANCE_M = 10.0

DEFAULT_METERS_PER_PIXEL = 0.01
