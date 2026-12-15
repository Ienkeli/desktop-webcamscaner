import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class AppConfig:
    APP_TITLE = "Система распознавания поз человека"
    WINDOW_WIDTH = 1280
    WINDOW_HEIGHT = 780
    MIN_WIDTH = 1100
    MIN_HEIGHT = 680
    APPEARANCE_MODE = "Dark"
    COLOR_THEME = "blue"

    DEFAULT_DETECTION_CONF = 0.50
    DEFAULT_TRACKING_CONF = 0.50
    MODEL_DIR = os.path.join(BASE_DIR, "models")

    MODEL_PATH = os.path.join(BASE_DIR, "models", "pose_landmarker_full.task")
    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
    )

    HAND_MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")
    HAND_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )

    REPORTS_DIR = os.path.join(BASE_DIR, "reports")

    # цвета в формате BGR для opencv
    COLOR_SKELETON_LINE = (255, 191, 0)
    COLOR_JOINT_POINT = (0, 140, 255)
    COLOR_SPINE_LINE = (0, 255, 255)
    COLOR_ANGLE_TEXT = (50, 255, 50)

    COLOR_HAND_LINE = (180, 255, 100)
    COLOR_HAND_JOINT = (255, 80, 200)
    COLOR_FINGERTIP = (0, 255, 255)


class BiomechanicsThresholds:
    # пороги углов для определения поз
    DEEP_SQUAT_ANGLE = 100.0
    HALF_SQUAT_ANGLE = 140.0

    T_POSE_SHOULDER_MIN = 75.0
    T_POSE_SHOULDER_MAX = 115.0
    STRAIGHT_ARM_MIN = 150.0

    GUARD_ELBOW_MAX = 75.0
    SPINE_TILT_MAX = 25.0
    RELAXED_SHOULDER_MAX = 45.0