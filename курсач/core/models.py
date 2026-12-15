from datetime import datetime


class PoseMetrics:
    def __init__(
        self,
        pose_name="Человек не обнаружен",
        confidence=0.0,
        left_elbow=0.0,
        right_elbow=0.0,
        left_shoulder=0.0,
        right_shoulder=0.0,
        left_knee=0.0,
        right_knee=0.0,
        spine_tilt=0.0,
    ):
        self.pose_name = pose_name
        self.confidence = confidence
        self.left_elbow = left_elbow
        self.right_elbow = right_elbow
        self.left_shoulder = left_shoulder
        self.right_shoulder = right_shoulder
        self.left_knee = left_knee
        self.right_knee = right_knee
        self.spine_tilt = spine_tilt

    def to_log_dict(self):
        return {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "pose_name": self.pose_name,
            "confidence": self.confidence,
            "left_elbow": self.left_elbow,
            "right_elbow": self.right_elbow,
            "left_shoulder": self.left_shoulder,
            "right_shoulder": self.right_shoulder,
            "left_knee": self.left_knee,
            "right_knee": self.right_knee,
            "spine_tilt": self.spine_tilt,
        }