import os
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np

from config import AppConfig
from core.models import PoseMetrics
from core.geometry import (
    calculate_joint_angle,
    calculate_vertical_tilt,
    calculate_midpoint,
)
from core.classifier import PoseClassifier


# индексы нужных точек тела в mediapipe
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

BODY_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

COARSE_HAND_CONNECTIONS = [
    (15, 17), (15, 19), (15, 21), (17, 19),
    (16, 18), (16, 20), (16, 22), (18, 20),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

FINGERTIP_INDICES = {4, 8, 12, 16, 20}


class PoseDetector:
    def __init__(
        self,
        min_detection_conf=AppConfig.DEFAULT_DETECTION_CONF,
        min_tracking_conf=AppConfig.DEFAULT_TRACKING_CONF,
    ):
        self._pose_model_bytes = self._load_model_bytes(
            AppConfig.MODEL_PATH, AppConfig.MODEL_URL, "PoseLandmarker"
        )
        self._hand_model_bytes = self._load_model_bytes(
            AppConfig.HAND_MODEL_PATH, AppConfig.HAND_MODEL_URL, "HandLandmarker"
        )

        self.landmarker = self._create_pose_landmarker(min_detection_conf, min_tracking_conf)
        self.hand_landmarker = self._create_hand_landmarker(min_detection_conf, min_tracking_conf)
        self.classifier = PoseClassifier()

    def _load_model_bytes(self, model_path, model_url, name):
        # скачиваем модель при первом запуске
        if not os.path.exists(model_path):
            os.makedirs(AppConfig.MODEL_DIR, exist_ok=True)
            print(f"Скачивание модели {name}...")
            urllib.request.urlretrieve(model_url, model_path)
            print(f"Модель {name} скачана.")

        with open(model_path, "rb") as f:
            return f.read()

    def _create_pose_landmarker(self, det_conf, track_conf):
        base_options = mp_python.BaseOptions(model_asset_buffer=self._pose_model_bytes)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=det_conf,
            min_pose_presence_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        return vision.PoseLandmarker.create_from_options(options)

    def _create_hand_landmarker(self, det_conf, track_conf):
        base_options = mp_python.BaseOptions(model_asset_buffer=self._hand_model_bytes)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        return vision.HandLandmarker.create_from_options(options)

    def update_confidence(self, det_conf, track_conf):
        if self.landmarker is not None:
            self.landmarker.close()
        if self.hand_landmarker is not None:
            self.hand_landmarker.close()

        self.landmarker = self._create_pose_landmarker(det_conf, track_conf)
        self.hand_landmarker = self._create_hand_landmarker(det_conf, track_conf)

    def process_frame(self, frame, draw_skeleton=True, draw_angles=True, draw_hands=True):
        h, w, _ = frame.shape
        annotated_frame = frame.copy()
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = self.landmarker.detect(mp_image)
        hand_result = self.hand_landmarker.detect(mp_image) if draw_hands else None

        metrics = PoseMetrics()

        if detection_result.pose_landmarks:
            landmarks = detection_result.pose_landmarks[0]

            def get_px(idx):
                lm = landmarks[idx]
                return int(lm.x * w), int(lm.y * h)

            l_shoulder, r_shoulder = get_px(LEFT_SHOULDER), get_px(RIGHT_SHOULDER)
            l_elbow, r_elbow = get_px(LEFT_ELBOW), get_px(RIGHT_ELBOW)
            l_wrist, r_wrist = get_px(LEFT_WRIST), get_px(RIGHT_WRIST)
            l_hip, r_hip = get_px(LEFT_HIP), get_px(RIGHT_HIP)
            l_knee, r_knee = get_px(LEFT_KNEE), get_px(RIGHT_KNEE)
            l_ankle, r_ankle = get_px(LEFT_ANKLE), get_px(RIGHT_ANKLE)
            nose = get_px(NOSE)

            left_elbow_angle = calculate_joint_angle(l_shoulder, l_elbow, l_wrist)
            right_elbow_angle = calculate_joint_angle(r_shoulder, r_elbow, r_wrist)
            left_shoulder_angle = calculate_joint_angle(l_hip, l_shoulder, l_elbow)
            right_shoulder_angle = calculate_joint_angle(r_hip, r_shoulder, r_elbow)
            left_knee_angle = calculate_joint_angle(l_hip, l_knee, l_ankle)
            right_knee_angle = calculate_joint_angle(r_hip, r_knee, r_ankle)

            mid_shoulder = calculate_midpoint(l_shoulder, r_shoulder)
            mid_hip = calculate_midpoint(l_hip, r_hip)
            spine_tilt = calculate_vertical_tilt(mid_shoulder, mid_hip)

            core_indices = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
            core_vis = [
                landmarks[i].visibility if landmarks[i].visibility is not None else 1.0
                for i in core_indices
            ]
            avg_conf = round(float(np.mean(core_vis)) * 100.0, 1)

            pose_name = self.classifier.classify(
                left_elbow_angle,
                right_elbow_angle,
                left_shoulder_angle,
                right_shoulder_angle,
                left_knee_angle,
                right_knee_angle,
                spine_tilt,
                l_wrist,
                r_wrist,
                nose,
                mid_shoulder,
            )

            metrics = PoseMetrics(
                pose_name=pose_name,
                confidence=avg_conf,
                left_elbow=left_elbow_angle,
                right_elbow=right_elbow_angle,
                left_shoulder=left_shoulder_angle,
                right_shoulder=right_shoulder_angle,
                left_knee=left_knee_angle,
                right_knee=right_knee_angle,
                spine_tilt=spine_tilt,
            )

            if draw_skeleton:
                self._draw_skeleton(
                    annotated_frame,
                    landmarks,
                    w,
                    h,
                    mid_shoulder,
                    mid_hip,
                    hide_coarse_hands=draw_hands,
                )

            if draw_angles:
                angle_labels = [
                    (l_elbow, f"{int(left_elbow_angle)} deg"),
                    (r_elbow, f"{int(right_elbow_angle)} deg"),
                    (l_shoulder, f"{int(left_shoulder_angle)} deg"),
                    (r_shoulder, f"{int(right_shoulder_angle)} deg"),
                    (l_knee, f"{int(left_knee_angle)} deg"),
                    (r_knee, f"{int(right_knee_angle)} deg"),
                ]
                for coord, text in angle_labels:
                    cv2.putText(
                        annotated_frame,
                        text,
                        (coord[0] + 10, coord[1]),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        AppConfig.COLOR_ANGLE_TEXT,
                        2,
                        cv2.LINE_AA,
                    )

        if draw_hands and hand_result and hand_result.hand_landmarks:
            self._draw_hands(annotated_frame, hand_result.hand_landmarks, w, h)

        return annotated_frame, metrics

    def _draw_skeleton(self, frame, landmarks, width, height, mid_shoulder, mid_hip, hide_coarse_hands=True):
        points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]

        connections = (
            BODY_CONNECTIONS
            if hide_coarse_hands
            else BODY_CONNECTIONS + COARSE_HAND_CONNECTIONS
        )

        for start_idx, end_idx in connections:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(
                    frame,
                    points[start_idx],
                    points[end_idx],
                    AppConfig.COLOR_SKELETON_LINE,
                    2,
                    cv2.LINE_AA,
                )

        cv2.line(frame, mid_shoulder, mid_hip, AppConfig.COLOR_SPINE_LINE, 2, cv2.LINE_AA)

        coarse_hand_pts = {17, 18, 19, 20, 21, 22} if hide_coarse_hands else set()
        for idx, pt in enumerate(points):
            if idx in coarse_hand_pts:
                continue
            cv2.circle(frame, pt, 4, AppConfig.COLOR_JOINT_POINT, -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 5, (255, 255, 255), 1, cv2.LINE_AA)

    def _draw_hands(self, frame, multi_hand_landmarks, width, height):
        for hand_landmarks in multi_hand_landmarks:
            hand_pts = [(int(lm.x * width), int(lm.y * height)) for lm in hand_landmarks]

            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(hand_pts) and end_idx < len(hand_pts):
                    cv2.line(
                        frame,
                        hand_pts[start_idx],
                        hand_pts[end_idx],
                        AppConfig.COLOR_HAND_LINE,
                        2,
                        cv2.LINE_AA,
                    )

            for idx, pt in enumerate(hand_pts):
                if idx in FINGERTIP_INDICES:
                    cv2.circle(frame, pt, 5, AppConfig.COLOR_FINGERTIP, -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 6, (0, 0, 0), 1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, pt, 3, AppConfig.COLOR_HAND_JOINT, -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 4, (255, 255, 255), 1, cv2.LINE_AA)