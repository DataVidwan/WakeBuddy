from __future__ import annotations

import numpy as np

from drowsiness_detector import DrowsinessDetector
from eye_tracker import EyeMetrics
from face_detector import FaceDetectionResult, HeadPose
from utils import calculate_ear, load_settings


def test_calculate_ear_returns_expected_shape_value() -> None:
    eye = np.array(
        [
            [0.0, 0.0],
            [1.0, 2.0],
            [3.0, 2.0],
            [4.0, 0.0],
            [3.0, -2.0],
            [1.0, -2.0],
        ],
        dtype=np.float32,
    )
    ear = calculate_ear(eye)
    assert round(ear, 3) == 1.0


def test_drowsiness_detector_marks_critical_eye_closure() -> None:
    settings = load_settings("settings.json")
    detector = DrowsinessDetector(settings)
    face_result = FaceDetectionResult(
        face_detected=True,
        confidence=0.9,
        bbox=(0, 0, 100, 100),
        landmarks_2d=np.zeros((478, 2), dtype=np.float32),
        landmarks_3d=np.zeros((478, 3), dtype=np.float32),
        head_pose=HeadPose(pitch=0.0, yaw=0.0, roll=0.0),
    )
    eye_metrics = EyeMetrics(
        left_ear=0.14,
        right_ear=0.15,
        average_ear=0.145,
        blink_count=12,
        blink_rate_bpm=6.0,
        eyes_closed=True,
        closed_duration=2.4,
        prolonged_closure=True,
        mar=0.25,
        yawn_count=0,
        yawn_rate_per_min=0.0,
        yawn_detected=False,
    )
    state = detector.evaluate(timestamp=100.0, face_result=face_result, eye_metrics=eye_metrics)
    assert state.status == "DROWSY"
    assert state.alert_level == "critical"
    assert state.drowsiness_score >= settings["thresholds"]["critical_score"]
