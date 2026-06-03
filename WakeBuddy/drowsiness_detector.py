from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import linregress

from eye_tracker import EyeMetrics
from face_detector import FaceDetectionResult
from utils import clamp


@dataclass
class DrowsinessState:
    status: str
    alert_level: str
    drowsiness_score: float
    attention_score: float
    fatigue_trend: float
    distraction_detected: bool
    alert_active: bool
    reasons: list[str]


class DrowsinessDetector:
    def __init__(self, settings: dict[str, Any]) -> None:
        thresholds = settings["thresholds"]
        self.prolonged_closure_seconds = float(thresholds["prolonged_closure_seconds"])
        self.critical_closure_seconds = float(thresholds["critical_closure_seconds"])
        self.low_blink_rate_bpm = float(thresholds["low_blink_rate_bpm"])
        self.high_blink_rate_bpm = float(thresholds["high_blink_rate_bpm"])
        self.head_pitch_warning = float(thresholds["head_pitch_warning"])
        self.head_yaw_warning = float(thresholds["head_yaw_warning"])
        self.no_face_warning_seconds = float(thresholds["no_face_warning_seconds"])
        self.warning_score = float(thresholds["warning_score"])
        self.critical_score = float(thresholds["critical_score"])

        self._score_history: deque[tuple[float, float]] = deque(maxlen=600)
        self._no_face_start: float | None = None

    def evaluate(
        self,
        timestamp: float,
        face_result: FaceDetectionResult,
        eye_metrics: EyeMetrics | None,
    ) -> DrowsinessState:
        reasons: list[str] = []
        distraction_detected = False

        if not face_result.face_detected or eye_metrics is None:
            if self._no_face_start is None:
                self._no_face_start = timestamp
            no_face_duration = timestamp - self._no_face_start
            score = clamp(20 + no_face_duration * 20, 0, 85)
            if no_face_duration >= self.no_face_warning_seconds:
                reasons.append("Face lost from frame")
                distraction_detected = True
            fatigue_trend = self._record_and_trend(timestamp, score)
            attention_score = clamp(100 - score, 0, 100)
            status = "WARNING" if no_face_duration >= self.no_face_warning_seconds else "SAFE"
            alert_level = "warning" if status == "WARNING" else "none"
            return DrowsinessState(
                status=status,
                alert_level=alert_level,
                drowsiness_score=score,
                attention_score=attention_score,
                fatigue_trend=fatigue_trend,
                distraction_detected=distraction_detected,
                alert_active=alert_level != "none",
                reasons=reasons or ["Monitoring for face reacquisition"],
            )

        self._no_face_start = None

        closure_component = clamp(
            (eye_metrics.closed_duration / self.prolonged_closure_seconds) * 45.0, 0.0, 45.0
        )
        if eye_metrics.closed_duration >= self.prolonged_closure_seconds:
            reasons.append("Prolonged eye closure")
        if eye_metrics.closed_duration >= self.critical_closure_seconds:
            closure_component = max(55.0, self.critical_score)
            reasons.append("Critical eye closure duration")

        blink_component = 0.0
        if eye_metrics.blink_rate_bpm < self.low_blink_rate_bpm:
            blink_gap = self.low_blink_rate_bpm - eye_metrics.blink_rate_bpm
            blink_component = clamp((blink_gap / max(self.low_blink_rate_bpm, 1)) * 20.0, 0.0, 20.0)
            reasons.append("Low blink frequency")
        elif eye_metrics.blink_rate_bpm > self.high_blink_rate_bpm:
            blink_component = 8.0
            reasons.append("Abnormal blink frequency")

        yawn_component = clamp(eye_metrics.yawn_rate_per_min * 6.0, 0.0, 18.0)
        if eye_metrics.yawn_detected:
            reasons.append("Yawn detected")
        elif eye_metrics.yawn_rate_per_min >= 1.5:
            reasons.append("Frequent yawning")

        head_pose = face_result.head_pose
        head_component = 0.0
        yaw_excess = max(0.0, abs(head_pose.yaw) - self.head_yaw_warning)
        pitch_excess = max(0.0, abs(head_pose.pitch) - self.head_pitch_warning)
        if yaw_excess > 0 or pitch_excess > 0:
            distraction_detected = True
            head_component = clamp(yaw_excess * 0.5 + pitch_excess * 0.7, 0.0, 20.0)
            reasons.append("Driver distraction/head deviation")

        score = clamp(closure_component + blink_component + yawn_component + head_component, 0.0, 100.0)
        fatigue_trend = self._record_and_trend(timestamp, score)
        if fatigue_trend > 0.18:
            score = clamp(score + 6.0, 0.0, 100.0)
            reasons.append("Fatigue trend rising")

        attention_penalty = abs(head_pose.yaw) * 0.7 + abs(head_pose.pitch) * 0.9 + score * 0.45
        attention_score = clamp(100.0 - attention_penalty, 0.0, 100.0)

        if score >= self.critical_score or eye_metrics.closed_duration >= self.critical_closure_seconds:
            status = "DROWSY"
            alert_level = "critical"
        elif score >= self.warning_score or distraction_detected:
            status = "WARNING"
            alert_level = "warning"
        else:
            status = "SAFE"
            alert_level = "none"

        return DrowsinessState(
            status=status,
            alert_level=alert_level,
            drowsiness_score=score,
            attention_score=attention_score,
            fatigue_trend=fatigue_trend,
            distraction_detected=distraction_detected,
            alert_active=alert_level != "none",
            reasons=reasons or ["Normal facial activity"],
        )

    def _record_and_trend(self, timestamp: float, score: float) -> float:
        self._score_history.append((timestamp, score))
        recent = [(ts, sc) for ts, sc in self._score_history if timestamp - ts <= 90.0]
        if len(recent) < 6:
            return 0.0
        start_time = recent[0][0]
        x = np.array([ts - start_time for ts, _ in recent], dtype=np.float64)
        y = np.array([sc for _, sc in recent], dtype=np.float64)
        slope = float(linregress(x, y).slope)
        return slope
