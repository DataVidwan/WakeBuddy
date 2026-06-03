from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from utils import calculate_ear, euclidean_distance, recent_rate


@dataclass
class EyeMetrics:
    left_ear: float
    right_ear: float
    average_ear: float
    blink_count: int
    blink_rate_bpm: float
    eyes_closed: bool
    closed_duration: float
    prolonged_closure: bool
    mar: float
    yawn_count: int
    yawn_rate_per_min: float
    yawn_detected: bool


class EyeTracker:
    LEFT_EYE = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    MOUTH_VERTICALS = [(13, 14), (81, 178), (82, 87)]
    MOUTH_HORIZONTAL = (78, 308)

    def __init__(self, settings: dict[str, Any]) -> None:
        thresholds = settings["thresholds"]
        self.ear_closed_threshold = float(thresholds["ear_closed"])
        self.blink_min_duration = float(thresholds["blink_min_duration"])
        self.blink_max_duration = float(thresholds["blink_max_duration"])
        self.prolonged_closure_seconds = float(thresholds["prolonged_closure_seconds"])
        self.mouth_open_threshold = float(thresholds["mouth_open_mar"])
        self.min_yawn_duration = float(thresholds["min_yawn_duration"])

        self.blink_count = 0
        self.blink_timestamps: deque[float] = deque(maxlen=500)
        self.yawn_count = 0
        self.yawn_timestamps: deque[float] = deque(maxlen=250)

        self._eyes_closed = False
        self._eye_close_start: float | None = None
        self._yawn_open_start: float | None = None
        self._mouth_open = False

    def analyze(self, landmarks_2d: np.ndarray, timestamp: float) -> EyeMetrics:
        left_eye_points = landmarks_2d[self.LEFT_EYE]
        right_eye_points = landmarks_2d[self.RIGHT_EYE]

        left_ear = calculate_ear(left_eye_points)
        right_ear = calculate_ear(right_eye_points)
        average_ear = float((left_ear + right_ear) / 2.0)
        eyes_closed = average_ear < self.ear_closed_threshold

        blink_detected = False
        if eyes_closed and not self._eyes_closed:
            self._eyes_closed = True
            self._eye_close_start = timestamp
        elif not eyes_closed and self._eyes_closed:
            close_duration = timestamp - (self._eye_close_start or timestamp)
            if self.blink_min_duration <= close_duration <= self.blink_max_duration:
                self.blink_count += 1
                self.blink_timestamps.append(timestamp)
                blink_detected = True
            self._eyes_closed = False
            self._eye_close_start = None

        closed_duration = 0.0
        if self._eyes_closed and self._eye_close_start is not None:
            closed_duration = timestamp - self._eye_close_start
        prolonged_closure = closed_duration >= self.prolonged_closure_seconds

        mar = self._calculate_mouth_aspect_ratio(landmarks_2d)
        yawn_detected = self._update_yawn_state(mar=mar, timestamp=timestamp)

        blink_rate_bpm = recent_rate(self.blink_timestamps, timestamp, window_seconds=60.0)
        yawn_rate_per_min = recent_rate(self.yawn_timestamps, timestamp, window_seconds=60.0)

        if blink_detected:
            # Kept to preserve a clear branch for future event hooks.
            pass

        return EyeMetrics(
            left_ear=left_ear,
            right_ear=right_ear,
            average_ear=average_ear,
            blink_count=self.blink_count,
            blink_rate_bpm=blink_rate_bpm,
            eyes_closed=eyes_closed,
            closed_duration=closed_duration,
            prolonged_closure=prolonged_closure,
            mar=mar,
            yawn_count=self.yawn_count,
            yawn_rate_per_min=yawn_rate_per_min,
            yawn_detected=yawn_detected,
        )

    def _calculate_mouth_aspect_ratio(self, landmarks_2d: np.ndarray) -> float:
        vertical_distances = [
            euclidean_distance(landmarks_2d[top], landmarks_2d[bottom])
            for top, bottom in self.MOUTH_VERTICALS
        ]
        horizontal_distance = euclidean_distance(
            landmarks_2d[self.MOUTH_HORIZONTAL[0]],
            landmarks_2d[self.MOUTH_HORIZONTAL[1]],
        )
        if horizontal_distance == 0:
            return 0.0
        return float(sum(vertical_distances) / (len(vertical_distances) * horizontal_distance))

    def _update_yawn_state(self, mar: float, timestamp: float) -> bool:
        yawn_detected = False
        mouth_open = mar >= self.mouth_open_threshold
        if mouth_open and not self._mouth_open:
            self._mouth_open = True
            self._yawn_open_start = timestamp
        elif not mouth_open and self._mouth_open:
            open_duration = timestamp - (self._yawn_open_start or timestamp)
            if open_duration >= self.min_yawn_duration:
                self.yawn_count += 1
                self.yawn_timestamps.append(timestamp)
                yawn_detected = True
            self._mouth_open = False
            self._yawn_open_start = None
        return yawn_detected
