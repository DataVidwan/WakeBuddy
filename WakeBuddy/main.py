from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from alert_system import AlertSystem
from drowsiness_detector import DrowsinessDetector
from eye_tracker import EyeMetrics, EyeTracker
from face_detector import FaceDetectionResult, FaceDetector
from utils import (
    SessionLogger,
    draw_progress_bar,
    draw_status_pill,
    draw_text,
    format_duration,
    hex_to_bgr,
    iso_now,
    load_settings,
    preprocess_frame,
)


class DrowsinessMonitoringApp:
    def __init__(self, settings: dict[str, Any], source: int | str | None = None) -> None:
        self.settings = settings
        self.face_detector = FaceDetector(settings)
        self.eye_tracker = EyeTracker(settings)
        self.drowsiness_detector = DrowsinessDetector(settings)
        self.alert_system = AlertSystem(settings)
        self.logger = SessionLogger(settings["logging"]["directory"])

        camera_settings = settings["camera"]
        self.source = source if source is not None else camera_settings["source"]
        self.capture = cv2.VideoCapture(self.source)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, camera_settings["width"])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_settings["height"])

        self.flip_horizontal = bool(camera_settings["flip_horizontal"])
        self.panel_width = int(settings["ui"]["panel_width"])
        self.show_landmarks = bool(settings["ui"]["show_landmarks"])
        self.night_mode = bool(settings["ui"]["night_mode"])

        self.start_time = time.time()
        self.prev_time = self.start_time
        self.frame_count = 0
        self.last_fps = 0.0
        self.previous_status = "SAFE"
        self.previous_alert = "none"
        self.latest_state: dict[str, Any] = {}
        self.drowsy_frames = 0
        self.warning_frames = 0
        self.saved_snapshots = 0

    def run(self) -> None:
        if not self.capture.isOpened():
            raise RuntimeError("Could not open camera or video source.")

        try:
            while True:
                ok, frame = self.capture.read()
                if not ok:
                    break

                self.frame_count += 1
                if self.flip_horizontal:
                    frame = cv2.flip(frame, 1)
                frame = preprocess_frame(frame, night_mode=self.night_mode)

                now = time.time()
                elapsed = now - self.start_time
                fps = self._calculate_fps(now)

                face_result = self.face_detector.detect(frame)
                eye_metrics = self.eye_tracker.analyze(face_result.landmarks_2d, now) if face_result.face_detected else None
                state = self.drowsiness_detector.evaluate(now, face_result, eye_metrics)

                if state.status == "WARNING":
                    self.warning_frames += 1
                elif state.status == "DROWSY":
                    self.drowsy_frames += 1

                self.alert_system.update(should_alert=state.alert_active, level=state.alert_level)
                self._log_events_if_changed(state, eye_metrics)

                canvas = self._render_ui(frame, face_result, eye_metrics, state, fps, elapsed)
                self._publish_state(face_result, eye_metrics, state, fps, elapsed, canvas)

                cv2.imshow("Driver Drowsiness Detection System", canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    snapshot_path = Path(self.settings["logging"]["directory"]) / f"snapshot_{int(now)}.jpg"
                    cv2.imwrite(str(snapshot_path), canvas)
                    self.saved_snapshots += 1
                if key == ord("d"):
                    self.show_landmarks = not self.show_landmarks
                if key == ord("n"):
                    self.night_mode = not self.night_mode

        finally:
            self._shutdown()

    def _calculate_fps(self, now: float) -> float:
        delta = max(now - self.prev_time, 1e-6)
        self.last_fps = 1.0 / delta
        self.prev_time = now
        return self.last_fps

    def _render_ui(
        self,
        frame: np.ndarray,
        face_result: FaceDetectionResult,
        eye_metrics: EyeMetrics | None,
        state: Any,
        fps: float,
        elapsed: float,
    ) -> np.ndarray:
        annotated = frame.copy()
        colors = self.settings["ui"]
        safe_color = hex_to_bgr(colors["safe_color"])
        warning_color = hex_to_bgr(colors["warning_color"])
        danger_color = hex_to_bgr(colors["danger_color"])
        accent_color = hex_to_bgr(colors["accent_color"])
        text_color = hex_to_bgr(colors["text_color"])
        muted_text = hex_to_bgr(colors["muted_text_color"])
        panel_color = hex_to_bgr(colors["panel_color"])
        surface_color = hex_to_bgr(colors["surface_color"])

        if face_result.bbox:
            x, y, w, h = face_result.bbox
            box_color = safe_color if state.status == "SAFE" else warning_color if state.status == "WARNING" else danger_color
            cv2.rectangle(annotated, (x, y), (x + w, y + h), box_color, 2)

        if face_result.face_detected and self.show_landmarks and face_result.landmarks_2d is not None:
            self._draw_face_landmarks(annotated, face_result.landmarks_2d, eye_metrics, accent_color, warning_color)

        height, width = annotated.shape[:2]
        canvas = np.zeros((height, width + self.panel_width, 3), dtype=np.uint8)
        canvas[:, :width] = annotated
        canvas[:, width:] = panel_color

        cv2.rectangle(canvas, (width + 12, 18), (width + self.panel_width - 12, height - 18), surface_color, -1)
        draw_text(canvas, "DRIVER STATUS", (width + 36, 54), muted_text, scale=0.6, thickness=1)

        status_color = safe_color if state.status == "SAFE" else warning_color if state.status == "WARNING" else danger_color
        draw_status_pill(canvas, state.status, (width + 32, 74), status_color, width=170, height=38)
        draw_status_pill(
            canvas,
            f"ALERT: {state.alert_level.upper()}",
            (width + 214, 74),
            accent_color if state.alert_level == "none" else status_color,
            width=140,
            height=38,
        )

        metric_rows = [
            ("Blink Count", f"{eye_metrics.blink_count if eye_metrics else 0}"),
            ("Blink Rate", f"{eye_metrics.blink_rate_bpm if eye_metrics else 0.0:.1f}/min"),
            ("Average EAR", f"{eye_metrics.average_ear if eye_metrics else 0.0:.3f}"),
            ("Drowsiness", f"{state.drowsiness_score:.1f}/100"),
            ("Attention", f"{state.attention_score:.1f}/100"),
            ("Yawns", f"{eye_metrics.yawn_count if eye_metrics else 0}"),
            ("FPS", f"{fps:.1f}"),
            ("Confidence", f"{face_result.confidence:.2f}"),
            ("Session", format_duration(elapsed)),
            ("Pitch / Yaw", f"{face_result.head_pose.pitch:.1f} / {face_result.head_pose.yaw:.1f}"),
        ]

        base_y = 145
        for index, (label, value) in enumerate(metric_rows):
            row_y = base_y + index * 44
            draw_text(canvas, label, (width + 36, row_y), muted_text, scale=0.54)
            draw_text(canvas, value, (width + 214, row_y), text_color, scale=0.62, thickness=2)

        draw_text(canvas, "Drowsiness Score", (width + 36, 610), muted_text, scale=0.54)
        draw_progress_bar(canvas, (width + 36, 626), (318, 20), state.drowsiness_score, 100.0, status_color)

        draw_text(canvas, "Attention Score", (width + 36, 664), muted_text, scale=0.54)
        draw_progress_bar(canvas, (width + 36, 680), (318, 20), state.attention_score, 100.0, safe_color)

        draw_text(canvas, "Active Signals", (width + 36, 730), muted_text, scale=0.54)
        for idx, reason in enumerate(state.reasons[:4]):
            draw_text(canvas, f"- {reason}", (width + 42, 758 + idx * 26), text_color, scale=0.52)

        footer = "Q Quit   |   S Snapshot   |   D Landmarks   |   N Night Mode"
        draw_text(canvas, footer, (22, height - 18), accent_color, scale=0.56, thickness=1)
        return canvas

    def _draw_face_landmarks(
        self,
        frame: np.ndarray,
        landmarks_2d: np.ndarray,
        eye_metrics: EyeMetrics | None,
        accent_color: tuple[int, int, int],
        warning_color: tuple[int, int, int],
    ) -> None:
        left_eye_idx = EyeTracker.LEFT_EYE
        right_eye_idx = EyeTracker.RIGHT_EYE
        mouth_points = [78, 308, 13, 14]

        for idx in left_eye_idx + right_eye_idx:
            point = landmarks_2d[idx].astype(int)
            cv2.circle(frame, tuple(point), 2, accent_color, -1)

        for idx in mouth_points:
            point = landmarks_2d[idx].astype(int)
            cv2.circle(frame, tuple(point), 2, warning_color, -1)

        if eye_metrics and eye_metrics.eyes_closed:
            cv2.putText(
                frame,
                "EYES CLOSED",
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                warning_color,
                2,
                lineType=cv2.LINE_AA,
            )

    def _log_events_if_changed(self, state: Any, eye_metrics: EyeMetrics | None) -> None:
        if eye_metrics and eye_metrics.yawn_detected:
            self.logger.log_event("yawn_detected", {"yawn_count": eye_metrics.yawn_count})
        if state.status != self.previous_status:
            self.logger.log_event(
                "status_changed",
                {"from": self.previous_status, "to": state.status, "score": round(state.drowsiness_score, 2)},
            )
            self.previous_status = state.status
        if state.alert_level != self.previous_alert:
            self.logger.log_event("alert_changed", {"from": self.previous_alert, "to": state.alert_level})
            self.previous_alert = state.alert_level

    def _publish_state(
        self,
        face_result: FaceDetectionResult,
        eye_metrics: EyeMetrics | None,
        state: Any,
        fps: float,
        elapsed: float,
        canvas: np.ndarray,
    ) -> None:
        payload = {
            "timestamp": iso_now(),
            "elapsed_seconds": round(elapsed, 2),
            "session_duration": round(elapsed, 2),
            "status": state.status,
            "alert_level": state.alert_level,
            "blink_count": eye_metrics.blink_count if eye_metrics else 0,
            "blink_rate_bpm": round(eye_metrics.blink_rate_bpm if eye_metrics else 0.0, 2),
            "average_ear": round(eye_metrics.average_ear if eye_metrics else 0.0, 4),
            "left_ear": round(eye_metrics.left_ear if eye_metrics else 0.0, 4),
            "right_ear": round(eye_metrics.right_ear if eye_metrics else 0.0, 4),
            "eyes_closed": bool(eye_metrics.eyes_closed) if eye_metrics else False,
            "closed_duration": round(eye_metrics.closed_duration if eye_metrics else 0.0, 3),
            "yawn_count": eye_metrics.yawn_count if eye_metrics else 0,
            "yawn_rate_per_min": round(eye_metrics.yawn_rate_per_min if eye_metrics else 0.0, 2),
            "mar": round(eye_metrics.mar if eye_metrics else 0.0, 4),
            "drowsiness_score": round(state.drowsiness_score, 2),
            "attention_score": round(state.attention_score, 2),
            "fatigue_trend": round(state.fatigue_trend, 4),
            "face_detected": face_result.face_detected,
            "confidence": round(face_result.confidence, 3),
            "head_pitch": round(face_result.head_pose.pitch, 2),
            "head_yaw": round(face_result.head_pose.yaw, 2),
            "head_roll": round(face_result.head_pose.roll, 2),
            "fps": round(fps, 2),
            "reasons": " | ".join(state.reasons),
            "alert_active": state.alert_active,
        }
        self.latest_state = payload
        self.logger.log_frame(payload)
        self.logger.update_live_state(payload)
        if self.frame_count % self.settings["logging"]["preview_save_interval_frames"] == 0:
            self.logger.save_preview(canvas)

    def _shutdown(self) -> None:
        self.alert_system.clear()
        session_duration = time.time() - self.start_time
        summary = {
            "session_id": self.logger.session_id,
            "source": str(self.source),
            "duration_seconds": round(session_duration, 2),
            "duration_hms": format_duration(session_duration),
            "total_frames": self.frame_count,
            "average_fps": round(self.frame_count / max(session_duration, 1e-6), 2),
            "warning_frames": self.warning_frames,
            "drowsy_frames": self.drowsy_frames,
            "snapshots_saved": self.saved_snapshots,
            "final_state": self.latest_state,
        }
        self.logger.finalize(summary)
        self.capture.release()
        cv2.destroyAllWindows()


def parse_source(value: str) -> int | str:
    return int(value) if value.isdigit() else value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Driver Drowsiness Detection System")
    parser.add_argument("--source", default=None, help="Webcam index or video file path. Example: 0 or demo.mp4")
    parser.add_argument("--settings", default="settings.json", help="Path to the JSON settings file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_settings(args.settings)
    source = parse_source(args.source) if args.source is not None else None
    app = DrowsinessMonitoringApp(settings=settings, source=source)
    app.run()


if __name__ == "__main__":
    main()
