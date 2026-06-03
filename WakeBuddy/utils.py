from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


DEFAULT_SETTINGS: dict[str, Any] = {
    "camera": {
        "source": 0,
        "width": 1280,
        "height": 720,
        "flip_horizontal": True,
    },
    "mediapipe": {
        "min_detection_confidence": 0.55,
        "min_tracking_confidence": 0.55,
        "refine_landmarks": True,
    },
    "thresholds": {
        "ear_closed": 0.22,
        "blink_min_duration": 0.08,
        "blink_max_duration": 0.45,
        "prolonged_closure_seconds": 1.6,
        "critical_closure_seconds": 2.2,
        "low_blink_rate_bpm": 10,
        "high_blink_rate_bpm": 28,
        "mouth_open_mar": 0.60,
        "min_yawn_duration": 1.0,
        "head_pitch_warning": 18.0,
        "head_yaw_warning": 24.0,
        "no_face_warning_seconds": 2.0,
        "warning_score": 35.0,
        "critical_score": 65.0,
    },
    "alerts": {
        "audio_enabled": True,
        "warning_audio": False,
        "critical_volume": 0.95,
        "warning_volume": 0.55,
    },
    "logging": {
        "directory": "logs",
        "preview_save_interval_frames": 15,
    },
    "dashboard": {
        "refresh_ms": 1500,
        "chart_points": 240,
    },
    "ui": {
        "panel_width": 390,
        "show_landmarks": True,
        "night_mode": False,
        "safe_color": "#2ecc71",
        "warning_color": "#f39c12",
        "danger_color": "#e74c3c",
        "accent_color": "#00d1ff",
        "panel_color": "#10151f",
        "surface_color": "#171f2e",
        "text_color": "#e8edf5",
        "muted_text_color": "#9aa7ba",
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_settings(path: str | Path = "settings.json") -> dict[str, Any]:
    settings_path = Path(path)
    if not settings_path.exists():
        return DEFAULT_SETTINGS
    with settings_path.open("r", encoding="utf-8") as handle:
        user_settings = json.load(handle)
    return deep_merge(DEFAULT_SETTINGS, user_settings)


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def calculate_ear(eye_points: np.ndarray) -> float:
    if eye_points.shape[0] != 6:
        raise ValueError("EAR calculation expects exactly 6 eye points.")
    vertical_1 = euclidean_distance(eye_points[1], eye_points[5])
    vertical_2 = euclidean_distance(eye_points[2], eye_points[4])
    horizontal = euclidean_distance(eye_points[0], eye_points[3])
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, rem = divmod(total_seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def preprocess_frame(frame: np.ndarray, night_mode: bool = False) -> np.ndarray:
    """Apply mild contrast enhancement to help under mixed lighting."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clip_limit = 3.0 if night_mode else 2.0
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
    output = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    if night_mode:
        output = cv2.convertScaleAbs(output, alpha=1.15, beta=5)
    return output


def hex_to_bgr(value: str) -> tuple[int, int, int]:
    stripped = value.lstrip("#")
    if len(stripped) != 6:
        return 255, 255, 255
    r = int(stripped[0:2], 16)
    g = int(stripped[2:4], 16)
    b = int(stripped[4:6], 16)
    return b, g, r


def draw_text(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    cv2.putText(
        canvas,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        lineType=cv2.LINE_AA,
    )


def draw_progress_bar(
    canvas: np.ndarray,
    top_left: tuple[int, int],
    size: tuple[int, int],
    value: float,
    maximum: float,
    color: tuple[int, int, int],
    background_color: tuple[int, int, int] = (45, 52, 66),
) -> None:
    x, y = top_left
    width, height = size
    cv2.rectangle(canvas, (x, y), (x + width, y + height), background_color, -1)
    fill_width = int(width * clamp(value / maximum if maximum else 0, 0.0, 1.0))
    cv2.rectangle(canvas, (x, y), (x + fill_width, y + height), color, -1)
    cv2.rectangle(canvas, (x, y), (x + width, y + height), (80, 90, 108), 1)


def draw_status_pill(
    canvas: np.ndarray,
    label: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    width: int = 150,
    height: int = 34,
) -> None:
    x, y = origin
    cv2.rectangle(canvas, (x, y), (x + width, y + height), color, -1)
    draw_text(canvas, label, (x + 14, y + 22), (15, 18, 25), scale=0.62, thickness=2)


def recent_rate(timestamps: Iterable[float], now: float, window_seconds: float = 60.0) -> float:
    valid = [ts for ts in timestamps if now - ts <= window_seconds]
    return len(valid) * (60.0 / window_seconds)


@dataclass
class SessionArtifacts:
    metrics_csv: Path
    events_csv: Path
    summary_json: Path
    live_state_json: Path
    preview_frame: Path


class SessionLogger:
    def __init__(self, log_dir: str | Path = "logs") -> None:
        base_dir = ensure_dir(log_dir)
        sessions_dir = ensure_dir(base_dir / "sessions")
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = session_id
        self.artifacts = SessionArtifacts(
            metrics_csv=sessions_dir / f"{session_id}_metrics.csv",
            events_csv=sessions_dir / f"{session_id}_events.csv",
            summary_json=sessions_dir / f"{session_id}_summary.json",
            live_state_json=base_dir / "live_state.json",
            preview_frame=base_dir / "current_frame.jpg",
        )
        self._metrics_handle = self.artifacts.metrics_csv.open("w", newline="", encoding="utf-8")
        self._events_handle = self.artifacts.events_csv.open("w", newline="", encoding="utf-8")
        self._metrics_writer: csv.DictWriter[str] | None = None
        self._events_writer = csv.DictWriter(
            self._events_handle, fieldnames=["timestamp", "event_type", "details"]
        )
        self._events_writer.writeheader()

    def log_frame(self, payload: dict[str, Any]) -> None:
        if self._metrics_writer is None:
            self._metrics_writer = csv.DictWriter(self._metrics_handle, fieldnames=list(payload.keys()))
            self._metrics_writer.writeheader()
        self._metrics_writer.writerow(payload)
        self._metrics_handle.flush()

    def log_event(self, event_type: str, details: dict[str, Any]) -> None:
        self._events_writer.writerow(
            {
                "timestamp": iso_now(),
                "event_type": event_type,
                "details": json.dumps(details, ensure_ascii=True),
            }
        )
        self._events_handle.flush()

    def update_live_state(self, payload: dict[str, Any]) -> None:
        with self.artifacts.live_state_json.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def save_preview(self, frame: np.ndarray) -> None:
        cv2.imwrite(str(self.artifacts.preview_frame), frame)

    def finalize(self, summary: dict[str, Any]) -> None:
        with self.artifacts.summary_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        self._metrics_handle.close()
        self._events_handle.close()


def get_latest_session_files(log_dir: str | Path = "logs") -> dict[str, Path | None]:
    base_dir = Path(log_dir)
    sessions_dir = base_dir / "sessions"
    metrics_files = sorted(sessions_dir.glob("*_metrics.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    event_files = sorted(sessions_dir.glob("*_events.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    summary_files = sorted(
        sessions_dir.glob("*_summary.json"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    return {
        "metrics_csv": metrics_files[0] if metrics_files else None,
        "events_csv": event_files[0] if event_files else None,
        "summary_json": summary_files[0] if summary_files else None,
        "live_state_json": base_dir / "live_state.json" if (base_dir / "live_state.json").exists() else None,
        "preview_frame": base_dir / "current_frame.jpg" if (base_dir / "current_frame.jpg").exists() else None,
    }
