from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from alert_system import AlertSystem
from drowsiness_detector import DrowsinessDetector, DrowsinessState
from eye_tracker import EyeMetrics, EyeTracker
from face_detector import FaceDetectionResult, FaceDetector, HeadPose
from utils import (
    SessionLogger,
    format_duration,
    hex_to_bgr,
    iso_now,
    load_settings,
    preprocess_frame,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="WakeBuddy",
    page_icon="🚗",
    layout="wide",
)


# ---------------------------------------------------------------------------
# CSS theme
# ---------------------------------------------------------------------------
_THEME_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    .stApp {
        background: radial-gradient(circle at top, #192233 0%, #0a0e16 55%, #05070c 100%);
        color: #e8edf5;
        font-family: 'Inter', sans-serif;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1520 0%, #0a0e18 100%);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    [data-testid="stMetricValue"] { color: #f7fafc; font-weight: 700; }
    [data-testid="stMetricLabel"] { color: #9aa7ba; }

    .panel-card {
        background: rgba(18, 24, 36, 0.92);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 16px 20px;
        box-shadow: 0 18px 32px rgba(0, 0, 0, 0.28);
        backdrop-filter: blur(12px);
    }
    .status-chip {
        display: inline-block;
        padding: 10px 22px;
        border-radius: 999px;
        font-weight: 800;
        font-size: 1.05rem;
        letter-spacing: 0.06em;
        color: #081018;
        text-transform: uppercase;
    }
    .hero-title {
        font-size: 1.6rem; font-weight: 800; letter-spacing: -0.01em;
        background: linear-gradient(135deg, #00d1ff, #8b5cf6);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 2px;
    }
    .hero-caption { color: #7e8da3; font-size: 0.92rem; margin-bottom: 18px; }
    .signal-label {
        color: #9aa7ba; font-size: 0.82rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.04em; margin-bottom: 4px;
    }
    .stButton > button {
        border-radius: 12px; font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 16px rgba(0,209,255,0.2);
    }
</style>
"""


# ---------------------------------------------------------------------------
# Metrics history
# ---------------------------------------------------------------------------
@dataclass
class MetricsHistory:
    max_points: int = 600
    elapsed: deque = field(default_factory=lambda: deque(maxlen=600))
    ear: deque = field(default_factory=lambda: deque(maxlen=600))
    drowsiness: deque = field(default_factory=lambda: deque(maxlen=600))
    blink_rate: deque = field(default_factory=lambda: deque(maxlen=600))
    attention: deque = field(default_factory=lambda: deque(maxlen=600))
    yawn_rate: deque = field(default_factory=lambda: deque(maxlen=600))


@dataclass
class EventLog:
    rows: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Session state init — pre-loads heavy models so Start is instant
# ---------------------------------------------------------------------------
def _init_session_state(settings: dict[str, Any]) -> None:
    if "initialised" in st.session_state:
        return
    st.session_state.initialised = True
    st.session_state.monitoring = False
    st.session_state.settings = settings
    st.session_state.show_landmarks = bool(settings["ui"]["show_landmarks"])
    st.session_state.night_mode = bool(settings["ui"]["night_mode"])
    st.session_state.camera_source = int(settings["camera"]["source"])

    # Pre-load detection pipeline (heavy — ~2-3s, done once on page load)
    st.session_state.face_detector = FaceDetector(settings)
    st.session_state.eye_tracker = EyeTracker(settings)
    st.session_state.drowsiness_detector = DrowsinessDetector(settings)
    st.session_state.alert_system = AlertSystem(settings)

    st.session_state.logger = None
    st.session_state.capture = None
    st.session_state.history = MetricsHistory()
    st.session_state.events = EventLog()
    st.session_state.start_time = 0.0
    st.session_state.frame_count = 0
    st.session_state.prev_status = "SAFE"
    st.session_state.prev_alert = "none"
    st.session_state.warning_frames = 0
    st.session_state.drowsy_frames = 0


def _start_monitoring() -> None:
    """Only opens camera + logger — detection pipeline already pre-loaded."""
    settings = st.session_state.settings
    src = st.session_state.camera_source
    st.session_state.logger = SessionLogger(settings["logging"]["directory"])

    cap = cv2.VideoCapture(src)
    cam = settings["camera"]
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam["height"])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimal buffer to reduce latency
    if not cap.isOpened():
        st.error(f"❌ Cannot open camera source `{src}`.")
        return

    # Reset the face detector's frame timestamp counter for new session
    st.session_state.face_detector._frame_timestamp_ms = 0

    st.session_state.capture = cap
    st.session_state.monitoring = True
    st.session_state.start_time = time.time()
    st.session_state.frame_count = 0
    st.session_state.history = MetricsHistory()
    st.session_state.events = EventLog()
    st.session_state.prev_status = "SAFE"
    st.session_state.prev_alert = "none"
    st.session_state.warning_frames = 0
    st.session_state.drowsy_frames = 0


def _stop_monitoring() -> None:
    st.session_state.monitoring = False
    cap = st.session_state.get("capture")
    if cap is not None:
        cap.release()
        st.session_state.capture = None
    alert = st.session_state.get("alert_system")
    if alert is not None:
        alert.clear()
    logger = st.session_state.get("logger")
    if logger is not None:
        elapsed = time.time() - st.session_state.start_time
        logger.finalize({
            "session_id": logger.session_id,
            "source": str(st.session_state.camera_source),
            "duration_seconds": round(elapsed, 2),
            "duration_hms": format_duration(elapsed),
            "total_frames": st.session_state.frame_count,
            "average_fps": round(st.session_state.frame_count / max(elapsed, 1e-6), 2),
            "warning_frames": st.session_state.warning_frames,
            "drowsy_frames": st.session_state.drowsy_frames,
        })


# ---------------------------------------------------------------------------
# Frame processing (lightweight — no UI work)
# ---------------------------------------------------------------------------
def _process_frame(frame: np.ndarray) -> tuple[np.ndarray, FaceDetectionResult, EyeMetrics | None, DrowsinessState]:
    settings = st.session_state.settings
    if settings["camera"]["flip_horizontal"]:
        frame = cv2.flip(frame, 1)
    frame = preprocess_frame(frame, night_mode=st.session_state.night_mode)

    now = time.time()
    face_result = st.session_state.face_detector.detect(frame)
    eye_metrics = (
        st.session_state.eye_tracker.analyze(face_result.landmarks_2d, now)
        if face_result.face_detected else None
    )
    state = st.session_state.drowsiness_detector.evaluate(now, face_result, eye_metrics)
    st.session_state.alert_system.update(should_alert=state.alert_active, level=state.alert_level)
    annotated = _annotate_frame(frame, face_result, eye_metrics, state)
    return annotated, face_result, eye_metrics, state


def _annotate_frame(
    frame: np.ndarray,
    face_result: FaceDetectionResult,
    eye_metrics: EyeMetrics | None,
    state: DrowsinessState,
) -> np.ndarray:
    out = frame.copy()
    ui = st.session_state.settings["ui"]
    safe_c = hex_to_bgr(ui["safe_color"])
    warn_c = hex_to_bgr(ui["warning_color"])
    danger_c = hex_to_bgr(ui["danger_color"])
    accent_c = hex_to_bgr(ui["accent_color"])

    if face_result.bbox:
        x, y, w, h = face_result.bbox
        c = safe_c if state.status == "SAFE" else warn_c if state.status == "WARNING" else danger_c
        cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)

    if face_result.face_detected and st.session_state.show_landmarks and face_result.landmarks_2d is not None:
        for idx in [33, 160, 158, 133, 153, 144, 362, 385, 387, 263, 373, 380]:
            pt = face_result.landmarks_2d[idx].astype(int)
            cv2.circle(out, tuple(pt), 2, accent_c, -1)
        for idx in [78, 308, 13, 14]:
            pt = face_result.landmarks_2d[idx].astype(int)
            cv2.circle(out, tuple(pt), 2, warn_c, -1)

    if eye_metrics and eye_metrics.eyes_closed:
        cv2.putText(out, "EYES CLOSED", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, warn_c, 2, cv2.LINE_AA)

    # Status badge on frame
    sc = safe_c if state.status == "SAFE" else warn_c if state.status == "WARNING" else danger_c
    cv2.rectangle(out, (10, out.shape[0] - 50), (220, out.shape[0] - 10), sc, -1)
    cv2.putText(out, state.status, (22, out.shape[0] - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (15, 18, 25), 2, cv2.LINE_AA)
    return out


def _update_history(elapsed, face_result, eye_metrics, state):
    h = st.session_state.history
    h.elapsed.append(elapsed)
    h.ear.append(eye_metrics.average_ear if eye_metrics else 0.0)
    h.drowsiness.append(state.drowsiness_score)
    h.blink_rate.append(eye_metrics.blink_rate_bpm if eye_metrics else 0.0)
    h.attention.append(state.attention_score)
    h.yawn_rate.append(eye_metrics.yawn_rate_per_min if eye_metrics else 0.0)

    if state.status == "WARNING":
        st.session_state.warning_frames += 1
    elif state.status == "DROWSY":
        st.session_state.drowsy_frames += 1

    if eye_metrics and eye_metrics.yawn_detected:
        st.session_state.events.rows.append({"timestamp": iso_now(), "event": "yawn_detected", "details": f"Yawn #{eye_metrics.yawn_count}"})
    if state.status != st.session_state.prev_status:
        st.session_state.events.rows.append({"timestamp": iso_now(), "event": "status_changed", "details": f"{st.session_state.prev_status} → {state.status}"})
        st.session_state.prev_status = state.status
    if state.alert_level != st.session_state.prev_alert:
        st.session_state.events.rows.append({"timestamp": iso_now(), "event": "alert_changed", "details": f"{st.session_state.prev_alert} → {state.alert_level}"})
        st.session_state.prev_alert = state.alert_level


# ---------------------------------------------------------------------------
# Chart rendering (called infrequently)
# ---------------------------------------------------------------------------
def _render_charts(chart_points: int) -> plt.Figure:
    h = st.session_state.history
    if len(h.elapsed) < 3:
        return None
    n = min(chart_points, len(h.elapsed))
    x = list(h.elapsed)[-n:]
    specs = [
        (list(h.ear)[-n:], "Eye Aspect Ratio", "#00d1ff"),
        (list(h.drowsiness)[-n:], "Drowsiness Score", "#ff5c5c"),
        (list(h.blink_rate)[-n:], "Blink Rate (BPM)", "#ffd166"),
        (list(h.attention)[-n:], "Attention Score", "#2ecc71"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 6), facecolor="#0b111b")
    for ax, (y, title, color) in zip(axes.flatten(), specs):
        ax.set_facecolor("#121927")
        ax.plot(x, y, color=color, linewidth=1.8)
        ax.fill_between(x, y, alpha=0.06, color=color)
        ax.set_title(title, color="#e8edf5", fontsize=10, fontweight="bold")
        ax.tick_params(colors="#98a7bb", labelsize=7)
        ax.grid(alpha=0.1, color="#b8c2d1")
        for s in ax.spines.values():
            s.set_color("#1e2a3e")
    plt.tight_layout(pad=1.5)
    return fig


def _status_html(label: str) -> str:
    cmap = {"SAFE": "#2ecc71", "WARNING": "#f39c12", "DROWSY": "#e74c3c", "IDLE": "#636e7f"}
    c = cmap.get(label.upper(), "#95a5a6")
    return f'<span class="status-chip" style="background:{c};">{label}</span>'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(_THEME_CSS, unsafe_allow_html=True)
    settings = load_settings("settings.json")
    _init_session_state(settings)

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown('<div class="hero-title">🚗 Controls</div>', unsafe_allow_html=True)
        st.write("")
        if not st.session_state.monitoring:
            st.session_state.camera_source = st.number_input("📷 Camera", min_value=0, max_value=10, value=st.session_state.camera_source, step=1)
            if st.button("▶️  Start Monitoring", use_container_width=True, type="primary"):
                _start_monitoring()
                st.rerun()
        else:
            if st.button("⏹  Stop Monitoring", use_container_width=True, type="secondary"):
                _stop_monitoring()
                st.rerun()
        st.divider()
        st.session_state.show_landmarks = st.toggle("👁 Show Landmarks", value=st.session_state.show_landmarks)
        st.session_state.night_mode = st.toggle("🌙 Night Mode", value=st.session_state.night_mode)
        chart_points = st.slider("📊 Chart Points", 30, 600, 240)
        st.divider()
        st.caption("Press **Stop** to end session and save logs.")

    # ---- Header ----
    st.markdown('<div class="hero-title">WakeBuddy</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-caption">Real-time AI-powered fatigue monitoring, analytics & alerts.</div>', unsafe_allow_html=True)

    if not st.session_state.monitoring:
        st.info("👈 Click **Start Monitoring** in the sidebar to begin.")
        h = st.session_state.history
        if len(h.elapsed) > 3:
            st.subheader("📊 Last Session — Signal Trends")
            fig = _render_charts(chart_points)
            if fig:
                st.pyplot(fig, width="stretch")
                plt.close(fig)
            if st.session_state.events.rows:
                st.subheader("📋 Last Session — Events")
                st.dataframe(pd.DataFrame(st.session_state.events.rows), width="stretch", hide_index=True)
        return

    # ---- Live monitoring layout (create placeholders ONCE) ----
    cap = st.session_state.capture
    if cap is None or not cap.isOpened():
        st.error("Camera not available.")
        _stop_monitoring()
        return

    vid_col, status_col = st.columns([1.6, 1.0])
    with vid_col:
        frame_placeholder = st.empty()
    with status_col:
        status_placeholder = st.empty()

    # Metric row placeholders
    metrics_row1 = st.empty()
    metrics_row2 = st.empty()

    # Chart + events
    chart_header = st.empty()
    chart_placeholder = st.empty()
    events_header = st.empty()
    events_placeholder = st.empty()

    # ---- Streaming loop — only updates placeholders, no st.rerun() ----
    last_metrics_update = 0.0
    last_chart_update = 0.0
    fps_counter = 0
    fps_start = time.time()
    display_fps = 0.0

    while st.session_state.monitoring:
        ok, frame = cap.read()
        if not ok:
            st.warning("⚠️ Camera feed lost.")
            _stop_monitoring()
            break

        st.session_state.frame_count += 1
        now = time.time()
        elapsed = now - st.session_state.start_time

        # Process frame
        annotated, face_result, eye_metrics, state = _process_frame(frame)
        _update_history(elapsed, face_result, eye_metrics, state)

        # FPS calculation
        fps_counter += 1
        fps_elapsed = now - fps_start
        if fps_elapsed >= 1.0:
            display_fps = fps_counter / fps_elapsed
            fps_counter = 0
            fps_start = now

        # --- Update video feed (EVERY frame) ---
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(rgb, channels="RGB", width="stretch")

        # --- Update metrics + status (every ~0.5s to reduce overhead) ---
        if now - last_metrics_update > 0.5:
            last_metrics_update = now

            alert_display = state.alert_level.upper() if state.alert_level != "none" else "NONE"
            signals_md = "\n".join(f"• {r}" for r in state.reasons[:4]) if state.reasons else "• Normal"

            with status_placeholder.container():
                st.markdown('<div class="panel-card">', unsafe_allow_html=True)
                st.markdown(_status_html(state.status), unsafe_allow_html=True)
                st.write("")
                st.metric("🔔 Alert", alert_display)
                st.metric("⏱ Session", format_duration(elapsed))
                st.metric("🎯 Confidence", f"{face_result.confidence:.2f}")
                st.metric("📐 Pitch / Yaw", f"{face_result.head_pose.pitch:.1f}° / {face_result.head_pose.yaw:.1f}°")
                st.markdown("</div>", unsafe_allow_html=True)
                st.markdown('<p class="signal-label">Active Signals</p>', unsafe_allow_html=True)
                st.markdown(signals_md)

            with metrics_row1.container():
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("👁 Blinks", eye_metrics.blink_count if eye_metrics else 0)
                c2.metric("💓 Blink Rate", f"{eye_metrics.blink_rate_bpm if eye_metrics else 0.0:.1f}/min")
                c3.metric("📏 EAR", f"{eye_metrics.average_ear if eye_metrics else 0.0:.3f}")
                c4.metric("🎞 FPS", f"{display_fps:.1f}")

            with metrics_row2.container():
                c5, c6, c7, c8 = st.columns(4)
                c5.metric("😴 Drowsiness", f"{state.drowsiness_score:.1f}/100")
                c6.metric("🧠 Attention", f"{state.attention_score:.1f}/100")
                c7.metric("🥱 Yawns", eye_metrics.yawn_count if eye_metrics else 0)
                c8.metric("📈 Trend", f"{state.fatigue_trend:+.3f}")

        # --- Update charts (every ~5s to avoid heavy matplotlib work) ---
        if now - last_chart_update > 5.0:
            last_chart_update = now
            chart_header.subheader("📊 Signal Trends")
            fig = _render_charts(chart_points)
            if fig:
                chart_placeholder.pyplot(fig, width="stretch")
                plt.close(fig)
            else:
                chart_placeholder.info("📊 Collecting data for charts…")

            if st.session_state.events.rows:
                events_header.subheader("📋 Recent Events")
                events_placeholder.dataframe(
                    pd.DataFrame(st.session_state.events.rows).tail(12),
                    width="stretch",
                    hide_index=True,
                )


if __name__ == "__main__":
    main()
