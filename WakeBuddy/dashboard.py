from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils import format_duration, get_latest_session_files, load_settings


st.set_page_config(page_title="Driver Drowsiness Dashboard", page_icon="🚗", layout="wide")


def load_json(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def inject_theme() -> None:
    st.markdown(
        """
        <style>
            .stApp {
                background: radial-gradient(circle at top, #192233 0%, #0a0e16 55%, #05070c 100%);
                color: #e8edf5;
            }
            [data-testid="stMetricValue"] {
                color: #f7fafc;
            }
            .panel-card {
                background: rgba(18, 24, 36, 0.9);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 16px;
                padding: 14px 18px;
                box-shadow: 0 18px 32px rgba(0, 0, 0, 0.28);
            }
            .status-chip {
                display: inline-block;
                padding: 8px 14px;
                border-radius: 999px;
                font-weight: 700;
                letter-spacing: 0.04em;
                color: #081018;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_html(label: str) -> str:
    color_map = {"SAFE": "#2ecc71", "WARNING": "#f39c12", "DROWSY": "#e74c3c"}
    color = color_map.get(label.upper(), "#95a5a6")
    return f'<span class="status-chip" style="background:{color};">{label}</span>'


def read_metrics(csv_path: Path | None) -> pd.DataFrame:
    if csv_path is None or not csv_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(csv_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def render_charts(metrics_df: pd.DataFrame, chart_points: int) -> None:
    if metrics_df.empty:
        st.info("No session metrics yet. Start `python main.py` to begin monitoring.")
        return

    recent = metrics_df.tail(chart_points)
    x = recent["elapsed_seconds"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), facecolor="#0b111b")
    axes = axes.flatten()

    chart_specs = [
        ("average_ear", "Eye Aspect Ratio", "#00d1ff"),
        ("drowsiness_score", "Drowsiness Score", "#ff5c5c"),
        ("blink_rate_bpm", "Blink Rate (BPM)", "#ffd166"),
        ("attention_score", "Attention Score", "#2ecc71"),
    ]

    for axis, (column, title, color) in zip(axes, chart_specs):
        axis.set_facecolor("#121927")
        axis.plot(x, recent[column], color=color, linewidth=2.2)
        axis.set_title(title, color="#e8edf5", fontsize=12)
        axis.tick_params(colors="#98a7bb")
        axis.grid(alpha=0.15, color="#b8c2d1")
        axis.set_xlabel("Session Time (s)", color="#9ba8ba")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)


def main() -> None:
    inject_theme()
    settings = load_settings("settings.json")
    files = get_latest_session_files(settings["logging"]["directory"])
    live_state = load_json(files["live_state_json"])
    summary = load_json(files["summary_json"])
    metrics_df = read_metrics(files["metrics_csv"])
    events_df = read_metrics(files["events_csv"])

    st.title("Driver Drowsiness Detection Dashboard")
    st.caption("Live AI-powered fatigue monitoring, session analytics, and event traceability.")

    top_left, top_right = st.columns([1.6, 1.0])
    with top_left:
        preview_path = files["preview_frame"]
        if preview_path is not None and preview_path.exists():
            st.image(str(preview_path), caption="Latest live monitoring frame", use_container_width=True)
        else:
            st.info("Preview frame will appear here once monitoring starts.")

    with top_right:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        status = live_state.get("status", "IDLE")
        st.markdown(status_html(status), unsafe_allow_html=True)
        st.write("")
        st.metric("Alert Status", live_state.get("alert_level", "none").upper())
        st.metric("Session Duration", format_duration(live_state.get("session_duration", 0)))
        st.metric("Detection Confidence", f'{live_state.get("confidence", 0.0):.2f}')
        st.markdown("</div>", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Blinks", int(live_state.get("blink_count", 0)))
    col2.metric("Blink Rate", f'{live_state.get("blink_rate_bpm", 0.0):.1f} / min')
    col3.metric("EAR", f'{live_state.get("average_ear", 0.0):.3f}')
    col4.metric("FPS", f'{live_state.get("fps", 0.0):.1f}')

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Drowsiness Score", f'{live_state.get("drowsiness_score", 0.0):.1f}')
    col6.metric("Attention Score", f'{live_state.get("attention_score", 0.0):.1f}')
    col7.metric("Yawns", int(live_state.get("yawn_count", 0)))
    col8.metric("Head Yaw / Pitch", f'{live_state.get("head_yaw", 0.0):.1f} / {live_state.get("head_pitch", 0.0):.1f}')

    st.subheader("Signal Trends")
    render_charts(metrics_df, chart_points=settings["dashboard"]["chart_points"])

    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("Session Summary")
        if summary:
            st.json(summary, expanded=False)
        else:
            st.info("Session summary will appear after a monitoring session finishes.")

    with right:
        st.subheader("Recent Events")
        if not events_df.empty:
            st.dataframe(events_df.tail(20), use_container_width=True, hide_index=True)
        else:
            st.info("No events logged yet.")

    auto_refresh = st.sidebar.toggle("Auto Refresh", value=True)
    st.sidebar.caption("Use auto refresh while `main.py` is running.")
    if auto_refresh:
        time.sleep(settings["dashboard"]["refresh_ms"] / 1000.0)
        st.rerun()


if __name__ == "__main__":
    main()
