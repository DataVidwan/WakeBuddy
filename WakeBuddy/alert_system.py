from __future__ import annotations

import math
import os
import threading
import time
import wave
from pathlib import Path
from typing import Any

import pygame


class AlertSystem:
    def __init__(self, settings: dict[str, Any]) -> None:
        alert_settings = settings["alerts"]
        self.audio_enabled = bool(alert_settings["audio_enabled"])
        self.warning_audio = bool(alert_settings["warning_audio"])
        self.critical_volume = float(alert_settings["critical_volume"])
        self.warning_volume = float(alert_settings["warning_volume"])
        self.alarm_path = Path("assets") / "alarm.wav"
        self.generated_alarm_path = Path("logs") / "generated_alarm.wav"

        self._backend = "silent"
        self._alarm_active = False
        self._current_level = "none"
        self._beep_thread: threading.Thread | None = None
        self._beep_stop = threading.Event()

        if self.audio_enabled:
            self._initialise_audio()

    @property
    def is_active(self) -> bool:
        return self._alarm_active

    def update(self, should_alert: bool, level: str) -> None:
        if not self.audio_enabled:
            self._alarm_active = should_alert
            self._current_level = level if should_alert else "none"
            return

        if should_alert and level == "warning" and not self.warning_audio:
            self.clear()
            return

        if should_alert:
            if not self._alarm_active or self._current_level != level:
                self._start(level)
        else:
            self.clear()

    def clear(self) -> None:
        if self._backend == "pygame":
            pygame.mixer.music.stop()
        elif self._backend == "winsound":
            self._beep_stop.set()
            if self._beep_thread and self._beep_thread.is_alive():
                self._beep_thread.join(timeout=1.0)
        self._alarm_active = False
        self._current_level = "none"

    def _start(self, level: str) -> None:
        self.clear()
        if self._backend == "pygame":
            volume = self.critical_volume if level == "critical" else self.warning_volume
            pygame.mixer.music.set_volume(volume)
            pygame.mixer.music.play(loops=-1)
        elif self._backend == "winsound":
            self._beep_stop.clear()
            self._beep_thread = threading.Thread(
                target=self._beep_loop,
                args=(level,),
                daemon=True,
            )
            self._beep_thread.start()
        self._alarm_active = True
        self._current_level = level

    def _initialise_audio(self) -> None:
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            pygame.mixer.init(frequency=22050, size=-16, channels=1)
            sound_path = self.alarm_path if self.alarm_path.exists() else self._ensure_generated_alarm()
            pygame.mixer.music.load(str(sound_path))
            self._backend = "pygame"
            return
        except Exception:
            pass

        try:
            import winsound  # type: ignore

            self._winsound = winsound
            self._backend = "winsound"
        except Exception:
            self._backend = "silent"

    def _ensure_generated_alarm(self) -> Path:
        self.generated_alarm_path.parent.mkdir(parents=True, exist_ok=True)
        if self.generated_alarm_path.exists():
            return self.generated_alarm_path

        sample_rate = 22050
        duration = 0.8
        tone_hz = 880
        amplitude = 16000
        n_samples = int(sample_rate * duration)
        waveform = bytearray()
        for index in range(n_samples):
            value = int(amplitude * math.sin(2 * math.pi * tone_hz * (index / sample_rate)))
            waveform.extend(int(value).to_bytes(2, byteorder="little", signed=True))
        with wave.open(str(self.generated_alarm_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(bytes(waveform))
        return self.generated_alarm_path

    def _beep_loop(self, level: str) -> None:
        if self._backend != "winsound":
            return
        frequency = 1400 if level == "critical" else 900
        duration_ms = 450 if level == "critical" else 250
        pause = 0.12 if level == "critical" else 0.2
        while not self._beep_stop.is_set():
            self._winsound.Beep(frequency, duration_ms)
            time.sleep(pause)
