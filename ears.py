"""Background microphone listener with echo guard and resilient error handling."""

from __future__ import annotations

import threading
import time
from typing import Callable

import config


class Ears:
    """Listens for user speech on a daemon thread and emits recognized text."""

    def __init__(
        self,
        on_speech: Callable[[str], None],
        on_state_change: Callable[[str], None] | None = None,
        is_busy_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._on_speech = on_speech
        self._on_state_change = on_state_change
        self._is_busy_fn = is_busy_fn

        self._running = False
        self._thread: threading.Thread | None = None
        self._available = False
        self._mute = False
        self._language = config.STT_LANGUAGE
        self._cooldown_until = 0.0
        self._last_error_log = 0.0
        self._recalibrate_flag = threading.Event()

    @property
    def is_available(self) -> bool:
        return self._available

    def set_language(self, lang_code: str) -> None:
        self._language = (lang_code or config.STT_LANGUAGE).strip()
        print(f"[Ears] STT language -> {self._language}")

    def set_muted(self, muted: bool) -> None:
        self._mute = bool(muted)

    def notify_tts_finished(self) -> None:
        """Prevent the mic from immediately hearing the tail end of TTS playback."""
        self._cooldown_until = time.monotonic() + config.ECHO_GUARD_SEC

    def request_recalibrate(self) -> None:
        self._recalibrate_flag.set()

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._listen_loop, name="EarsListener", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _emit_state(self, label: str) -> None:
        if self._on_state_change:
            try:
                self._on_state_change(label)
            except Exception:
                pass

    def _listen_loop(self) -> None:
        try:
            import speech_recognition as sr  # type: ignore
        except Exception as exc:
            print(f"[Ears] SpeechRecognition unavailable ({exc}). Use GUI text chat (T).")
            self._running = False
            self._emit_state("Text mode")
            return

        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = config.STT_PAUSE_THRESHOLD
        recognizer.non_speaking_duration = 0.35

        try:
            mic = sr.Microphone()
        except Exception as exc:
            print(f"[Ears] Microphone unavailable ({exc}). Use GUI text chat (T).")
            self._running = False
            self._emit_state("Text mode")
            return

        def calibrate() -> bool:
            print("[Ears] Calibrating ambient noise...")
            try:
                with mic as source:
                    recognizer.adjust_for_ambient_noise(source, duration=0.5)
                if recognizer.energy_threshold > config.STT_MAX_ENERGY_THRESHOLD:
                    recognizer.energy_threshold = config.STT_MAX_ENERGY_THRESHOLD
                print(
                    f"[Ears] Ready (energy threshold={recognizer.energy_threshold:.0f}, lang={self._language})."
                )
                return True
            except Exception as exc:
                print(f"[Ears] Mic calibration failed ({exc}).")
                return False

        if not calibrate():
            self._running = False
            self._emit_state("Text mode")
            return

        self._available = True
        while self._running:
            if self._recalibrate_flag.is_set():
                self._recalibrate_flag.clear()
                calibrate()

            if self._mute:
                self._emit_state("Muted")
                time.sleep(0.2)
                continue

            if time.monotonic() < self._cooldown_until or (self._is_busy_fn and self._is_busy_fn()):
                time.sleep(0.08)
                continue

            self._emit_state("Listening...")
            try:
                with mic as source:
                    audio = recognizer.listen(
                        source,
                        timeout=config.STT_TIMEOUT,
                        phrase_time_limit=config.STT_PHRASE_TIME_LIMIT,
                    )
            except sr.WaitTimeoutError:
                continue
            except Exception as exc:
                if time.monotonic() - self._last_error_log > 5.0:
                    print(f"[Ears] Listen error: {exc}")
                    self._last_error_log = time.monotonic()
                time.sleep(0.35)
                continue

            if not self._running or (self._is_busy_fn and self._is_busy_fn()):
                continue

            try:
                text = recognizer.recognize_google(audio, language=self._language).strip()
                if len(text) >= 2:
                    print(f"[Ears] Heard: {text}")
                    self._on_speech(text)
            except sr.UnknownValueError:
                continue
            except sr.RequestError as exc:
                if time.monotonic() - self._last_error_log > 15.0:
                    print(f"[Ears] Speech API unreachable ({exc}). Use GUI text chat (T) offline.")
                    self._last_error_log = time.monotonic()
                time.sleep(1.5)
            except Exception as exc:
                if time.monotonic() - self._last_error_log > 5.0:
                    print(f"[Ears] Recognition error: {exc}")
                    self._last_error_log = time.monotonic()
                time.sleep(0.4)
