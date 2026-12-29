"""Advanced Kokoro TTS with sentence queue, barge-in interrupt, and live mouth envelope.

Features:
- Strips markdown, URLs, emojis, <think> tags, and EMOTION: metadata before speaking
- Asynchronous sentence queue (enqueue while Ollama is still streaming!)
- Instant interrupt() for barge-in or Spacebar stop
- Smooth RMS mouth amplitude envelope for 60 FPS GUI waveform
- Graceful fallback envelope simulation when Kokoro/espeak-ng is not yet installed
"""

from __future__ import annotations

import math
import queue
import re
import threading
import time
from typing import Callable

import numpy as np

import config


class Voice:
    """Offline Kokoro TTS wrapper with live speaking state and amplitude envelope."""

    def __init__(
        self,
        on_amplitude: Callable[[float], None] | None = None,
        on_done: Callable[[], None] | None = None,
    ) -> None:
        self._on_amplitude = on_amplitude
        self._on_done = on_done

        self._pipeline = None
        self._init_lock = threading.Lock()
        self._init_attempted = False
        self._engine_name = "pending"

        self._queue: queue.Queue[tuple[str, float]] = queue.Queue()
        self._interrupt = threading.Event()
        self._running = True
        self._worker = threading.Thread(target=self._playback_loop, name="VoiceWorker", daemon=True)
        self._worker.start()

        self.is_speaking: bool = False
        self.amplitude: float = 0.0

    @property
    def engine_name(self) -> str:
        return self._engine_name

    def warm_up_async(self) -> None:
        """Pre-load Kokoro English pipeline in background."""
        threading.Thread(target=self._ensure_pipeline, name="VoiceWarmup", daemon=True).start()

    def _ensure_pipeline(self) -> object | None:
        with self._init_lock:
            if self._pipeline is not None:
                return self._pipeline
            if self._init_attempted:
                return None
            self._init_attempted = True
            try:
                import torch  # type: ignore

                # PyTorch 2.16 removed torch.jit.script, which curated_transformers (loaded via spacy) still decorates with.
                if not hasattr(torch.jit, "script"):
                    torch.jit.script = lambda obj, *a, **kw: obj

                from kokoro import KPipeline  # type: ignore

                self._pipeline = KPipeline(
                    lang_code=config.KOKORO_LANG_CODE,
                    repo_id="hexgrad/Kokoro-82M",
                )
                self._engine_name = f"kokoro:{config.KOKORO_VOICE}"
                print(f"[Voice] Kokoro ready (voice={config.KOKORO_VOICE}).")
                return self._pipeline
            except Exception as exc:
                self._pipeline = None
                self._engine_name = "silent-sim"
                print(f"[Voice] Kokoro unavailable ({exc}). Using silent mouth-wave fallback.")
                return None

    @staticmethod
    def clean_text(text: str) -> str:
        cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"EMOTION:.*$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
        cleaned = re.sub(r"https?://\S+", "", cleaned)
        cleaned = re.sub(r"[*_`~#>\[\]()]", "", cleaned)
        cleaned = re.sub(r"[^\x00-\x7F]+", " ", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    def enqueue(self, text: str, speed: float = 1.0) -> None:
        """Queue a sentence for immediate non-blocking playback."""
        clean = self.clean_text(text)
        if not clean:
            return
        self._interrupt.clear()
        self._queue.put((clean, float(speed)))

    def speak(self, text: str, speed: float = 1.0) -> None:
        """Queue and block until speech finishes (or is interrupted)."""
        self.enqueue(text, speed=speed)
        self.wait_until_done()

    def wait_until_done(self, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._queue.empty() and not self.is_speaking:
                return
            if self._interrupt.is_set():
                return
            time.sleep(0.05)

    def interrupt(self) -> None:
        """Immediately stop active playback and clear queued sentences."""
        self._interrupt.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break
        self.amplitude = 0.0
        self.is_speaking = False

    def stop(self) -> None:
        self._running = False
        self.interrupt()

    def _emit_amp(self, amp: float) -> None:
        self.amplitude = amp
        if self._on_amplitude:
            try:
                self._on_amplitude(amp)
            except Exception:
                pass

    def _playback_loop(self) -> None:
        while self._running:
            try:
                text, speed = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue

            try:
                self._play_one(text, speed)
            finally:
                self._queue.task_done()
                if self._queue.empty():
                    self._emit_amp(0.0)
                    self.is_speaking = False
                    if self._on_done:
                        try:
                            self._on_done()
                        except Exception:
                            pass

    def _play_one(self, clean: str, speed: float) -> None:
        if self._interrupt.is_set():
            return

        pipeline = self._ensure_pipeline()
        if pipeline is None:
            # Silent simulation keeps the mouth animated if Kokoro unavailable
            print(f"[Voice] (Silent) {clean}")
            self.is_speaking = True
            duration = max(0.8, min(5.0, len(clean) * 0.055 / max(0.7, speed)))
            t0 = time.monotonic()
            while time.monotonic() - t0 < duration:
                if self._interrupt.is_set() or not self._running:
                    break
                p = time.monotonic() - t0
                amp = 0.35 + 0.45 * abs(math.sin(p * 11.0)) * (0.6 + 0.4 * math.sin(p * 3.7))
                self._emit_amp(amp)
                time.sleep(0.04)
            return

        try:
            import sounddevice as sd  # type: ignore

            self.is_speaking = True
            safe_speed = max(0.75, min(1.30, speed))
            generator = pipeline(
                clean,
                voice=config.KOKORO_VOICE,
                speed=safe_speed,
            )

            smooth_amp = 0.0
            with sd.OutputStream(
                samplerate=config.KOKORO_SAMPLE_RATE,
                channels=1,
                dtype="float32",
            ) as stream:
                for _, _, audio in generator:
                    if self._interrupt.is_set() or not self._running:
                        break
                    if audio is None or len(audio) == 0:
                        continue
                    samples = np.asarray(audio, dtype=np.float32)
                    chunk_size = int(config.KOKORO_SAMPLE_RATE * 0.04)  # 40 ms chunks
                    for idx in range(0, len(samples), chunk_size):
                        if self._interrupt.is_set() or not self._running:
                            break
                        chunk = samples[idx : idx + chunk_size]
                        rms = float(np.sqrt(np.mean(chunk**2))) if len(chunk) else 0.0
                        target = min(1.0, rms * 5.2)
                        smooth_amp = smooth_amp * 0.35 + target * 0.65
                        self._emit_amp(smooth_amp)
                        stream.write(chunk)
        except Exception as exc:
            print(f"[Voice] Playback error: {exc}")
        finally:
            self._emit_amp(0.0)
