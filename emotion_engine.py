"""Advanced Unified Emotion Engine.

Features:
- Continuous Valence (-1..1), Arousal (-1..1), Warmth (0..1)
- Critically-damped spring-damper interpolation for dimensions, RGB colors, and eye morphing
- Visual emotion history smoothing (majority / confidence-weighted)
- Idle homeostatic drift gently back toward calm
- Persistent SQLite state + transition event log
"""

from __future__ import annotations

import collections
import sqlite3
import threading
import time
from typing import Any, Callable

import config


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (float(int(h[0:2], 16)), float(int(h[2:4], 16)), float(int(h[4:6], 16)))


def _rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    r = int(_clamp(round(rgb[0]), 0, 255))
    g = int(_clamp(round(rgb[1]), 0, 255))
    b = int(_clamp(round(rgb[2]), 0, 255))
    return f"#{r:02X}{g:02X}{b:02X}"


class EmotionEngine:
    """Fuses visual user emotion and conversational intent into smooth robot mood."""

    _VISUAL_MAP = {
        "happy": (0.78, 0.48, 0.72),
        "surprise": (0.42, 0.75, 0.56),
        "neutral": (0.22, -0.10, 0.55),
        "sad": (-0.58, -0.42, 0.88),
        "angry": (-0.52, 0.48, 0.78),
        "fear": (-0.48, 0.52, 0.90),
        "disgust": (-0.42, 0.22, 0.62),
    }

    def __init__(self, db_path: str = config.DB_PATH) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._listeners: list[Callable[[dict[str, Any]], None]] = []

        # Visual smoothing queue
        self._visual_window: collections.deque[str] = collections.deque(
            maxlen=config.EMOTION_HISTORY_WINDOW
        )
        self._last_visual_emotion: str = "neutral"

        # Current discrete mood
        self.mood: str = "calm"
        spec = config.EMOTION_SPECS["calm"]

        # Continuous affective dimensions
        self.valence: float = spec["valence"]
        self.arousal: float = spec["arousal"]
        self.warmth: float = spec["warmth"]

        # Targets & velocities
        self._target_mood: str = "calm"
        self._target_valence: float = self.valence
        self._target_arousal: float = self.arousal
        self._target_warmth: float = self.warmth
        self._vel_v = 0.0
        self._vel_a = 0.0
        self._vel_w = 0.0

        # Smooth RGB morphing
        self._color_rgb = list(_hex_to_rgb(spec["color"]))
        self._glow_rgb = list(_hex_to_rgb(spec["glow"]))
        self._target_color_rgb = list(self._color_rgb)
        self._target_glow_rgb = list(self._glow_rgb)

        # Smooth eye morphing parameters
        self._eye_sx = float(spec["eye_scale_x"])
        self._eye_sy = float(spec["eye_scale_y"])
        self._pupil_scale = float(spec["pupil_scale"])
        self._head_tilt = float(spec["head_tilt_deg"])
        self._mouth_curve = float(spec["mouth_curve"])
        self._blush_alpha = 0.0
        self._aura_alpha = 0.0
        self._ring_alpha = 0.0
        self._sad_lid = 0.0
        self._love_curve = 0.0

        self._last_update = time.monotonic()
        self._last_interaction = time.monotonic()
        self._sleeping = False
        self._last_trend = "steady"

        self._init_db()
        self._load_latest_state()

    def _init_db(self) -> None:
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS emotion_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    mood TEXT NOT NULL,
                    valence REAL NOT NULL,
                    arousal REAL NOT NULL,
                    warmth REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS emotion_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    source TEXT NOT NULL,
                    from_mood TEXT NOT NULL,
                    to_mood TEXT NOT NULL,
                    valence REAL NOT NULL,
                    arousal REAL NOT NULL,
                    warmth REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _load_latest_state(self) -> None:
        try:
            with sqlite3.connect(self._db_path) as conn:
                row = conn.execute(
                    "SELECT mood, valence, arousal, warmth FROM emotion_state WHERE id = 1"
                ).fetchone()
                if row and row[0] in config.EMOTIONS:
                    loaded = row[0] if row[0] != "sleep" else "calm"
                    spec = config.EMOTION_SPECS[loaded]
                    self.mood = loaded
                    self._target_mood = loaded
                    self.valence = float(row[1]) if row[0] != "sleep" else spec["valence"]
                    self.arousal = float(row[2]) if row[0] != "sleep" else spec["arousal"]
                    self.warmth = float(row[3]) if row[0] != "sleep" else spec["warmth"]
                    self._target_valence = self.valence
                    self._target_arousal = self.arousal
                    self._target_warmth = self.warmth
                    self._apply_visual_targets(loaded, snap=True)
        except Exception as exc:
            print(f"[Emotion] Failed to load state: {exc}")

    def _persist_state(self, source: str = "brain", prev_mood: str | None = None) -> None:
        try:
            now = time.time()
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO emotion_state (id, mood, valence, arousal, warmth, updated_at)
                    VALUES (1, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        mood = excluded.mood,
                        valence = excluded.valence,
                        arousal = excluded.arousal,
                        warmth = excluded.warmth,
                        updated_at = excluded.updated_at
                    """,
                    (self.mood, self.valence, self.arousal, self.warmth, now),
                )
                if prev_mood is not None and prev_mood != self.mood:
                    conn.execute(
                        """
                        INSERT INTO emotion_events (timestamp, source, from_mood, to_mood, valence, arousal, warmth)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (now, source, prev_mood, self.mood, self.valence, self.arousal, self.warmth),
                    )
                conn.commit()
        except Exception as exc:
            print(f"[Emotion] Failed to persist state: {exc}")

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._lock:
            self._listeners.append(callback)

    def _emit_change(self) -> None:
        snap = self.get_state()
        for cb in list(self._listeners):
            try:
                cb(snap)
            except Exception:
                pass

    def _apply_visual_targets(self, mood: str, snap: bool = False) -> None:
        spec = config.EMOTION_SPECS.get(mood, config.EMOTION_SPECS["calm"])
        self._target_color_rgb = list(_hex_to_rgb(spec["color"]))
        self._target_glow_rgb = list(_hex_to_rgb(spec["glow"]))
        if snap:
            self._color_rgb = list(self._target_color_rgb)
            self._glow_rgb = list(self._target_glow_rgb)
            self._eye_sx = float(spec["eye_scale_x"])
            self._eye_sy = float(spec["eye_scale_y"])
            self._pupil_scale = float(spec["pupil_scale"])
            self._head_tilt = float(spec["head_tilt_deg"])
            self._mouth_curve = float(spec["mouth_curve"])
            self._blush_alpha = 1.0 if mood == "loving" else 0.0
            self._aura_alpha = 1.0 if mood in ("caring", "comfort") else 0.0
            self._ring_alpha = 1.0 if mood == "helping" else 0.0
            self._sad_lid = 1.0 if mood == "sad" else 0.0
            self._love_curve = 1.0 if mood == "loving" else 0.0

    def update_from_visual(self, user_emotion: str, confidence: float = 0.8) -> None:
        """Fuse smoothed visual user emotion without causing jitter."""
        key = (user_emotion or "neutral").strip().lower()
        changed_mood = False
        with self._lock:
            if self._sleeping:
                return
            self._visual_window.append(key)
            # Majority vote over sliding window for stability
            counts = collections.Counter(self._visual_window)
            smoothed, freq = counts.most_common(1)[0]
            if freq < max(1, len(self._visual_window) // 2):
                return

            self._last_visual_emotion = smoothed
            v, a, w = self._VISUAL_MAP.get(smoothed, (0.22, -0.10, 0.55))
            weight = _clamp(0.18 * float(confidence), 0.06, 0.28)
            self._target_valence = _clamp(self._target_valence * (1.0 - weight) + v * weight, -1.0, 1.0)
            self._target_arousal = _clamp(self._target_arousal * (1.0 - weight) + a * weight, -1.0, 1.0)
            self._target_warmth = _clamp(self._target_warmth * (1.0 - weight) + w * weight, 0.0, 1.0)

            # Gentle empathetic shift only when currently idle/calm
            prev = self.mood
            if time.monotonic() - self._last_interaction > 8.0 and self.mood == "calm":
                if smoothed in ("sad", "fear"):
                    self.mood = "comfort"
                    self._target_mood = "comfort"
                    self._apply_visual_targets("comfort")
                    changed_mood = True
                elif smoothed == "happy":
                    self.mood = "caring"
                    self._target_mood = "caring"
                    self._apply_visual_targets("caring")
                    changed_mood = True
                elif smoothed == "angry":
                    self.mood = "caring"
                    self._target_mood = "caring"
                    self._apply_visual_targets("caring")
                    changed_mood = True
            if changed_mood:
                self._persist_state(source="visual", prev_mood=prev)

        if changed_mood:
            self._emit_change()

    def update_from_brain(
        self,
        mood: str,
        valence: float | None = None,
        arousal: float | None = None,
        warmth: float | None = None,
        source: str = "brain",
    ) -> None:
        """Apply conversational intent and continuous affective targets."""
        with self._lock:
            clean_mood = (mood or "calm").strip().lower()
            if clean_mood not in config.EMOTIONS:
                clean_mood = "calm"

            prev_mood = self.mood
            self._sleeping = clean_mood == "sleep"
            self._target_mood = clean_mood
            spec = config.EMOTION_SPECS[clean_mood]

            old_v = self._target_valence
            self._target_valence = _clamp(
                spec["valence"] if valence is None else float(valence), -1.0, 1.0
            )
            self._target_arousal = _clamp(
                spec["arousal"] if arousal is None else float(arousal), -1.0, 1.0
            )
            self._target_warmth = _clamp(
                spec["warmth"] if warmth is None else float(warmth), 0.0, 1.0
            )
            if self._target_valence - old_v > 0.12:
                self._last_trend = "rising"
            elif old_v - self._target_valence > 0.12:
                self._last_trend = "softening"
            else:
                self._last_trend = "steady"

            self.mood = clean_mood
            self._last_interaction = time.monotonic()
            self._apply_visual_targets(clean_mood)
            self._persist_state(source=source, prev_mood=prev_mood)

        self._emit_change()

    def preview_mood(self, mood: str) -> None:
        """Manually switch mood (keyboard 1-8 demo/calibration)."""
        if mood in config.EMOTIONS:
            print(f"[Emotion] Preview mood -> {mood}")
            self.update_from_brain(mood, source="manual")

    def set_sleep(self, sleeping: bool = True) -> None:
        if sleeping:
            self.update_from_brain("sleep", source="sleep")
        else:
            with self._lock:
                self._sleeping = False
            self.update_from_brain("calm", source="wake")

    def step(self) -> None:
        """Advance spring-damper interpolation for V-A-W, RGB colors, and eye morphing."""
        with self._lock:
            now = time.monotonic()
            dt = min(0.08, max(0.001, now - self._last_update))
            self._last_update = now

            # Idle homeostatic drift toward calm after extended silence
            if (
                not self._sleeping
                and self.mood not in ("calm", "sleep")
                and (now - self._last_interaction) > config.MOOD_IDLE_DRIFT_SEC
            ):
                prev = self.mood
                spec = config.EMOTION_SPECS["calm"]
                self.mood = "calm"
                self._target_mood = "calm"
                self._target_valence = spec["valence"]
                self._target_arousal = spec["arousal"]
                self._target_warmth = spec["warmth"]
                self._apply_visual_targets("calm")
                self._last_interaction = now
                self._persist_state(source="drift", prev_mood=prev)

            # Second-order critically-damped spring for valence/arousal/warmth
            stiffness = 15.0
            damping = 7.75  # ~2 * sqrt(stiffness) for smooth no-overshoot feel
            for attr, vel_attr, target in (
                ("valence", "_vel_v", self._target_valence),
                ("arousal", "_vel_a", self._target_arousal),
                ("warmth", "_vel_w", self._target_warmth),
            ):
                pos = getattr(self, attr)
                vel = getattr(self, vel_attr)
                force = (target - pos) * stiffness - vel * damping
                vel += force * dt
                pos += vel * dt
                setattr(self, attr, pos)
                setattr(self, vel_attr, vel)

            self.valence = _clamp(self.valence, -1.0, 1.0)
            self.arousal = _clamp(self.arousal, -1.0, 1.0)
            self.warmth = _clamp(self.warmth, 0.0, 1.0)

            # Smooth exponential color & shape morphing
            k_color = 1.0 - pow(0.002, dt)  # Smooth ~0.5s color blend
            k_shape = 1.0 - pow(0.0005, dt)
            for i in range(3):
                self._color_rgb[i] += (self._target_color_rgb[i] - self._color_rgb[i]) * k_color
                self._glow_rgb[i] += (self._target_glow_rgb[i] - self._glow_rgb[i]) * k_color

            spec = config.EMOTION_SPECS.get(self.mood, config.EMOTION_SPECS["calm"])
            self._eye_sx += (spec["eye_scale_x"] - self._eye_sx) * k_shape
            self._eye_sy += (spec["eye_scale_y"] - self._eye_sy) * k_shape
            self._pupil_scale += (spec["pupil_scale"] - self._pupil_scale) * k_shape
            self._head_tilt += (spec["head_tilt_deg"] - self._head_tilt) * k_shape
            self._mouth_curve += (spec["mouth_curve"] - self._mouth_curve) * k_shape

            self._blush_alpha += ((1.0 if self.mood == "loving" else 0.0) - self._blush_alpha) * k_color
            self._aura_alpha += ((1.0 if self.mood in ("caring", "comfort") else 0.0) - self._aura_alpha) * k_color
            self._ring_alpha += ((1.0 if self.mood == "helping" else 0.0) - self._ring_alpha) * k_color
            self._sad_lid += ((1.0 if self.mood == "sad" else 0.0) - self._sad_lid) * k_shape
            self._love_curve += ((1.0 if self.mood == "loving" else 0.0) - self._love_curve) * k_shape

    def get_state(self) -> dict[str, Any]:
        """Return full interpolated affective snapshot for GUI, Brain, Voice, and ESP32."""
        self.step()
        with self._lock:
            spec = config.EMOTION_SPECS.get(self.mood, config.EMOTION_SPECS["calm"])
            # Subtle speed modulation around spec speed from live arousal
            arousal_nudge = (self.arousal - spec["arousal"]) * 0.06
            voice_speed = round(_clamp(spec["voice_speed"] + arousal_nudge, 0.84, 1.20), 3)
            return {
                "mood": self.mood,
                "valence": round(self.valence, 3),
                "arousal": round(self.arousal, 3),
                "warmth": round(self.warmth, 3),
                "trend": self._last_trend,
                "visual_emotion": self._last_visual_emotion,
                "voice_speed": voice_speed,
                "tone_instruction": spec["tone"],
                "color_hex": _rgb_to_hex(tuple(self._color_rgb)),
                "glow_hex": _rgb_to_hex(tuple(self._glow_rgb)),
                "color_rgb": tuple(int(_clamp(round(c), 0, 255)) for c in self._color_rgb),
                "glow_rgb": tuple(int(_clamp(round(c), 0, 255)) for c in self._glow_rgb),
                "eye_scale_x": self._eye_sx,
                "eye_scale_y": self._eye_sy,
                "pupil_scale": self._pupil_scale,
                "head_tilt_deg": self._head_tilt,
                "mouth_curve": self._mouth_curve,
                "blush_alpha": self._blush_alpha,
                "aura_alpha": self._aura_alpha,
                "ring_alpha": self._ring_alpha,
                "sad_lid": self._sad_lid,
                "love_curve": self._love_curve,
                "breath_hz": spec["breath_hz"],
                "blink_min": spec["blink_min"],
                "blink_max": spec["blink_max"],
            }
