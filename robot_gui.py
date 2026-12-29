"""Advanced 60 FPS PyQt6 animated robot face GUI.

Features:
- Smooth interpolated RGB color & shape morphing across all 8 unified emotions
- Dual glossy eye catchlights + micro-saccades + gaze tracking + proximity response
- Ambient emotion particles (hearts in loving, sparkles in excited, zZz in sleep)
- Organic audio-reactive speaking mouth waveform + thinking indicator dots
- Frosted top status pill (mood, user emotion, mic/brain status, HW/LLM dots)
- Optional corner webcam preview (off by default, C key or button)
- Optional slide-up text chat bar (T key or button) so you can talk OR type
- Optional affective telemetry overlay (D key) for V-A-W bars, FPS, latency, COM port
- Keyboard shortcuts: 1-8 preview emotions, F11 fullscreen, S sleep, Space stop voice, ESC exit
"""

from __future__ import annotations

import math
import random
import time
from typing import Callable

from PyQt6.QtCore import Qt, QTimer, QRectF, QPointF
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QBrush,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QPushButton, QWidget

import config


class _Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "max_life", "size", "kind")

    def __init__(self, x: float, y: float, vx: float, vy: float, max_life: float, size: float, kind: str) -> None:
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.life = 0.0
        self.max_life = max_life
        self.size = size
        self.kind = kind


class RobotFaceGUI(QWidget):
    """Expressive 60 FPS OLED-style robot face with live controls and telemetry."""

    def __init__(
        self,
        get_face_offset: Callable[[], tuple[float, float]],
        get_user_emotion: Callable[[], str],
        get_emotion_state: Callable[[], dict],
        get_voice_state: Callable[[], tuple[bool, float]],
        get_latest_frame: Callable[[], object | None],
        get_proximity: Callable[[], float] | None = None,
        get_hw_status: Callable[[], dict] | None = None,
        get_llm_status: Callable[[], dict] | None = None,
        on_user_text: Callable[[str], None] | None = None,
        on_preview_mood: Callable[[str], None] | None = None,
        on_interrupt: Callable[[], None] | None = None,
        on_toggle_sleep: Callable[[], None] | None = None,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._get_face_offset = get_face_offset
        self._get_user_emotion = get_user_emotion
        self._get_emotion_state = get_emotion_state
        self._get_voice_state = get_voice_state
        self._get_latest_frame = get_latest_frame
        self._get_proximity = get_proximity or (lambda: 0.0)
        self._get_hw_status = get_hw_status or (lambda: {"connected": False, "port": None})
        self._get_llm_status = get_llm_status or (lambda: {"reachable": False, "model_ready": False})
        self._on_user_text = on_user_text
        self._on_preview_mood = on_preview_mood
        self._on_interrupt = on_interrupt
        self._on_toggle_sleep = on_toggle_sleep
        self._on_exit = on_exit

        self._mic_status = "Starting..."
        self._caption_text = ""
        self._caption_until = 0.0
        self._show_preview = False
        self._show_debug = False
        self._show_chat = False

        # Smooth animation state
        self._eye_x = 0.0
        self._eye_y = 0.0
        self._saccade_x = 0.0
        self._saccade_y = 0.0
        self._next_saccade = time.monotonic() + 1.5
        self._blink_amount = 0.0
        self._blink_phase = 0.0
        self._double_blink_pending = False
        self._next_blink_time = time.monotonic() + random.uniform(2.0, 4.5)
        self._wave_phase = 0.0
        self._smooth_amp = 0.0
        self._particles: list[_Particle] = []
        self._next_particle = time.monotonic() + 0.3

        # FPS tracking
        self._frame_count = 0
        self._fps = 60.0
        self._fps_t0 = time.monotonic()
        self._last_tick = time.monotonic()

        self.setWindowTitle(config.GUI_TITLE)
        self.setMinimumSize(820, 540)
        self.resize(1160, 720)
        self.setStyleSheet(f"background-color: {config.GUI_BG_COLOR};")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        btn_style = (
            "QPushButton { background: rgba(15, 23, 42, 185); color: #CBD5E1; "
            "border: 1px solid rgba(148, 163, 184, 70); border-radius: 13px; "
            "padding: 5px 12px; font-size: 11px; }"
            "QPushButton:hover { background: rgba(30, 41, 59, 230); color: #F8FAFC; }"
        )

        self._chat_btn = QPushButton("Chat", self)
        self._chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chat_btn.setStyleSheet(btn_style)
        self._chat_btn.clicked.connect(self._toggle_chat)

        self._debug_btn = QPushButton("HUD", self)
        self._debug_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._debug_btn.setStyleSheet(btn_style)
        self._debug_btn.clicked.connect(self._toggle_debug)

        self._preview_btn = QPushButton("Cam: OFF", self)
        self._preview_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._preview_btn.setStyleSheet(btn_style)
        self._preview_btn.clicked.connect(self._toggle_preview)

        self._preview_label = QLabel(self)
        self._preview_label.setFixedSize(224, 168)
        self._preview_label.setStyleSheet(
            "border: 1px solid rgba(148, 163, 184, 120); border-radius: 10px; background: #000;"
        )
        self._preview_label.hide()

        # Slide-up text input bar (works without microphone!)
        self._chat_bar = QWidget(self)
        self._chat_bar.setStyleSheet(
            "background: rgba(15, 23, 42, 220); border: 1px solid rgba(148, 163, 184, 90); border-radius: 18px;"
        )
        chat_layout = QHBoxLayout(self._chat_bar)
        chat_layout.setContentsMargins(14, 6, 8, 6)
        self._chat_input = QLineEdit(self._chat_bar)
        self._chat_input.setPlaceholderText("Type to Robot V1 and press Enter...")
        self._chat_input.setStyleSheet(
            "QLineEdit { background: transparent; border: none; color: #F1F5F9; font-size: 13px; }"
        )
        self._chat_input.returnPressed.connect(self._submit_chat)
        self._send_btn = QPushButton("Send", self._chat_bar)
        self._send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_btn.setStyleSheet(
            "QPushButton { background: rgba(56, 217, 169, 210); color: #061018; "
            "border: none; border-radius: 12px; padding: 5px 14px; font-weight: 600; font-size: 12px; }"
            "QPushButton:hover { background: rgba(110, 231, 183, 240); }"
        )
        self._send_btn.clicked.connect(self._submit_chat)
        chat_layout.addWidget(self._chat_input)
        chat_layout.addWidget(self._send_btn)
        self._chat_bar.hide()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start(max(10, int(1000 / config.GUI_FPS)))

        if config.GUI_START_FULLSCREEN:
            self.showFullScreen()

    def set_mic_status(self, status: str) -> None:
        self._mic_status = status

    def set_caption(self, text: str, duration_sec: float = 8.0) -> None:
        self._caption_text = (text or "").strip()
        self._caption_until = time.monotonic() + duration_sec

    def _toggle_preview(self) -> None:
        self._show_preview = not self._show_preview
        self._preview_btn.setText("Cam: ON" if self._show_preview else "Cam: OFF")
        self._preview_label.setVisible(self._show_preview)

    def _toggle_debug(self) -> None:
        self._show_debug = not self._show_debug
        self.update()

    def _toggle_chat(self) -> None:
        self._show_chat = not self._show_chat
        self._chat_bar.setVisible(self._show_chat)
        if self._show_chat:
            self._chat_input.setFocus()
        else:
            self.setFocus()

    def _submit_chat(self) -> None:
        text = self._chat_input.text().strip()
        self._chat_input.clear()
        if text and self._on_user_text:
            self._on_user_text(text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        w, h = self.width(), self.height()
        self._preview_btn.setFixedSize(86, 28)
        self._debug_btn.setFixedSize(56, 28)
        self._chat_btn.setFixedSize(62, 28)

        self._preview_btn.move(w - 104, 18)
        self._debug_btn.move(w - 168, 18)
        self._chat_btn.move(w - 238, 18)
        self._preview_label.move(w - 242, 56)

        bar_w = min(560, w - 60)
        self._chat_bar.setGeometry(int((w - bar_w) / 2), h - 66, int(bar_w), 44)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.close()
        elif key == Qt.Key.Key_F11:
            if self.isFullScreen():
                self.showNormal()
            else:
                self.showFullScreen()
        elif key == Qt.Key.Key_C:
            self._toggle_preview()
        elif key == Qt.Key.Key_D:
            self._toggle_debug()
        elif key == Qt.Key.Key_T:
            self._toggle_chat()
        elif key == Qt.Key.Key_Space and self._on_interrupt:
            self._on_interrupt()
        elif key == Qt.Key.Key_S and self._on_toggle_sleep:
            self._on_toggle_sleep()
        elif Qt.Key.Key_1 <= key <= Qt.Key.Key_8 and self._on_preview_mood:
            idx = key - Qt.Key.Key_1
            if 0 <= idx < len(config.EMOTIONS):
                self._on_preview_mood(config.EMOTIONS[idx])
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        if self._on_exit:
            self._on_exit()
        super().closeEvent(event)

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = min(0.05, max(0.001, now - self._last_tick))
        self._last_tick = now

        # FPS counter
        self._frame_count += 1
        if now - self._fps_t0 >= 0.5:
            self._fps = self._frame_count / (now - self._fps_t0)
            self._frame_count = 0
            self._fps_t0 = now

        state = self._get_emotion_state()
        mood = state.get("mood", "calm")

        # Micro-saccades for lifelike eye presence
        if now >= self._next_saccade:
            self._saccade_x = random.uniform(-0.045, 0.045)
            self._saccade_y = random.uniform(-0.03, 0.03)
            self._next_saccade = now + random.uniform(1.1, 3.0)

        target_x, target_y = self._get_face_offset()
        k_gaze = 1.0 - pow(0.001, dt)
        self._eye_x += ((target_x + self._saccade_x) - self._eye_x) * k_gaze
        self._eye_y += ((target_y + self._saccade_y) - self._eye_y) * k_gaze

        # Natural blinking with occasional double-blinks
        if mood == "sleep":
            self._blink_amount = 1.0
            self._blink_phase = 0.0
        else:
            if self._blink_phase == 0.0 and now >= self._next_blink_time:
                self._blink_phase = 0.01
                self._double_blink_pending = random.random() < 0.16
            if self._blink_phase > 0.0:
                self._blink_phase += dt * 7.2
                self._blink_amount = math.sin(min(1.0, self._blink_phase) * math.pi)
                if self._blink_phase >= 1.0:
                    if self._double_blink_pending:
                        self._double_blink_pending = False
                        self._blink_phase = 0.01
                    else:
                        self._blink_phase = 0.0
                        self._blink_amount = 0.0
                        lo = float(state.get("blink_min", 2.5))
                        hi = float(state.get("blink_max", 5.5))
                        self._next_blink_time = now + random.uniform(lo, hi)
            else:
                self._blink_amount = 0.0

        # Smooth speaking amplitude envelope
        _, raw_amp = self._get_voice_state()
        self._smooth_amp += (raw_amp - self._smooth_amp) * min(1.0, dt * 18.0)
        self._wave_phase += dt * 13.5

        # Update ambient mood particles
        self._update_particles(now, dt, mood)

        # Optional corner webcam preview
        if self._show_preview:
            frame = self._get_latest_frame()
            if frame is not None:
                import cv2

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
                self._preview_label.setPixmap(
                    QPixmap.fromImage(qimg).scaled(
                        self._preview_label.width(),
                        self._preview_label.height(),
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )

        self.update()

    def _update_particles(self, now: float, dt: float, mood: str) -> None:
        w, h = float(self.width()), float(self.height())
        if now >= self._next_particle and len(self._particles) < 12:
            if mood == "loving":
                self._particles.append(
                    _Particle(
                        x=w * 0.5 + random.uniform(-w * 0.30, w * 0.30),
                        y=h * 0.54 + random.uniform(-20, 30),
                        vx=random.uniform(-12, 12),
                        vy=random.uniform(-42, -24),
                        max_life=random.uniform(1.8, 2.8),
                        size=random.uniform(9, 15),
                        kind="heart",
                    )
                )
                self._next_particle = now + random.uniform(0.45, 0.9)
            elif mood == "excited":
                self._particles.append(
                    _Particle(
                        x=w * 0.5 + random.uniform(-w * 0.34, w * 0.34),
                        y=h * 0.44 + random.uniform(-h * 0.20, h * 0.14),
                        vx=random.uniform(-16, 16),
                        vy=random.uniform(-26, -8),
                        max_life=random.uniform(0.9, 1.6),
                        size=random.uniform(5, 10),
                        kind="spark",
                    )
                )
                self._next_particle = now + random.uniform(0.18, 0.42)
            elif mood == "sleep":
                self._particles.append(
                    _Particle(
                        x=w * 0.5 + min(w * 0.24, 210) * 0.9,
                        y=h * 0.34,
                        vx=random.uniform(8, 18),
                        vy=random.uniform(-28, -18),
                        max_life=3.2,
                        size=random.uniform(14, 22),
                        kind="z",
                    )
                )
                self._next_particle = now + 1.35

        alive: list[_Particle] = []
        for p in self._particles:
            p.life += dt
            if p.life < p.max_life:
                p.x += p.vx * dt
                p.y += p.vy * dt
                alive.append(p)
        self._particles = alive

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor(config.GUI_BG_COLOR))

        state = self._get_emotion_state()
        mood = state.get("mood", "calm")
        eye_color = QColor(*state["color_rgb"])
        glow_color = QColor(*state["glow_rgb"])
        is_speaking, _ = self._get_voice_state()
        user_emotion = self._get_user_emotion()
        proximity = self._get_proximity()

        t = time.monotonic()
        breath = math.sin(t * 2.0 * math.pi * float(state.get("breath_hz", 0.25)))
        pulse = 0.5 + 0.5 * breath

        cx = w / 2.0
        cy = h * 0.44 + breath * (4.0 if mood == "sleep" else 6.0)
        if mood == "excited":
            cy -= abs(math.sin(t * 5.2)) * 9.0
        elif mood == "sad":
            cy += 16.0

        prox_scale = 1.0 + proximity * 0.08
        eye_spacing = min(w * 0.23, 215.0)
        base_w = min(w * 0.145, 134.0) * float(state["eye_scale_x"]) * prox_scale
        base_h = min(h * 0.25, 152.0) * float(state["eye_scale_y"]) * prox_scale

        gaze_dx = self._eye_x * (base_w * 0.30)
        gaze_dy = self._eye_y * (base_h * 0.24)

        # Ambient background vignette glow
        bg_glow = QRadialGradient(cx, cy, max(w, h) * 0.52)
        bg_c = QColor(glow_color)
        bg_c.setAlpha(14 if mood == "sleep" else int(24 + 14 * pulse))
        bg_glow.setColorAt(0.0, bg_c)
        bg_glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(bg_glow))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(0, 0, w, h)

        # Caring / comfort halo aura
        aura_a = float(state.get("aura_alpha", 0.0))
        if aura_a > 0.02:
            aura = QRadialGradient(cx, cy, eye_spacing * 1.95)
            ac = QColor(glow_color)
            ac.setAlpha(int((34 + 22 * pulse) * aura_a))
            aura.setColorAt(0.0, ac)
            aura.setColorAt(1.0, QColor(0, 0, 0, 0))
            painter.setBrush(QBrush(aura))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(QPointF(cx, cy), eye_spacing * 1.95, eye_spacing * 1.45)

        # Draw eyes with subtle head-tilt feel
        tilt = float(state.get("head_tilt_deg", 0.0))
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(tilt * 0.35 + self._eye_x * 2.5)
        painter.translate(-cx, -cy)

        for side in (-1, 1):
            ex = cx + side * eye_spacing + gaze_dx
            ey = cy + gaze_dy
            self._draw_eye(painter, ex, ey, base_w, base_h, side, mood, state, eye_color, glow_color, pulse, t)

        # Cheek blush (loving)
        blush_a = float(state.get("blush_alpha", 0.0))
        if blush_a > 0.02:
            bc = QColor("#FF6B9D")
            bc.setAlpha(int(68 * blush_a))
            painter.setBrush(QBrush(bc))
            painter.setPen(Qt.PenStyle.NoPen)
            for side in (-1, 1):
                bx = cx + side * (eye_spacing * 1.24) + gaze_dx * 0.5
                by = cy + base_h * 0.56 + gaze_dy * 0.5
                painter.drawEllipse(QPointF(bx, by), base_w * 0.44, base_h * 0.16)

        painter.restore()

        # Ambient particles
        self._draw_particles(painter, eye_color, glow_color)

        # Speaking mouth / waveform / thinking dots
        self._draw_mouth(
            painter,
            cx,
            h * 0.74,
            min(w * 0.34, 310.0),
            eye_color,
            glow_color,
            is_speaking,
            mood,
            float(state.get("mouth_curve", 8.0)),
            t,
        )

        # Optional caption line while speaking
        if self._caption_text and t < self._caption_until and not self._show_chat:
            fade = min(1.0, (self._caption_until - t) / 1.5)
            cap_color = QColor("#E2E8F0")
            cap_color.setAlpha(int(215 * fade))
            painter.setPen(QPen(cap_color))
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(
                QRectF(40, h - 68, w - 80, 40),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                self._caption_text,
            )

        # Top-left status pill
        self._draw_status_pill(painter, mood, user_emotion, eye_color)

        # Optional telemetry HUD (D key)
        if self._show_debug:
            self._draw_debug_hud(painter, state, eye_color)

    def _draw_eye(
        self,
        painter: QPainter,
        ex: float,
        ey: float,
        eye_w: float,
        eye_h: float,
        side: int,
        mood: str,
        state: dict,
        eye_color: QColor,
        glow_color: QColor,
        pulse: float,
        t: float,
    ) -> None:
        # Outer radial bloom
        glow = QRadialGradient(ex, ey, eye_w * 1.18)
        gc = QColor(glow_color)
        gc.setAlpha(38 if mood == "sleep" else int(82 + 28 * pulse))
        glow.setColorAt(0.0, gc)
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(glow))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(ex, ey), eye_w * 1.18, max(eye_w * 0.6, eye_h * 1.05))

        # Closed curved sleeping / blinking eyes
        if mood == "sleep" or self._blink_amount > 0.86:
            pen = QPen(eye_color, 6.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            curve_y = max(eye_w * 0.16, 18.0)
            path.moveTo(ex - eye_w * 0.48, ey)
            path.quadTo(ex, ey + curve_y, ex + eye_w * 0.48, ey)
            painter.drawPath(path)
            return

        cur_h = max(10.0, eye_h * (1.0 - self._blink_amount * 0.92))
        rect = QRectF(ex - eye_w / 2.0, ey - cur_h / 2.0, eye_w, cur_h)

        # Eye body gradient
        grad = QRadialGradient(ex - eye_w * 0.15, ey - cur_h * 0.18, max(eye_w, cur_h) * 0.9)
        bright = eye_color.lighter(122)
        grad.setColorAt(0.0, bright)
        grad.setColorAt(1.0, eye_color)
        painter.setBrush(QBrush(grad))
        painter.setPen(Qt.PenStyle.NoPen)
        radius = min(eye_w * 0.38, cur_h * 0.48)
        painter.drawRoundedRect(rect, radius, radius)

        # Dual glossy catchlights for alive depth
        if cur_h > 36.0:
            cl_x = ex - eye_w * 0.18 + self._eye_x * 6.0
            cl_y = ey - cur_h * 0.22 + self._eye_y * 5.0
            p_scale = float(state.get("pupil_scale", 1.0))
            painter.setBrush(QBrush(QColor(255, 255, 255, 195 if mood == "excited" else 145)))
            painter.drawEllipse(QPointF(cl_x, cl_y), eye_w * 0.12 * p_scale, eye_w * 0.12 * p_scale)
            painter.setBrush(QBrush(QColor(255, 255, 255, 100)))
            painter.drawEllipse(QPointF(cl_x + eye_w * 0.28, cl_y + cur_h * 0.34), eye_w * 0.055, eye_w * 0.055)

        # Helping focus ring + micro corner ticks
        ring_a = float(state.get("ring_alpha", 0.0))
        if ring_a > 0.04:
            rc = QColor(glow_color)
            rc.setAlpha(int((155 + 65 * math.sin(t * 4.0)) * ring_a))
            painter.setPen(QPen(rc, 2.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect.adjusted(-8, -8, 8, 8), radius + 6, radius + 6)

        # Morphing eyelids (sad droop / loving happy smile curve)
        bg = QColor(config.GUI_BG_COLOR)
        painter.setBrush(QBrush(bg))
        painter.setPen(Qt.PenStyle.NoPen)

        sad_amt = float(state.get("sad_lid", 0.0))
        if sad_amt > 0.03:
            lid = QPainterPath()
            lid.moveTo(rect.left() - 6, rect.top() - 6)
            lid.lineTo(rect.right() + 6, rect.top() - 6)
            drop_low = cur_h * (0.48 * sad_amt)
            drop_high = cur_h * (0.14 * sad_amt)
            if side == -1:
                lid.lineTo(rect.right() + 6, rect.top() + drop_high)
                lid.lineTo(rect.left() - 6, rect.top() + drop_low)
            else:
                lid.lineTo(rect.right() + 6, rect.top() + drop_low)
                lid.lineTo(rect.left() - 6, rect.top() + drop_high)
            lid.closeSubpath()
            painter.drawPath(lid)

        love_amt = float(state.get("love_curve", 0.0))
        if love_amt > 0.03:
            cheek = QPainterPath()
            cheek.moveTo(rect.left() - 6, rect.bottom() + 6)
            cheek.lineTo(rect.right() + 6, rect.bottom() + 6)
            edge_y = rect.bottom() - cur_h * (0.16 * love_amt)
            peak_y = rect.bottom() - cur_h * (0.42 * love_amt)
            cheek.lineTo(rect.right() + 6, edge_y)
            cheek.quadTo(ex, peak_y, rect.left() - 6, edge_y)
            cheek.closeSubpath()
            painter.drawPath(cheek)

    def _draw_particles(self, painter: QPainter, eye_color: QColor, glow_color: QColor) -> None:
        for p in self._particles:
            progress = p.life / p.max_life
            alpha = int(200 * math.sin(progress * math.pi))
            if alpha <= 2:
                continue
            if p.kind == "heart":
                c = QColor("#FF8FB3")
                c.setAlpha(alpha)
                painter.setBrush(QBrush(c))
                painter.setPen(Qt.PenStyle.NoPen)
                s = p.size
                path = QPainterPath()
                path.moveTo(p.x, p.y + s * 0.35)
                path.cubicTo(p.x - s, p.y - s * 0.35, p.x - s * 0.5, p.y - s, p.x, p.y - s * 0.35)
                path.cubicTo(p.x + s * 0.5, p.y - s, p.x + s, p.y - s * 0.35, p.x, p.y + s * 0.35)
                painter.drawPath(path)
            elif p.kind == "spark":
                c = QColor(glow_color if int(p.size) % 2 == 0 else eye_color)
                c.setAlpha(alpha)
                painter.setBrush(QBrush(c))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(p.x, p.y), p.size * 0.45, p.size * 0.45)
            elif p.kind == "z":
                c = QColor("#94A3B8")
                c.setAlpha(alpha)
                painter.setPen(QPen(c))
                painter.setFont(QFont("Segoe UI", int(p.size), QFont.Weight.DemiBold))
                painter.drawText(QPointF(p.x, p.y), "z")

    def _draw_mouth(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        width: float,
        color: QColor,
        glow_color: QColor,
        is_speaking: bool,
        mood: str,
        curve: float,
        t: float,
    ) -> None:
        if mood == "sleep":
            c = QColor(color)
            c.setAlpha(115)
            painter.setPen(QPen(c, 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(cx - width * 0.22, cy), QPointF(cx + width * 0.22, cy))
            return

        if is_speaking:
            bars = 21
            step = width / (bars - 1)
            amp_px = max(7.0, self._smooth_amp * 42.0)
            for i in range(bars):
                x = cx - width / 2.0 + i * step
                env = math.sin((i / (bars - 1)) * math.pi)
                mod = abs(math.sin(self._wave_phase + i * 0.52)) * 0.72 + 0.28 * abs(
                    math.cos(self._wave_phase * 0.7 - i * 0.35)
                )
                h_bar = max(3.5, mod * amp_px * env)
                bar_c = QColor(color if i % 2 == 0 else glow_color)
                bar_c.setAlpha(235)
                painter.setPen(QPen(bar_c, 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                painter.drawLine(QPointF(x, cy - h_bar), QPointF(x, cy + h_bar))
            return

        if self._mic_status == "Thinking...":
            painter.setPen(Qt.PenStyle.NoPen)
            for i in range(-1, 2):
                jump = math.sin(t * 7.5 - i * 0.8) * 6.0
                c = QColor(glow_color)
                c.setAlpha(185 + int(55 * math.sin(t * 7.5 - i * 0.8)))
                painter.setBrush(QBrush(c))
                painter.drawEllipse(QPointF(cx + i * 24, cy + jump), 5.5, 5.5)
            return

        pen = QPen(color, 4.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.moveTo(cx - width * 0.30, cy)
        path.quadTo(cx, cy + curve, cx + width * 0.30, cy)
        painter.drawPath(path)

    def _draw_status_pill(
        self,
        painter: QPainter,
        mood: str,
        user_emotion: str,
        accent: QColor,
    ) -> None:
        hw = self._get_hw_status()
        llm = self._get_llm_status()

        pill_rect = QRectF(18, 18, 460, 34)
        painter.setBrush(QBrush(QColor(15, 23, 42, 195)))
        painter.setPen(QPen(QColor(148, 163, 184, 72), 1.0))
        painter.drawRoundedRect(pill_rect, 17, 17)

        # Mood indicator dot
        painter.setBrush(QBrush(accent))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(36, 35), 5.5, 5.5)

        painter.setPen(QPen(QColor("#E2E8F0")))
        painter.setFont(QFont("Segoe UI", 10))
        status_txt = "Sleeping" if mood == "sleep" else self._mic_status
        label = f"{mood.capitalize()}   |   You: {user_emotion}   |   {status_txt}"
        painter.drawText(
            pill_rect.adjusted(30, 0, -110, 0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label,
        )

        # Compact LLM & ESP32 health badges
        llm_ok = bool(llm.get("reachable") and llm.get("model_ready"))
        hw_ok = bool(hw.get("connected"))
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        painter.setBrush(QBrush(QColor("#22C55E" if llm_ok else "#F59E0B")))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(382, 35), 4, 4)
        painter.setPen(QPen(QColor("#94A3B8")))
        painter.drawText(QRectF(390, 18, 36, 34), Qt.AlignmentFlag.AlignVCenter, "LLM")

        painter.setBrush(QBrush(QColor("#22C55E" if hw_ok else "#64748B")))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(428, 35), 4, 4)
        painter.setPen(QPen(QColor("#94A3B8")))
        painter.drawText(QRectF(436, 18, 40, 34), Qt.AlignmentFlag.AlignVCenter, "HW")

    def _draw_debug_hud(self, painter: QPainter, state: dict, accent: QColor) -> None:
        hw = self._get_hw_status()
        llm = self._get_llm_status()
        panel = QRectF(18, 62, 260, 152)
        painter.setBrush(QBrush(QColor(15, 23, 42, 205)))
        painter.setPen(QPen(QColor(148, 163, 184, 72), 1.0))
        painter.drawRoundedRect(panel, 12, 12)

        painter.setFont(QFont("Consolas", 9))
        painter.setPen(QPen(QColor("#CBD5E1")))
        x = 30
        y = 84

        def draw_bar(label: str, val: float, norm: float, bar_color: QColor, row_y: float) -> None:
            painter.setPen(QPen(QColor("#94A3B8")))
            painter.drawText(QPointF(x, row_y), f"{label:<8} {val:+.2f}")
            painter.setBrush(QBrush(QColor(51, 65, 85, 180)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(QRectF(x + 115, row_y - 9, 120, 8), 4, 4)
            painter.setBrush(QBrush(bar_color))
            painter.drawRoundedRect(QRectF(x + 115, row_y - 9, 120 * max(0.03, min(1.0, norm)), 8), 4, 4)

        v = float(state.get("valence", 0.0))
        a = float(state.get("arousal", 0.0))
        wm = float(state.get("warmth", 0.0))
        draw_bar("Valence", v, (v + 1.0) / 2.0, accent, y)
        draw_bar("Arousal", a, (a + 1.0) / 2.0, QColor("#FACC15"), y + 22)
        draw_bar("Warmth", wm, wm, QColor("#FF6B9D"), y + 44)

        painter.setPen(QPen(QColor("#94A3B8")))
        painter.drawText(QPointF(x, y + 70), f"Speed: {state.get('voice_speed', 1.0):.2f}x  FPS: {self._fps:.0f}")
        painter.drawText(QPointF(x, y + 90), f"ESP32: {hw.get('port') or 'offline'}")
        painter.drawText(
            QPointF(x, y + 110),
            f"Ollama: {'OK' if llm.get('model_ready') else ('no model' if llm.get('reachable') else 'offline')}",
        )
        painter.drawText(QPointF(x, y + 126), "Keys: 1-8 mood | T chat | C cam | S sleep")
