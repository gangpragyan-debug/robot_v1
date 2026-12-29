"""Advanced webcam face tracking and CPU-only emotion detection.

Features:
- Adaptive velocity-aware smoothing (steady when still, snappy when moving)
- Autonomous idle glances when no face is visible for > FACE_ATTENTION_TIMEOUT_SEC
- Face proximity estimation (0..1) from bounding-box area
- CPU-only DeepFace (detector_backend="opencv") so 6 GB RTX 3050 stays free for Ollama
- Confidence-weighted emotion reporting + frame brightness guard
- Atomic JPEG snapshot writes (safe concurrent read by Ollama)
- Optional annotated preview frame with subtle gaze reticle
"""

from __future__ import annotations

import math
import os
import random
import threading
import time
from typing import Callable

import cv2

import config


class FaceTracker:
    """Tracks user face position (-1..1), proximity, and visible facial emotion."""

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        on_emotion_update: Callable[..., None] | None = None,
    ) -> None:
        self._camera_index = camera_index
        self._on_emotion_update = on_emotion_update

        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None

        self._face_x: float = 0.0
        self._face_y: float = 0.0
        self._proximity: float = 0.0
        self._has_face: bool = False
        self._camera_ok: bool = False
        self._last_face_time: float = 0.0
        self._last_box: tuple[int, int, int, int] | None = None

        self._user_emotion: str = "neutral"
        self._emotion_confidence: float = 0.0
        self._emotion_scores: dict[str, float] = {}

        # Idle autonomous glance targets
        self._idle_x = 0.0
        self._idle_y = 0.0
        self._next_idle_glance = time.monotonic() + 2.5

        self._latest_frame = None
        self._latest_frame_path: str = config.LATEST_FRAME_PATH

        self._deepface = None
        self._deepface_checked = False
        self._haar_front = None
        self._haar_profile = None

    def _init_detectors(self) -> None:
        front_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        prof_path = cv2.data.haarcascades + "haarcascade_profileface.xml"
        if os.path.exists(front_path):
            self._haar_front = cv2.CascadeClassifier(front_path)
        else:
            print("[Face] Frontal Haar cascade not found.")
        if os.path.exists(prof_path):
            self._haar_profile = cv2.CascadeClassifier(prof_path)

        if not self._deepface_checked:
            self._deepface_checked = True
            try:
                # Keep TensorFlow/DeepFace strictly on CPU so Ollama keeps full 6 GB VRAM
                os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
                os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
                from deepface import DeepFace  # type: ignore

                self._deepface = DeepFace
                print("[Face] DeepFace loaded (CPU mode, opencv backend).")
            except Exception as exc:
                self._deepface = None
                print(f"[Face] DeepFace unavailable ({exc}); using Haar face-only fallback.")

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, name="FaceTracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _open_camera(self):
        cap = cv2.VideoCapture(self._camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self._camera_index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        return None

    def _run_loop(self) -> None:
        self._init_detectors()
        cap = None
        last_emotion_time = 0.0
        frame_interval = 1.0 / max(1, config.FACE_TRACK_FPS)

        try:
            while self._running:
                if cap is None:
                    cap = self._open_camera()
                    if cap is None:
                        with self._lock:
                            self._camera_ok = False
                            self._has_face = False
                        print(f"[Face] No webcam on index {self._camera_index}; retrying in {config.CAMERA_RETRY_SEC:.0f}s.")
                        self._update_idle_glance()
                        time.sleep(config.CAMERA_RETRY_SEC)
                        continue
                    with self._lock:
                        self._camera_ok = True
                    print("[Face] Webcam started (640x480).")

                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    with self._lock:
                        self._camera_ok = False
                    time.sleep(0.25)
                    continue

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                faces = ()
                if self._haar_front is not None:
                    faces = self._haar_front.detectMultiScale(
                        gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
                    )
                if len(faces) == 0 and self._haar_profile is not None:
                    faces = self._haar_profile.detectMultiScale(
                        gray, scaleFactor=1.2, minNeighbors=4, minSize=(60, 60)
                    )

                now = time.monotonic()
                if len(faces) > 0:
                    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                    cx = fx + fw / 2.0
                    cy = fy + fh / 2.0
                    norm_x = max(-1.0, min(1.0, (cx / w) * 2.0 - 1.0))
                    norm_y = max(-1.0, min(1.0, (cy / h) * 2.0 - 1.0))
                    area_ratio = (fw * fh) / float(w * h)
                    prox = max(0.0, min(1.0, area_ratio * 4.2))

                    with self._lock:
                        # Adaptive alpha: smooth small jitter, track big movements quickly
                        dist = math.hypot(norm_x - self._face_x, norm_y - self._face_y)
                        alpha = max(0.18, min(0.55, 0.18 + dist * 0.6))
                        self._face_x += (norm_x - self._face_x) * alpha
                        self._face_y += (norm_y - self._face_y) * alpha
                        self._proximity = self._proximity * 0.8 + prox * 0.2
                        self._has_face = True
                        self._last_face_time = now
                        self._last_box = (int(fx), int(fy), int(fw), int(fh))
                else:
                    with self._lock:
                        self._last_box = None
                        if now - self._last_face_time > config.FACE_ATTENTION_TIMEOUT_SEC:
                            self._has_face = False
                    self._update_idle_glance()

                # Clean preview copy
                with self._lock:
                    self._latest_frame = frame.copy()

                # Periodic emotion detection on CPU
                if now - last_emotion_time >= config.EMOTION_DETECT_INTERVAL_SEC:
                    last_emotion_time = now
                    mean_luma = float(gray.mean())
                    if mean_luma > 18.0:  # Ignore pitch-black frames
                        self._save_frame_atomic(frame)
                        if self._deepface is not None and self._has_face:
                            self._analyze_emotion(frame)

                elapsed = time.monotonic() - t0
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)
        finally:
            if cap is not None:
                cap.release()
            print("[Face] Webcam stopped.")

    def _update_idle_glance(self) -> None:
        now = time.monotonic()
        if now >= self._next_idle_glance:
            self._idle_x = random.uniform(-0.35, 0.35)
            self._idle_y = random.uniform(-0.18, 0.18)
            self._next_idle_glance = now + random.uniform(2.2, 4.8)
        with self._lock:
            if not self._has_face:
                self._face_x += (self._idle_x - self._face_x) * 0.04
                self._face_y += (self._idle_y - self._face_y) * 0.04
                self._proximity *= 0.96

    def _save_frame_atomic(self, frame) -> None:
        tmp_path = self._latest_frame_path + ".tmp.jpg"
        try:
            cv2.imwrite(tmp_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            os.replace(tmp_path, self._latest_frame_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass

    def _analyze_emotion(self, frame) -> None:
        try:
            # Downscale slightly for fast CPU inference
            small = cv2.resize(frame, (320, 240))
            res = self._deepface.analyze(
                small,
                actions=["emotion"],
                detector_backend="opencv",
                enforce_detection=False,
                silent=True,
            )
            if isinstance(res, list) and res:
                res = res[0]
            dom = str(res.get("dominant_emotion", "neutral")).lower()
            scores = res.get("emotion", {}) or {}
            conf = float(scores.get(dom, 50.0)) / 100.0
            with self._lock:
                self._user_emotion = dom
                self._emotion_confidence = max(0.0, min(1.0, conf))
                self._emotion_scores = {str(k).lower(): float(v) for k, v in scores.items()}
            if self._on_emotion_update:
                try:
                    self._on_emotion_update(dom, conf)
                except TypeError:
                    self._on_emotion_update(dom)
        except Exception:
            pass

    def get_face_offset(self) -> tuple[float, float]:
        with self._lock:
            return self._face_x, self._face_y

    def get_proximity(self) -> float:
        with self._lock:
            return self._proximity

    def has_face(self) -> bool:
        with self._lock:
            return self._has_face

    def is_camera_ok(self) -> bool:
        with self._lock:
            return self._camera_ok

    def get_user_emotion(self) -> str:
        with self._lock:
            return self._user_emotion

    def get_emotion_details(self) -> tuple[str, float, dict[str, float]]:
        with self._lock:
            return self._user_emotion, self._emotion_confidence, dict(self._emotion_scores)

    def get_latest_frame_path(self) -> str:
        return self._latest_frame_path

    def get_latest_frame(self, annotate: bool = True):
        with self._lock:
            if self._latest_frame is None:
                return None
            frame = self._latest_frame.copy()
            box = self._last_box
            emo = self._user_emotion
            conf = self._emotion_confidence

        if annotate and box is not None:
            fx, fy, fw, fh = box
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (56, 217, 169), 2)
            label = f"{emo} {int(conf * 100)}%" if conf > 0 else emo
            cv2.putText(
                frame,
                label,
                (fx, max(20, fy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (56, 217, 169),
                2,
                cv2.LINE_AA,
            )
        return frame
