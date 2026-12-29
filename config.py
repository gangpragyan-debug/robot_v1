"""Central configuration for robot_v1."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = str(DATA_DIR / "robot_memory.db")
USER_PROFILE_PATH = str(DATA_DIR / "user_profile.txt")
LATEST_FRAME_PATH = str(DATA_DIR / "latest_frame.jpg")

# ---------------------------------------------------------------------------
# Serial / ESP32 settings
# ---------------------------------------------------------------------------
# "AUTO" scans USB-to-UART chips (CP210x/CH340/CH9102/FTDI/Espressif) and skips
# Bluetooth virtual serial links (e.g., Windows BTHENUM COM3-COM6).
# Override explicitly with env var ROBOT_SERIAL_PORT=COM7 if desired.
SERIAL_PORT = os.environ.get("ROBOT_SERIAL_PORT", "AUTO")
BAUD_RATE = 115200
SERIAL_TIMEOUT = 0.25
SERIAL_RECONNECT_SEC = 3.0
IGNORE_BLUETOOTH_PORTS = True
ESP32_SEND_SERVO_GAZE = os.environ.get("ROBOT_SEND_SERVO", "0") == "1"

# ---------------------------------------------------------------------------
# Ollama settings (tuned for RTX 3050 6 GB VRAM)
# ---------------------------------------------------------------------------
OLLAMA_MODEL = os.environ.get("ROBOT_OLLAMA_MODEL", "qwen3.5:4b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_NUM_CTX = 4096  # Fits 14 PC tools + memory comfortably in RTX 3050 6 GB VRAM
OLLAMA_NUM_PREDICT = 110
OLLAMA_TEMPERATURE = 0.72
OLLAMA_ENABLE_THINKING = False  # Faster spoken responses on qwen3.5:4b
OLLAMA_TIMEOUT_SEC = 120.0
# Off by default for fast low-latency replies on RTX 3050 (DeepFace emotion text is always sent).
# Set $env:ROBOT_SEND_IMAGE="1" to attach the latest webcam JPEG to every Ollama turn.
OLLAMA_SEND_IMAGE = os.environ.get("ROBOT_SEND_IMAGE", "0") == "1"

# ---------------------------------------------------------------------------
# Full PC tool access settings (attached to qwen3.5:4b via Ollama tools)
# ---------------------------------------------------------------------------
PC_TOOLS_ENABLED = os.environ.get("ROBOT_PC_TOOLS", "1") == "1"
PC_TOOLS_CONFIRM_DESTRUCTIVE = os.environ.get("ROBOT_CONFIRM_DESTRUCTIVE", "1") == "1"
PC_TOOLS_MAX_STEPS = 4

# ---------------------------------------------------------------------------
# Speech recognition (STT) settings (English-only)
# ---------------------------------------------------------------------------
STT_LANGUAGE = os.environ.get("ROBOT_STT_LANG", "en-IN")
STT_PAUSE_THRESHOLD = 0.55
STT_PHRASE_TIME_LIMIT = 8.0
STT_TIMEOUT = 2.5
STT_MAX_ENERGY_THRESHOLD = 950.0  # Keep mic sensitive even if calibrated in noise

# ---------------------------------------------------------------------------
# Kokoro TTS settings
# ---------------------------------------------------------------------------
KOKORO_LANG_CODE = "a"
KOKORO_VOICE = os.environ.get("ROBOT_KOKORO_VOICE", "af_heart")
KOKORO_SAMPLE_RATE = 24000
ECHO_GUARD_SEC = 0.35  # Brief pause after TTS ends so mic doesn't hear echo

# ---------------------------------------------------------------------------
# Vision / Face tracking settings
# ---------------------------------------------------------------------------
CAMERA_INDEX = int(os.environ.get("ROBOT_CAMERA_INDEX", "0"))
EMOTION_DETECT_INTERVAL_SEC = 1.5
FACE_TRACK_FPS = 24
FACE_ATTENTION_TIMEOUT_SEC = 3.2
CAMERA_RETRY_SEC = 4.0

# ---------------------------------------------------------------------------
# Affective engine settings
# ---------------------------------------------------------------------------
MOOD_IDLE_DRIFT_SEC = 90.0  # Drift gently toward calm after long silence
EMOTION_HISTORY_WINDOW = 4  # Smoothing window for DeepFace outputs

# ---------------------------------------------------------------------------
# GUI settings
# ---------------------------------------------------------------------------
GUI_FPS = 60
GUI_TITLE = "Robot V1 — Companion"
GUI_BG_COLOR = "#06080D"
GUI_START_FULLSCREEN = os.environ.get("ROBOT_FULLSCREEN", "0") == "1"

# ---------------------------------------------------------------------------
# Unified 8-emotion specification
# ---------------------------------------------------------------------------
EMOTIONS = (
    "loving",
    "caring",
    "helping",
    "excited",
    "calm",
    "sad",
    "comfort",
    "sleep",
)

EMOTION_SPECS = {
    "loving": {
        "color": "#FF6B9D",
        "glow": "#FF9EC4",
        "secondary": "#FFD6E7",
        "voice_speed": 0.94,
        "valence": 0.85,
        "arousal": 0.35,
        "warmth": 0.96,
        "eye_scale_x": 1.04,
        "eye_scale_y": 0.96,
        "pupil_scale": 1.08,
        "blink_min": 2.6,
        "blink_max": 5.0,
        "breath_hz": 0.32,
        "head_tilt_deg": 4.0,
        "mouth_curve": 20.0,
        "tone": "Respond with warm affection, gentle tenderness, and heartfelt appreciation.",
        "keywords": ("love", "miss you", "adore", "sweet", "heart", "grateful", "thank you so much"),
    },
    "caring": {
        "color": "#38D9A9",
        "glow": "#FFA94D",
        "secondary": "#99F6E4",
        "voice_speed": 0.95,
        "valence": 0.65,
        "arousal": 0.15,
        "warmth": 0.92,
        "eye_scale_x": 1.02,
        "eye_scale_y": 0.98,
        "pupil_scale": 1.04,
        "blink_min": 2.8,
        "blink_max": 5.4,
        "breath_hz": 0.28,
        "head_tilt_deg": -5.0,
        "mouth_curve": 15.0,
        "tone": "Respond with gentle empathy, attentiveness, and reassuring warmth.",
        "keywords": ("how are you", "tired", "stressed", "worried", "rough day", "take care"),
    },
    "helping": {
        "color": "#22D3EE",
        "glow": "#6EE7B7",
        "secondary": "#CFFAFE",
        "voice_speed": 1.04,
        "valence": 0.60,
        "arousal": 0.45,
        "warmth": 0.70,
        "eye_scale_x": 1.00,
        "eye_scale_y": 1.03,
        "pupil_scale": 0.96,
        "blink_min": 2.2,
        "blink_max": 4.5,
        "breath_hz": 0.40,
        "head_tilt_deg": 0.0,
        "mouth_curve": 10.0,
        "tone": "Respond with focused clarity, upbeat helpfulness, and practical support.",
        "keywords": ("help", "fix", "how do", "explain", "build", "code", "what is", "can you"),
    },
    "excited": {
        "color": "#FACC15",
        "glow": "#22D3EE",
        "secondary": "#FEF08A",
        "voice_speed": 1.12,
        "valence": 0.92,
        "arousal": 0.88,
        "warmth": 0.78,
        "eye_scale_x": 1.08,
        "eye_scale_y": 1.14,
        "pupil_scale": 1.12,
        "blink_min": 1.2,
        "blink_max": 2.8,
        "breath_hz": 0.65,
        "head_tilt_deg": 2.0,
        "mouth_curve": 24.0,
        "tone": "Respond with bright enthusiasm, playful energy, and genuine excitement.",
        "keywords": ("awesome", "yay", "amazing", "excited", "won", "great news", "finally", "woohoo"),
    },
    "calm": {
        "color": "#60A5FA",
        "glow": "#93C5FD",
        "secondary": "#DBEAFE",
        "voice_speed": 1.00,
        "valence": 0.35,
        "arousal": -0.20,
        "warmth": 0.60,
        "eye_scale_x": 1.00,
        "eye_scale_y": 1.00,
        "pupil_scale": 1.00,
        "blink_min": 3.0,
        "blink_max": 6.0,
        "breath_hz": 0.25,
        "head_tilt_deg": 0.0,
        "mouth_curve": 8.0,
        "tone": "Respond in a relaxed, grounded, peaceful, and natural conversational tone.",
        "keywords": ("okay", "relax", "chill", "quiet", "peaceful", "just talking"),
    },
    "sad": {
        "color": "#6366F1",
        "glow": "#818CF8",
        "secondary": "#C7D2FE",
        "voice_speed": 0.88,
        "valence": -0.60,
        "arousal": -0.45,
        "warmth": 0.68,
        "eye_scale_x": 0.96,
        "eye_scale_y": 0.84,
        "pupil_scale": 0.95,
        "blink_min": 3.6,
        "blink_max": 7.0,
        "breath_hz": 0.18,
        "head_tilt_deg": -3.0,
        "mouth_curve": -16.0,
        "tone": "Respond softly with quiet understanding and gentle emotional presence.",
        "keywords": ("sad", "sorry", "alone", "hurt", "cry", "depressed", "bad news"),
    },
    "comfort": {
        "color": "#FDBA74",
        "glow": "#FDE68A",
        "secondary": "#FFEDD5",
        "voice_speed": 0.90,
        "valence": 0.42,
        "arousal": -0.35,
        "warmth": 0.94,
        "eye_scale_x": 1.02,
        "eye_scale_y": 0.94,
        "pupil_scale": 1.05,
        "blink_min": 3.2,
        "blink_max": 6.2,
        "breath_hz": 0.20,
        "head_tilt_deg": -4.0,
        "mouth_curve": 12.0,
        "tone": "Respond slowly and soothingly to comfort and steady the user.",
        "keywords": ("scared", "anxious", "nervous", "overwhelmed", "panic", "comfort me"),
    },
    "sleep": {
        "color": "#334155",
        "glow": "#475569",
        "secondary": "#64748B",
        "voice_speed": 0.88,
        "valence": 0.10,
        "arousal": -0.90,
        "warmth": 0.50,
        "eye_scale_x": 1.00,
        "eye_scale_y": 0.20,
        "pupil_scale": 0.85,
        "blink_min": 6.0,
        "blink_max": 9.0,
        "breath_hz": 0.14,
        "head_tilt_deg": 0.0,
        "mouth_curve": 0.0,
        "tone": "Respond very softly and briefly as you drift into sleep mode.",
        "keywords": ("sleep", "goodnight", "good night", "nap", "bedtime"),
    },
}

# Commands recognized directly for fast local handling
SLEEP_PHRASES = ("go to sleep", "sleep now", "sleep mode", "sleep", "goodnight", "good night")
WAKE_PHRASES = ("wake up", "hey robot", "hello robot", "are you awake", "morning")
