# Robot V1

A modular, laptop-powered humanoid companion robot running locally on Windows with a **60 FPS PyQt6 animated face**, **real-time OpenCV + DeepFace eye tracking**, **offline Kokoro TTS**, **local Ollama LLM with Windows PC tool-calling**, **SQLite episodic memory**, and an **ESP32 DevKit V1** physical mood controller.

> Engineered for low VRAM usage on an **NVIDIA RTX 3050 (6 GB)**, with CPU-only fallback presets for **Intel UHD** laptops.

---

## Architecture

```mermaid
flowchart LR
    Webcam["Webcam (640x480)"] --> Face["face_tracker.py<br/>OpenCV + DeepFace (CPU)"]
    Mic["Microphone (en-IN)"] --> Ears["ears.py<br/>SpeechRecognition"]

    Face -- "gaze (x,y), proximity,<br/>user emotion" --> Emotion["emotion_engine.py<br/>V-A-W Spring-Damper"]
    Face -- "gaze (x,y)" --> GUI["robot_gui.py<br/>60 FPS PyQt6 OLED Face"]
    Ears -- "speech text" --> Main["main.py<br/>Orchestrator & Qt Signals"]

    Main --> Brain["brain.py<br/>Ollama qwen3.5:4b<br/>+ Streaming"]
    Brain <--> Tools["pc_tools.py<br/>14 Windows PC Tools"]
    Brain <--> Mem["memory.py<br/>WAL SQLite + Facts"]
    Brain -- "mood, V, A, W" --> Emotion
    Brain -- "sentences" --> Voice["voice.py<br/>Kokoro af_heart (24 kHz)"]

    Emotion -- "interpolated RGB,<br/>morph, speed" --> GUI
    Emotion -- "voice_speed" --> Voice
    Voice -- "is_speaking,<br/>amplitude" --> GUI
    Emotion -- "MOOD:<m> v a w" --> ESP["esp32_bridge.py<br/>USB Serial (115200)"]
    Voice -- "SPEAK:<0..100>" --> ESP
    ESP <--> MCU["esp32_body.ino<br/>ESP32 DevKit V1 (GPIO 2)"]
```

---

## Key Features

- **Unified 8-Emotion Affective Engine** — Continuous **Valence** (`-1.0` to `+1.0`), **Arousal** (`-1.0` to `+1.0`), and **Warmth** (`0.0` to `1.0`) fused from facial emotion and conversational intent using critically-damped spring-damper interpolation, smooth RGB color morphing, idle drift back to `calm`, and SQLite persistence.
- **60 FPS Expressive OLED Face (`PyQt6`)** — Eye gaze tracking, proximity scaling, micro-saccades, natural random/double blinking, dual catchlights, ambient mood particles (hearts, sparkles, `z`), audio-reactive mouth waveform, thinking dots, optional corner webcam preview (`C`), slide-up text chat bar (`T`), and live telemetry HUD (`D`).
- **Local LLM + Windows PC Control (`Ollama`)** — Attached to **14 native tool-calling functions** (`open_app`, `open_url`, `web_search`, `list_files`, `read_file`, `write_file`, `search_files`, `run_powershell`, `media_control`, `get_clipboard`, `set_clipboard`, `take_screenshot`, `get_system_status`, `get_current_time`). Destructive commands require explicit `"yes"` confirmation.
- **Offline Human-Like Speech (`Kokoro af_heart`)** — Async sentence playback queue, instant barge-in interrupt (`Space`), PyTorch `2.16` compatibility shim built in, and silent mouth-wave fallback if audio dependencies are unavailable.
- **Low-Latency Voice Pipeline** — Freshness-first speech queue (prevents backlog lag), echo-guard cooldown after TTS playback, and `en-IN` speech recognition with capped energy threshold.
- **Persistent Episodic + Semantic Memory (`SQLite WAL`)** — Stores conversations, extracted user facts (name/preferences), affective transitions, and latency stats; consolidates daily summaries into `data/user_profile.txt` on sleep/shutdown.
- **ESP32 DevKit V1 Hardware Bridge** — Auto-detects USB-to-UART chips (`CP210x`, `CH340`, `CH9102`, `FTDI`, `Espressif USB`), **automatically skips Windows Bluetooth virtual COM ports**, supports hot-plug reconnect, bidirectional `READY`/`ACK`/`PONG`/`EVENT:TOUCH` protocol, and ready hooks for servos, RGB ring, and I2C OLED.

---

## Unified Emotion Set

| # | Mood | Eye Visuals | Voice Speed | ESP32 LED Pattern (GPIO 2) |
|---|---|---|---|---|
| `1` | `loving` | Warm pink/coral upturned crescent eyes, blush, floating hearts | `0.94x` | Soft double-heartbeat (lub-dub) |
| `2` | `caring` | Soft teal/amber halo aura, gentle tilt, steady glow | `0.95x` | Slow warm sine breathing |
| `3` | `helping` | Crisp cyan/mint focused eyes, animated highlight ring | `1.04x` | Crisp double-blip + steady glow |
| `4` | `excited` | Wide bright gold/cyan eyes, sparkles, energetic bounce | `1.12x` | Fast bright sparkle pulse |
| `5` | `calm` | Soft sky-blue relaxed eyes, slow gentle float | `1.00x` | Gentle tranquil fade |
| `6` | `sad` | Muted indigo lowered eyes, drooped slanted lids | `0.88x` | Low steady moody glow |
| `7` | `comfort` | Warm golden-peach soft eyes, reassuring amber aura | `0.90x` | Steady soft-medium glow |
| `8` | `sleep` | Dimmed curved closed lids, drifting `z` particles | `0.88x` | Off (`0`) |

---

## Project Structure

```text
robot_v1/
├── main.py              # Entry point: PyQt6 main loop + daemon worker threads
├── config.py            # Central settings, emotion profiles, env-var overrides
├── emotion_engine.py    # V-A-W spring-damper affective fusion & RGB/shape morphing
├── face_tracker.py      # Background OpenCV Haar + CPU DeepFace tracker
├── robot_gui.py         # 60 FPS QPainter animated robot face, chat bar & HUD
├── ears.py              # Background SpeechRecognition + PyAudio listener
├── voice.py             # Offline Kokoro TTS (af_heart) + mouth amplitude envelope
├── brain.py             # Local Ollama client with streaming & PC tool-calling
├── pc_tools.py          # 14 Windows automation tools + destructive-action guard
├── memory.py            # WAL-mode SQLite episodic memory & fact extraction
├── esp32_bridge.py      # Thread-safe pyserial auto-detect & reconnect wrapper
├── requirements.txt     # Python dependencies
├── .gitignore           # Excludes .venv, data/, __pycache__, .pio, archives
└── esp32_body/
    ├── esp32_body.ino   # ESP32 DevKit V1 PWM mood firmware (core 2.x & 3.x)
    └── platformio.ini   # PlatformIO configuration for esp32doit-devkit-v1
```

---

## Prerequisites

- **OS:** Windows 10 / 11
- **Python:** 3.10 – 3.12 (with *"Add python.exe to PATH"* checked)
- **Ollama:** [ollama.com/download/windows](https://ollama.com/download/windows)
- **Hardware (optional):** Webcam, microphone, and **ESP32 DevKit V1** (with **CP210x** or **CH340/CH341SER** USB-to-UART driver)

---

## Quick Start

### 1. Clone & Create Virtual Environment

```powershell
git clone https://github.com/gangpragyan-debug/robot_v1.git
cd robot_v1
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

> **PowerShell tip:** Calling `.\.venv\Scripts\python.exe` directly avoids `Activate.ps1` execution-policy errors. If you prefer activating the venv, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.

### 2. Pull an Ollama Model

- **NVIDIA RTX 3050 (6 GB VRAM) — recommended:**
  ```powershell
  ollama pull qwen3.5:4b
  ```
- **Intel UHD / CPU-only laptops (8–16 GB RAM):**
  ```powershell
  ollama pull qwen3:1.7b
  ```

### 3. Launch

- **On NVIDIA GPU (`qwen3.5:4b` default):**
  ```powershell
  .\.venv\Scripts\python.exe main.py
  ```
- **On Intel UHD / CPU-only laptop:**
  ```powershell
  $env:ROBOT_OLLAMA_MODEL = "qwen3:1.7b"
  $env:ROBOT_SEND_IMAGE = "0"
  .\.venv\Scripts\python.exe main.py
  ```

On the first run, Kokoro (`kokoro-v1_0.pth`, `af_heart`), `en-core-web-sm`, and DeepFace's `facial_expression_model_weights.h5` download once automatically and remain cached locally.

---

## ESP32 DevKit V1 Setup (Optional)

`robot_v1` runs cleanly in laptop-only mode if no ESP32 is connected and automatically connects via hot-plug once plugged in.

### Option A — Flash with PlatformIO CLI

```powershell
cd esp32_body
pio run -t upload --upload-port COM7
```

*(If upload fails with `Wrong boot mode detected (0x13)`, hold the **BOOT** button on the ESP32 until uploading begins, then release and tap **EN/RST** once.)*

### Option B — Flash with Arduino IDE

1. Add the ESP32 board package URL in **File → Preferences**:
   ```text
   https://espressif.github.io/arduino-esp32/package_esp32_index.json
   ```
2. Install **esp32 by Espressif Systems** in Boards Manager.
3. Open `esp32_body/esp32_body.ino`, select **DOIT ESP32 DEVKIT V1** and your **USB COM port** *(not Windows Bluetooth serial ports)*, and click **Upload**.
4. Close the Serial Monitor before starting `main.py`.

### Serial Protocol (`115200` baud)

| Direction | Command | Description |
|---|---|---|
| PC → ESP32 | `MOOD:<mood> <v> <a> <w>` | Set active mood and continuous V-A-W floats (plain `<mood>` also accepted) |
| PC → ESP32 | `SPEAK:<0..100>` | Live speaking brightness modulation |
| PC → ESP32 | `SERVO:<pan>,<tilt>` | Future pan/tilt gaze tracking (`ROBOT_SEND_SERVO=1`) |
| PC → ESP32 | `PING` / `STATUS` | Health check / query active mood |
| ESP32 → PC | `READY` / `PONG` / `ACK:<mood>` | Firmware handshake and acknowledgements |
| ESP32 → PC | `EVENT:TOUCH` | Sent when optional touch sensor (`GPIO 4`) is triggered |

### Expansion Pin Map

| Component | ESP32 Pin | Status |
|---|---|---|
| Built-in Mood LED | `GPIO 2` | Active (PWM breathing/heartbeat) |
| Capacitive Touch Pad | `GPIO 4` | Set `ENABLE_TOUCH_SENSOR = true` |
| Pan / Tilt Servos | `GPIO 18 / 19` | Uncomment servo hook + `$env:ROBOT_SEND_SERVO="1"` |
| WS2812B RGB Ring | `GPIO 5` | Expansion hook |
| SSD1306 I2C OLED | `SDA 21 / SCL 22` | Expansion hook |

---

## Controls & Environment Variables

### Keyboard Shortcuts

| Key | Action |
|---|---|
| `1` – `8` | Live-preview each emotion on GUI, voice speed, and ESP32 |
| `T` | Toggle slide-up text chat bar (works without a microphone) |
| `C` | Toggle corner webcam preview with face box & detected emotion |
| `D` | Toggle live telemetry HUD (Valence / Arousal / Warmth, FPS, ESP32, Ollama) |
| `S` | Toggle sleep / wake mode (also consolidates memory) |
| `Space` | Interrupt speaking immediately (barge-in) |
| `F11` | Toggle fullscreen |
| `ESC` | Consolidate memory, enter sleep mode, and exit |

### Environment Variable Overrides

| Variable | Default | Purpose |
|---|---|---|
| `ROBOT_OLLAMA_MODEL` | `qwen3.5:4b` | Override local Ollama model (e.g., `qwen3:1.7b` for CPU) |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Custom Ollama API URL |
| `ROBOT_SERIAL_PORT` | `AUTO` | Force a specific COM port (e.g., `COM7`) |
| `ROBOT_SEND_IMAGE` | `0` | Set to `1` to attach webcam JPEGs to every Ollama turn |
| `ROBOT_SEND_SERVO` | `0` | Set to `1` to stream `SERVO:<pan>,<tilt>` gaze commands |
| `ROBOT_PC_TOOLS` | `1` | Set to `0` to disable Windows PC tool-calling |
| `ROBOT_CONFIRM_DESTRUCTIVE` | `1` | Require explicit confirmation for destructive shell/file actions |
| `ROBOT_STT_LANG` | `en-IN` | SpeechRecognition language code |
| `ROBOT_KOKORO_VOICE` | `af_heart` | Kokoro TTS voice name |
| `ROBOT_CAMERA_INDEX` | `0` | OpenCV webcam index |
| `ROBOT_FULLSCREEN` | `0` | Set to `1` to launch fullscreen |

---

## Troubleshooting

- **`model 'qwen3.5:4b' not found`** — Run `ollama pull qwen3.5:4b` and confirm with `ollama list`.
- **Slow responses on Intel UHD** — Switch to `$env:ROBOT_OLLAMA_MODEL="qwen3:1.7b"` and optionally raise `EMOTION_DETECT_INTERVAL_SEC` in `config.py`.
- **ESP32 not connecting** — Confirm Device Manager shows a USB-to-UART port (e.g., `CP210x` / `CH340`), not `Standard Serial over Bluetooth link`, and close Arduino Serial Monitor.
- **No microphone / offline STT** — Press `T` anytime to chat with Robot V1 using text.
- **DeepFace missing / too heavy** — `face_tracker.py` automatically falls back to lightweight OpenCV Haar face tracking without crashing.

---

## License

MIT License — feel free to fork, extend with servos/OLEDs, and customize for your own desktop robot builds.
