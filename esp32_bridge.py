"""Advanced thread-safe ESP32 serial bridge with auto-reconnect and telemetry.

Features:
- Smart USB-to-UART detection (CP210x, CH340/CH341/CH9102, FTDI, Espressif USB)
- Explicitly SKIPS Bluetooth virtual serial links (Windows BTHENUM COM ports)
- Hot-plug background auto-reconnect when ESP32 is plugged in later
- Bidirectional reader thread for ESP32 events (READY, ACK, EVENT:TOUCH, PONG)
- Future-ready SERVO:<pan>,<tilt> and SPEAK:<0..100> commands
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import config


# Known USB-to-UART vendor IDs used by ESP32 DevKit boards
_ESP32_VIDS = {
    0x10C4,  # Silicon Labs CP210x
    0x1A86,  # WCH CH340 / CH341 / CH9102
    0x303A,  # Espressif native USB
    0x0403,  # FTDI
}


class ESP32Bridge:
    """Thread-safe pyserial bridge with graceful laptop-only fallback."""

    def __init__(
        self,
        port: str = config.SERIAL_PORT,
        baud_rate: int = config.BAUD_RATE,
        on_event: Callable[[str], None] | None = None,
        on_status_change: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._preferred_port = port
        self._baud_rate = baud_rate
        self._on_event = on_event
        self._on_status_change = on_status_change

        self._lock = threading.Lock()
        self._serial = None
        self._connected_port: str | None = None
        self._last_mood: str | None = None
        self._last_servo_tx = 0.0
        self._last_speak_tx = 0.0
        self._last_ack = ""
        self._tx_count = 0
        self._running = True

        self._skipped_bt_warned = False
        self._thread = threading.Thread(target=self._io_loop, name="ESP32Bridge", daemon=True)
        self._thread.start()

    @staticmethod
    def list_ports() -> list[dict[str, Any]]:
        try:
            import serial.tools.list_ports  # type: ignore

            result = []
            for p in serial.tools.list_ports.comports():
                hwid = (p.hwid or "").upper()
                desc = (p.description or "").lower()
                is_bt = "BTHENUM" in hwid or "bluetooth" in desc
                is_usb_uart = (
                    (p.vid in _ESP32_VIDS)
                    or any(k in desc for k in ("cp210", "ch340", "ch341", "ch9102", "esp32", "ftdi", "usb-serial", "usb serial"))
                )
                result.append(
                    {
                        "device": p.device,
                        "description": p.description or "",
                        "vid": p.vid,
                        "pid": p.pid,
                        "is_bt": is_bt,
                        "is_esp32_like": is_usb_uart and not is_bt,
                    }
                )
            return result
        except Exception:
            return []

    @classmethod
    def detect_port(cls, preferred: str = config.SERIAL_PORT) -> tuple[str | None, list[str]]:
        ports = cls.list_ports()
        skipped_bt = [p["device"] for p in ports if p["is_bt"]]

        pref = (preferred or "AUTO").strip().upper()
        if pref and pref != "AUTO":
            for p in ports:
                if p["device"].upper() == pref:
                    return p["device"], skipped_bt
            return None, skipped_bt

        for p in ports:
            if p["is_esp32_like"]:
                return p["device"], skipped_bt

        # Do not grab Bluetooth COM ports during AUTO discovery
        if not config.IGNORE_BLUETOOTH_PORTS:
            for p in ports:
                return p["device"], skipped_bt

        return None, skipped_bt

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "connected": self._serial is not None and bool(self._serial.is_open),
                "port": self._connected_port,
                "last_ack": self._last_ack,
                "tx_count": self._tx_count,
            }

    def _emit_status(self) -> None:
        if self._on_status_change:
            try:
                self._on_status_change(self.get_status())
            except Exception:
                pass

    def _try_connect(self) -> bool:
        try:
            import serial  # type: ignore
        except Exception as exc:
            print(f"[ESP32] pyserial unavailable ({exc}). Running laptop-only.")
            self._running = False
            return False

        target_port, skipped_bt = self.detect_port(self._preferred_port)
        if not target_port:
            if skipped_bt and not self._skipped_bt_warned:
                self._skipped_bt_warned = True
                print(
                    f"[ESP32] No USB ESP32 found (skipped Bluetooth COM ports: {', '.join(skipped_bt)}). "
                    "Plug in ESP32 anytime — auto-connect enabled."
                )
            return False

        try:
            ser = serial.Serial(
                target_port,
                self._baud_rate,
                timeout=config.SERIAL_TIMEOUT,
                write_timeout=0.5,
            )
            with self._lock:
                self._serial = ser
                self._connected_port = target_port
                self._last_mood = None
            print(f"[ESP32] Connected on {target_port} @ {self._baud_rate} baud.")
            self._emit_status()
            return True
        except Exception as exc:
            print(f"[ESP32] Could not open {target_port} ({exc}). Retrying...")
            return False

    def _io_loop(self) -> None:
        while self._running:
            with self._lock:
                ser = self._serial
            if ser is None or not ser.is_open:
                self._try_connect()
                time.sleep(config.SERIAL_RECONNECT_SEC)
                continue

            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if line:
                    if line.startswith("ACK:"):
                        with self._lock:
                            self._last_ack = line[4:]
                    elif line.startswith("EVENT:"):
                        evt = line[6:].strip().upper()
                        print(f"[ESP32] Event: {evt}")
                        if self._on_event:
                            self._on_event(evt)
                    elif line == "READY":
                        print("[ESP32] Firmware READY handshake received.")
                        with self._lock:
                            self._last_mood = None
            except Exception as exc:
                print(f"[ESP32] Disconnected ({exc}). Reconnecting...")
                self._drop_connection()
                time.sleep(1.0)

    def _drop_connection(self) -> None:
        with self._lock:
            if self._serial is not None:
                try:
                    self._serial.close()
                except Exception:
                    pass
                self._serial = None
                self._connected_port = None
        self._emit_status()

    def _write_line(self, payload: str) -> None:
        with self._lock:
            ser = self._serial
            if ser is None or not ser.is_open:
                return
            try:
                ser.write((payload + "\n").encode("utf-8"))
                self._tx_count += 1
            except Exception as exc:
                print(f"[ESP32] Write failed ({exc}); switching to reconnect mode.")
                try:
                    ser.close()
                except Exception:
                    pass
                self._serial = None
                self._connected_port = None
                return

    def send_mood(
        self,
        mood: str,
        valence: float | None = None,
        arousal: float | None = None,
        warmth: float | None = None,
    ) -> None:
        clean = (mood or "calm").strip().lower()
        if clean not in config.EMOTIONS:
            clean = "calm"
        with self._lock:
            if clean == self._last_mood:
                return
            self._last_mood = clean

        if valence is not None and arousal is not None and warmth is not None:
            self._write_line(f"MOOD:{clean} {valence:.2f} {arousal:.2f} {warmth:.2f}")
        else:
            self._write_line(clean)

    def send_speaking_level(self, amplitude: float) -> None:
        """Rate-limited speaking intensity (0..100) for future mouth LED/bar."""
        now = time.monotonic()
        if now - self._last_speak_tx < 0.08:
            return
        self._last_speak_tx = now
        level = int(max(0.0, min(1.0, amplitude)) * 100)
        self._write_line(f"SPEAK:{level}")

    def send_servo_gaze(self, norm_x: float, norm_y: float) -> None:
        """Rate-limited pan/tilt command (0..180 deg) for future head servos."""
        if not config.ESP32_SEND_SERVO_GAZE:
            return
        now = time.monotonic()
        if now - self._last_servo_tx < 0.12:
            return
        self._last_servo_tx = now
        pan = int(max(45, min(135, 90 - norm_x * 35)))
        tilt = int(max(60, min(120, 90 - norm_y * 22)))
        self._write_line(f"SERVO:{pan},{tilt}")

    def ping(self) -> None:
        self._write_line("PING")

    def close(self) -> None:
        self._running = False
        self._write_line("sleep")
        self._drop_connection()
