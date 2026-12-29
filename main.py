"""Main entry point for robot_v1: launches PyQt6 GUI and daemon worker threads."""

from __future__ import annotations

import queue
import sys
import threading

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

import config
import pc_tools
from brain import Brain
from ears import Ears
from emotion_engine import EmotionEngine
from esp32_bridge import ESP32Bridge
from face_tracker import FaceTracker
from memory import Memory
from robot_gui import RobotFaceGUI
from voice import Voice


class BridgeSignals(QObject):
    mic_status = pyqtSignal(str)
    caption = pyqtSignal(str)


def main() -> int:
    app = QApplication(sys.argv)

    emotion_engine = EmotionEngine()
    memory = Memory()
    brain = Brain()
    signals = BridgeSignals()

    speech_queue: queue.Queue[str] = queue.Queue()
    busy_flag = threading.Event()
    stop_event = threading.Event()
    llm_status: dict = {"reachable": False, "model_ready": False}
    last_llm_log: dict[str, str] = {"msg": ""}

    def on_esp32_event(evt: str) -> None:
        if evt in ("TOUCH", "BTN"):
            # Physical touch interaction wakes robot or gives loving reaction
            if emotion_engine.get_state()["mood"] == "sleep":
                emotion_engine.set_sleep(False)
                signals.caption.emit("Oh! Hello again.")
                voice.enqueue("Oh, hello again!", speed=1.02)
            else:
                emotion_engine.update_from_brain("loving", source="touch")
                signals.caption.emit("That feels nice.")
                voice.enqueue("Aw, thank you, that feels nice.", speed=0.94)

    esp32 = ESP32Bridge(on_event=on_esp32_event)

    ears_holder: dict[str, Ears] = {}

    def on_tts_done() -> None:
        if "ears" in ears_holder:
            ears_holder["ears"].notify_tts_finished()

    voice = Voice(on_done=on_tts_done)
    voice.warm_up_async()

    face_tracker = FaceTracker(on_emotion_update=emotion_engine.update_from_visual)

    def submit_user_text(text: str) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        print(f"[User] {clean}")
        # Freshness-first: drop stale queued utterances so response delay never snowballs
        while not speech_queue.empty():
            try:
                speech_queue.get_nowait()
            except queue.Empty:
                break
        speech_queue.put(clean)

    def confirm_dangerous_action(description: str) -> bool:
        """Ask user explicitly before executing a destructive shell/system action."""
        msg = f"Should I proceed? {description[:80]}"
        print(f"[Tools] CONFIRMATION NEEDED: {description}")
        signals.caption.emit(msg)
        signals.mic_status.emit("Confirm? (yes/no)")
        voice.speak("This action could modify or delete files. Say yes or type yes to confirm.", speed=1.0)
        try:
            reply = speech_queue.get(timeout=10.0).strip().lower()
            approved = any(w in reply for w in ("yes", "confirm", "go ahead", "do it", "proceed"))
            print(f"[Tools] User answered '{reply}' -> approved={approved}")
            return approved
        except queue.Empty:
            print("[Tools] Confirmation timed out -> cancelled.")
            return False

    pc_tools.set_confirm_callback(confirm_dangerous_action)

    def preview_mood(mood: str) -> None:
        emotion_engine.preview_mood(mood)
        st = emotion_engine.get_state()
        esp32.send_mood(st["mood"], st["valence"], st["arousal"], st["warmth"])
        signals.caption.emit(f"Mood preview: {mood} (voice {st['voice_speed']:.2f}x)")

    def toggle_sleep() -> None:
        if emotion_engine.get_state()["mood"] == "sleep":
            emotion_engine.set_sleep(False)
            signals.mic_status.emit("Listening...")
            signals.caption.emit("Good morning, I am awake.")
        else:
            voice.interrupt()
            emotion_engine.set_sleep(True)
            memory.sleep_consolidate()
            signals.mic_status.emit("Sleeping")
            signals.caption.emit("Going to sleep...")
        st = emotion_engine.get_state()
        esp32.send_mood(st["mood"], st["valence"], st["arousal"], st["warmth"])

    gui = RobotFaceGUI(
        get_face_offset=face_tracker.get_face_offset,
        get_user_emotion=face_tracker.get_user_emotion,
        get_emotion_state=emotion_engine.get_state,
        get_voice_state=lambda: (voice.is_speaking, voice.amplitude),
        get_latest_frame=face_tracker.get_latest_frame,
        get_proximity=face_tracker.get_proximity,
        get_hw_status=esp32.get_status,
        get_llm_status=lambda: llm_status,
        on_user_text=submit_user_text,
        on_preview_mood=preview_mood,
        on_interrupt=voice.interrupt,
        on_toggle_sleep=toggle_sleep,
    )
    signals.mic_status.connect(gui.set_mic_status)
    signals.caption.connect(gui.set_caption)

    ears = Ears(
        on_speech=submit_user_text,
        on_state_change=signals.mic_status.emit,
        is_busy_fn=lambda: busy_flag.is_set() or voice.is_speaking,
    )
    ears_holder["ears"] = ears

    def startup_health_check() -> None:
        nonlocal llm_status
        llm_status = brain.check_status()
        if llm_status.get("reachable") and llm_status.get("model_ready"):
            msg = f"[Brain] Ollama ready ({config.OLLAMA_MODEL})."
            brain.warm_up_async()
        elif llm_status.get("reachable"):
            msg = (
                f"[Brain] Ollama is running, but '{config.OLLAMA_MODEL}' is not pulled yet. "
                f"Run: ollama pull {config.OLLAMA_MODEL}"
            )
        else:
            msg = (
                f"[Brain] Ollama not reachable at {config.OLLAMA_HOST}. "
                "Start Ollama app or run 'ollama serve'."
            )
        if msg != last_llm_log["msg"]:
            last_llm_log["msg"] = msg
            print(msg)

    def conversation_worker() -> None:
        import time

        last_status_check = time.monotonic()
        while not stop_event.is_set():
            # Sync live ESP32 mood, speaking level, and optional servo gaze
            st = emotion_engine.get_state()
            esp32.send_mood(st["mood"], st["valence"], st["arousal"], st["warmth"])
            if voice.is_speaking:
                esp32.send_speaking_level(voice.amplitude)
            fx, fy = face_tracker.get_face_offset()
            esp32.send_servo_gaze(fx, fy)

            if not llm_status.get("model_ready") and (len(llm_status.get("models", [])) == 0):
                # Periodic lightweight Ollama retry
                if time.monotonic() - last_status_check > 15.0:
                    last_status_check = time.monotonic()
                    startup_health_check()

            try:
                user_text = speech_queue.get(timeout=0.08)
            except queue.Empty:
                continue

            busy_flag.set()
            try:
                lower = user_text.strip().lower()
                if any(p == lower or p in lower for p in config.SLEEP_PHRASES) and len(lower) <= 24:
                    signals.mic_status.emit("Sleeping")
                    emotion_engine.set_sleep(True)
                    st = emotion_engine.get_state()
                    esp32.send_mood("sleep", st["valence"], st["arousal"], st["warmth"])
                    memory.sleep_consolidate()
                    signals.caption.emit("Goodnight. I will be right here when you need me.")
                    voice.speak("Goodnight. I will be right here when you need me.", speed=0.88)
                    continue

                if emotion_engine.get_state()["mood"] == "sleep":
                    emotion_engine.set_sleep(False)

                signals.mic_status.emit("Thinking...")
                user_face_emotion = face_tracker.get_user_emotion()
                recent = memory.get_recent_context(limit=6)
                relevant = memory.recall_relevant(user_text, limit=3)
                profile = memory.load_user_profile()
                cur_state = emotion_engine.get_state()

                streamed_any = False

                def on_sentence(sentence: str) -> None:
                    nonlocal streamed_any
                    if not streamed_any:
                        streamed_any = True
                        signals.mic_status.emit("Speaking...")
                    signals.caption.emit(sentence)
                    voice.enqueue(sentence, speed=cur_state["voice_speed"])

                def on_tool_start(tool_name: str) -> None:
                    signals.mic_status.emit(f"PC: {tool_name}...")
                    signals.caption.emit(f"Working on PC: {tool_name}")

                result = brain.think(
                    user_text=user_text,
                    user_face_emotion=user_face_emotion,
                    recent_memories=recent,
                    relevant_memories=relevant,
                    user_profile=profile,
                    emotion_state=cur_state,
                    frame_path=face_tracker.get_latest_frame_path(),
                    on_sentence=on_sentence,
                    on_tool_start=on_tool_start,
                )

                emotion_engine.update_from_brain(
                    mood=result["mood"],
                    valence=result["valence"],
                    arousal=result["arousal"],
                    warmth=result["warmth"],
                )
                updated_state = emotion_engine.get_state()
                esp32.send_mood(
                    updated_state["mood"],
                    updated_state["valence"],
                    updated_state["arousal"],
                    updated_state["warmth"],
                )

                memory.add_episode(
                    user_text=user_text,
                    robot_reply=result["reply"],
                    user_face_emotion=user_face_emotion,
                    robot_mood=updated_state["mood"],
                    valence=updated_state["valence"],
                    arousal=updated_state["arousal"],
                    warmth=updated_state["warmth"],
                    latency_ms=result.get("latency_ms", 0),
                )

                signals.caption.emit(result["reply"])
                if not streamed_any:
                    signals.mic_status.emit("Speaking...")
                    voice.speak(result["reply"], speed=updated_state["voice_speed"])
                else:
                    voice.wait_until_done()
            finally:
                busy_flag.clear()
                if emotion_engine.get_state()["mood"] != "sleep":
                    signals.mic_status.emit("Listening..." if ears.is_available else "Text mode")

    def shutdown() -> None:
        print("[GUI] Shutting down...")
        stop_event.set()
        voice.stop()
        ears.stop()
        face_tracker.stop()
        emotion_engine.set_sleep(True)
        esp32.send_mood("sleep")
        memory.sleep_consolidate()
        esp32.close()

    gui._on_exit = shutdown

    threading.Thread(target=startup_health_check, name="HealthCheck", daemon=True).start()
    face_tracker.start()
    ears.start()
    threading.Thread(target=conversation_worker, name="BrainWorker", daemon=True).start()

    gui.show()
    print("[GUI] Robot V1 started.")
    print("[GUI] Shortcuts: 1-8 moods | T text chat | C cam preview | D telemetry HUD | S sleep | Space stop voice | F11 fullscreen | ESC exit")
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
