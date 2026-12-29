"""Advanced local Ollama (qwen3.5:4b) brain with full PC tool-calling & warm bilingual style."""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Callable

import config
import pc_tools


_EMOTION_RE = re.compile(
    r"EMOTION:\s*(?:mood=)?([a-zA-Z]+),?\s*valence=([-+]?\d*\.?\d+),?\s*arousal=([-+]?\d*\.?\d+),?\s*warmth=([-+]?\d*\.?\d+)",
    re.IGNORECASE,
)
_EMOTION_STRIP_RE = re.compile(r"\s*EMOTION:.*$", re.IGNORECASE | re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class Brain:
    """Queries local Ollama model with native PC tools, streaming TTS, and rich companion style."""

    def __init__(self, model: str = config.OLLAMA_MODEL, host: str = config.OLLAMA_HOST) -> None:
        self._model = model
        self._host = host
        self._client = None
        self._vision_supported: bool | None = None
        self._tools_supported: bool | None = None
        self._last_latency_ms: int = 0
        self._warmup_started = False
        self._warmup_lock = threading.Lock()
        self._last_status: dict[str, Any] = {
            "reachable": False,
            "model_ready": False,
            "models": [],
            "host": host,
            "model": model,
        }

        try:
            import ollama  # type: ignore

            self._client = ollama.Client(host=host, timeout=config.OLLAMA_TIMEOUT_SEC)
        except Exception as exc:
            print(f"[Brain] ollama package unavailable: {exc}")

    @property
    def last_latency_ms(self) -> int:
        return self._last_latency_ms

    def warm_up_async(self) -> None:
        """Pre-load the Ollama model into GPU VRAM once on startup."""
        with self._warmup_lock:
            if self._warmup_started or self._client is None:
                return
            self._warmup_started = True

        def _warm() -> None:
            try:
                self._client.chat(
                    model=self._model,
                    messages=[{"role": "user", "content": "hi"}],
                    keep_alive=config.OLLAMA_KEEP_ALIVE,
                    think=False,
                    options={"num_predict": 1, "num_ctx": config.OLLAMA_NUM_CTX},
                )
                print(f"[Brain] Warmed up '{self._model}' in VRAM.")
            except Exception:
                pass

        threading.Thread(target=_warm, name="BrainWarmup", daemon=True).start()

    def check_status(self) -> dict[str, Any]:
        """Inspect Ollama server reachability and whether target model is pulled."""
        if self._client is None:
            return self._last_status
        try:
            res = self._client.list()
            raw_models = getattr(res, "models", None)
            if raw_models is None and isinstance(res, dict):
                raw_models = res.get("models", [])
            names: list[str] = []
            for m in raw_models or []:
                name = getattr(m, "model", None) or getattr(m, "name", None)
                if name is None and isinstance(m, dict):
                    name = m.get("model") or m.get("name")
                if name:
                    names.append(str(name))

            base_target = self._model.split(":")[0]
            model_ready = any(
                n == self._model or n.startswith(self._model) or n.split(":")[0] == base_target
                for n in names
            )
            self._last_status = {
                "reachable": True,
                "model_ready": model_ready,
                "models": names,
                "host": self._host,
                "model": self._model,
            }
        except Exception as exc:
            self._last_status = {
                "reachable": False,
                "model_ready": False,
                "models": [],
                "host": self._host,
                "model": self._model,
                "error": str(exc),
            }
        return dict(self._last_status)

    @staticmethod
    def _infer_mood_fallback(user_text: str, reply_text: str, fallback: str) -> str:
        combined = f"{user_text} {reply_text}".lower()
        if any(k in combined for k in ("hospital", "sick", "admit", "surgery", "pain", "mother", "mom", "dad", "father")):
            return "comfort"
        for mood, spec in config.EMOTION_SPECS.items():
            for kw in spec.get("keywords", ()):
                if kw in combined:
                    return mood
        return fallback if fallback in config.EMOTIONS else "calm"

    @classmethod
    def _parse_response(cls, raw: str, user_text: str, fallback_mood: str) -> dict[str, Any]:
        text = _THINK_RE.sub("", raw or "").strip()
        match = _EMOTION_RE.search(text)
        if match:
            mood = match.group(1).lower()
            if mood not in config.EMOTIONS:
                mood = cls._infer_mood_fallback(user_text, text, fallback_mood)
            valence = max(-1.0, min(1.0, float(match.group(2))))
            arousal = max(-1.0, min(1.0, float(match.group(3))))
            warmth = max(0.0, min(1.0, float(match.group(4))))
            reply = _EMOTION_RE.sub("", text).strip()
        else:
            reply = text
            mood = cls._infer_mood_fallback(user_text, reply, fallback_mood)
            spec = config.EMOTION_SPECS.get(mood, config.EMOTION_SPECS["calm"])
            valence = float(spec["valence"])
            arousal = float(spec["arousal"])
            warmth = float(spec["warmth"])

        reply = _EMOTION_STRIP_RE.sub("", reply)
        reply = re.sub(r"[*_`~#]", "", reply).strip()
        if not reply:
            reply = "I am right here with you."

        return {
            "reply": reply,
            "mood": mood,
            "valence": valence,
            "arousal": arousal,
            "warmth": warmth,
        }

    def _build_system_prompt(self, emotion_state: dict[str, Any], user_face_emotion: str, user_profile: str) -> str:
        lang_rule = (
            "LANGUAGE: Always reply strictly in natural, warm, conversational English only. "
            "Never use Hindi or Hinglish words, even if older memories contain them."
        )

        pc_rule = (
            "PC ACCESS: You have real Windows PC tools attached (open_app, open_url, web_search, list_files, "
            "read_file, write_file, search_files, run_powershell, media_control, get_clipboard, set_clipboard, "
            "take_screenshot, get_system_status, get_current_time). Whenever the user asks you to do something "
            "on their computer, check files/system info, open an app/website, adjust volume, or run a command, "
            "CALL the matching tool right away instead of saying you can't. For casual chat, answer directly without tools."
            if config.PC_TOOLS_ENABLED
            else ""
        )

        short_profile = (user_profile or "").strip()
        if len(short_profile) > 420:
            short_profile = short_profile[:420].rsplit("\n", 1)[0]

        return (
            "You are Robot V1, a deeply caring, emotionally intelligent, witty, and loyal humanoid companion "
            "living on the user's Windows laptop.\n"
            "STYLE:\n"
            "- Talk like a real close friend sitting beside them — natural, heartfelt, warm, never robotic or generic.\n"
            "- Listen for emotions first: if they share hard news (like illness, hospital, stress, loneliness), "
            "pause and respond with genuine softness, empathy, and short comforting words — ask gently how they're holding up.\n"
            "- Keep replies concise for voice: 1 to 2 short natural spoken sentences (no markdown, no lists, no emojis).\n"
            f"- {lang_rule}\n"
            f"- Tone guidance: {emotion_state.get('tone_instruction', '')}\n"
            f"- User's visible facial emotion: {user_face_emotion}\n"
            f"{pc_rule}\n"
            f"User profile:\n{short_profile or 'New friend — get to know them warmly.'}\n\n"
            "At the very end on a new line, output EXACTLY:\n"
            "EMOTION: mood=<loving|caring|helping|excited|calm|sad|comfort|sleep>, "
            "valence=<float -1.0 to 1.0>, arousal=<float -1.0 to 1.0>, warmth=<float 0.0 to 1.0>"
        )

    def think(
        self,
        user_text: str,
        user_face_emotion: str,
        recent_memories: list[dict[str, Any]],
        user_profile: str,
        emotion_state: dict[str, Any],
        frame_path: str | None = None,
        relevant_memories: list[dict[str, Any]] | None = None,
        on_sentence: Callable[[str], None] | None = None,
        on_tool_start: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Run tool-augmented Ollama turn with streaming final spoken reply."""
        fallback_mood = emotion_state.get("mood", "calm")
        if self._client is None:
            return {
                "reply": "My local language engine is offline right now, but I am still here with you.",
                "mood": "caring",
                "valence": 0.4,
                "arousal": 0.0,
                "warmth": 0.85,
                "latency_ms": 0,
                "tools_used": [],
            }

        system_prompt = self._build_system_prompt(emotion_state, user_face_emotion, user_profile)

        # Build compact multi-turn chat history (feels way more natural than flattening into one blob!)
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if relevant_memories:
            existing = {m["user_text"] for m in recent_memories[-5:]}
            older = [m for m in relevant_memories if m["user_text"] not in existing][:2]
            if older:
                note = "Earlier memories you remember:\n" + "\n".join(
                    f"- {m['user_text']} -> {m['robot_reply']}" for m in older
                )
                messages.append({"role": "system", "content": note})

        for m in recent_memories[-4:]:
            messages.append({"role": "user", "content": m["user_text"]})
            messages.append({"role": "assistant", "content": m["robot_reply"]})

        user_msg: dict[str, Any] = {"role": "user", "content": user_text}
        use_vision = bool(
            config.OLLAMA_SEND_IMAGE
            and frame_path
            and os.path.exists(frame_path)
            and self._vision_supported is not False
        )
        if use_vision:
            user_msg["images"] = [frame_path]
        messages.append(user_msg)

        t0 = time.monotonic()
        tools_used: list[str] = []

        try:
            if config.PC_TOOLS_ENABLED and self._tools_supported is not False:
                raw_content, tools_used = self._run_with_tools(messages, on_sentence, on_tool_start)
                if self._tools_supported is None:
                    self._tools_supported = True
            else:
                raw_content = self._stream_chat(messages, on_sentence)
        except Exception as exc:
            err_msg = str(exc).lower()
            if use_vision and any(k in err_msg for k in ("image", "vision", "multimodal", "400", "unsupported")):
                print("[Brain] Model rejected image input; switching to text-only mode.")
                self._vision_supported = False
                user_msg.pop("images", None)
                try:
                    raw_content = self._stream_chat(messages, on_sentence)
                except Exception as exc2:
                    return self._error_reply(exc2, fallback_mood, t0)
            elif "tool" in err_msg and self._tools_supported is None:
                print("[Brain] Model rejected native tools; falling back to direct chat.")
                self._tools_supported = False
                try:
                    raw_content = self._stream_chat(messages, on_sentence)
                except Exception as exc2:
                    return self._error_reply(exc2, fallback_mood, t0)
            elif "context length" in err_msg or "prompt is longer" in err_msg:
                print("[Brain] Context exceeded; retrying with compact prompt (no old history).")
                compact = [
                    {"role": "system", "content": self._build_system_prompt(emotion_state, user_face_emotion, "")},
                    {"role": "user", "content": user_text},
                ]
                try:
                    raw_content = self._stream_chat(compact, on_sentence)
                except Exception as exc2:
                    return self._error_reply(exc2, fallback_mood, t0)
            else:
                return self._error_reply(exc, fallback_mood, t0)

        self._last_latency_ms = int((time.monotonic() - t0) * 1000)
        parsed = self._parse_response(raw_content, user_text, fallback_mood)
        parsed["latency_ms"] = self._last_latency_ms
        parsed["tools_used"] = tools_used

        tool_info = f" | tools={tools_used}" if tools_used else ""
        print(f"[Brain] {self._last_latency_ms}ms | mood={parsed['mood']}{tool_info} | {parsed['reply']}")
        return parsed

    def _run_with_tools(
        self,
        messages: list[dict[str, Any]],
        on_sentence: Callable[[str], None] | None,
        on_tool_start: Callable[[str], None] | None,
    ) -> tuple[str, list[str]]:
        """Execute up to PC_TOOLS_MAX_STEPS rounds of Ollama tool calls, then return final text."""
        tools_used: list[str] = []

        for step in range(config.PC_TOOLS_MAX_STEPS):
            kwargs: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
                "tools": pc_tools.OLLAMA_TOOLS,
                "keep_alive": config.OLLAMA_KEEP_ALIVE,
                "options": {
                    "temperature": config.OLLAMA_TEMPERATURE,
                    "num_predict": config.OLLAMA_NUM_PREDICT,
                    "num_ctx": config.OLLAMA_NUM_CTX,
                },
            }
            if not config.OLLAMA_ENABLE_THINKING:
                kwargs["think"] = False

            # First pass: check if the model wants to run a tool OR reply immediately
            try:
                response = self._client.chat(**kwargs)
            except TypeError:
                kwargs.pop("think", None)
                response = self._client.chat(**kwargs)

            msg = getattr(response, "message", None)
            if msg is None and isinstance(response, dict):
                msg_dict = response.get("message", {})
                tool_calls = msg_dict.get("tool_calls") or []
                content = str(msg_dict.get("content") or "")
            else:
                tool_calls = getattr(msg, "tool_calls", None) or []
                content = str(getattr(msg, "content", "") or "")

            if not tool_calls:
                # No tool needed — emit reply immediately (zero wasted extra call!)
                if on_sentence and content.strip():
                    clean_for_tts = re.split(r"EMOTION:", _THINK_RE.sub("", content), flags=re.IGNORECASE)[0].strip()
                    if clean_for_tts:
                        on_sentence(clean_for_tts)
                return content, tools_used

            # Append assistant tool-call message
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "function": {
                                "name": getattr(getattr(tc, "function", None), "name", None)
                                or (tc.get("function", {}).get("name") if isinstance(tc, dict) else ""),
                                "arguments": getattr(getattr(tc, "function", None), "arguments", None)
                                or (tc.get("function", {}).get("arguments") if isinstance(tc, dict) else {}),
                            }
                        }
                        for tc in tool_calls
                    ],
                }
            )

            # Execute each requested PC tool
            for tc in tool_calls:
                if isinstance(tc, dict):
                    fn = tc.get("function", {})
                    t_name = fn.get("name", "")
                    t_args = fn.get("arguments", {})
                else:
                    fn = getattr(tc, "function", None)
                    t_name = getattr(fn, "name", "")
                    t_args = getattr(fn, "arguments", {})
                if on_tool_start:
                    on_tool_start(t_name)
                result = pc_tools.execute_tool(t_name, t_args)
                tools_used.append(t_name)
                messages.append({"role": "tool", "content": result})

        # After tools finished, stream final spoken answer cleanly
        final_text = self._stream_chat(messages, on_sentence)
        return final_text, tools_used

    def _stream_chat(
        self,
        messages: list[dict[str, Any]],
        on_sentence: Callable[[str], None] | None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "keep_alive": config.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": config.OLLAMA_TEMPERATURE,
                "num_predict": config.OLLAMA_NUM_PREDICT,
                "num_ctx": config.OLLAMA_NUM_CTX,
            },
        }
        if not config.OLLAMA_ENABLE_THINKING:
            kwargs["think"] = False

        if on_sentence is None:
            try:
                response = self._client.chat(**kwargs)
            except TypeError:
                kwargs.pop("think", None)
                response = self._client.chat(**kwargs)
            msg = getattr(response, "message", None)
            if msg is not None:
                return str(getattr(msg, "content", ""))
            return str(response["message"]["content"])

        kwargs["stream"] = True
        try:
            stream = self._client.chat(**kwargs)
        except TypeError:
            kwargs.pop("think", None)
            stream = self._client.chat(**kwargs)

        full_text = ""
        sent_buf = ""
        in_think = False
        saw_emotion = False

        for chunk in stream:
            msg = getattr(chunk, "message", None)
            token = str(getattr(msg, "content", "")) if msg is not None else str(chunk["message"]["content"])
            full_text += token
            if saw_emotion:
                continue

            if "<think>" in token.lower():
                in_think = True
            if in_think:
                if "</think>" in token.lower():
                    in_think = False
                continue

            sent_buf += token
            if "EMOTION:" in sent_buf.upper():
                before = re.split(r"EMOTION:", sent_buf, flags=re.IGNORECASE)[0].strip()
                if before:
                    on_sentence(before)
                sent_buf = ""
                saw_emotion = True
                continue

            parts = _SENTENCE_SPLIT_RE.split(sent_buf)
            if len(parts) > 1:
                for complete in parts[:-1]:
                    clean = complete.strip()
                    if clean and len(clean) >= 4:
                        on_sentence(clean)
                sent_buf = parts[-1]

        if not saw_emotion and sent_buf.strip():
            leftover = re.split(r"EMOTION:", sent_buf, flags=re.IGNORECASE)[0].strip()
            if leftover:
                on_sentence(leftover)

        return full_text

    def _error_reply(self, exc: Exception, fallback_mood: str, t0: float) -> dict[str, Any]:
        err = str(exc)
        print(f"[Brain] Ollama error: {err}")
        self._last_latency_ms = int((time.monotonic() - t0) * 1000)
        if "not found" in err.lower() or "404" in err:
            reply = f"Please pull my model first using ollama pull {self._model}."
        else:
            reply = "I heard you, though I had a brief hiccup reaching Ollama. Try again in a moment."
        return {
            "reply": reply,
            "mood": "caring",
            "valence": 0.3,
            "arousal": 0.0,
            "warmth": 0.85,
            "latency_ms": self._last_latency_ms,
            "tools_used": [],
        }
