"""Persistent WAL-mode SQLite episodic + semantic memory with consolidation."""

from __future__ import annotations

import collections
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

import config


_NAME_RE = re.compile(r"\b(?i:my name is|call me|i am)\s+([A-Z][a-zA-Z]{1,20})\b")
_LIKE_RE = re.compile(r"\bi\s+(?:really\s+)?(?:like|love|enjoy|prefer)\s+([^.,!?]{3,40})", re.IGNORECASE)


class Memory:
    """Stores conversations, user facts, session stats, and daily consolidation."""

    def __init__(
        self,
        db_path: str = config.DB_PATH,
        profile_path: str = config.USER_PROFILE_PATH,
    ) -> None:
        self._db_path = db_path
        self._profile_path = Path(profile_path)
        self._session_id = uuid.uuid4().hex[:8]
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT DEFAULT '',
                    timestamp REAL NOT NULL,
                    user_text TEXT NOT NULL,
                    robot_reply TEXT NOT NULL,
                    user_face_emotion TEXT NOT NULL,
                    robot_mood TEXT NOT NULL,
                    valence REAL NOT NULL,
                    arousal REAL NOT NULL,
                    warmth REAL NOT NULL,
                    latency_ms INTEGER DEFAULT 0
                )
                """
            )
            # Upgrade older DB schemas cleanly if needed
            cols = {row[1] for row in conn.execute("PRAGMA table_info(episodic_memory)").fetchall()}
            if "session_id" not in cols:
                conn.execute("ALTER TABLE episodic_memory ADD COLUMN session_id TEXT DEFAULT ''")
            if "latency_ms" not in cols:
                conn.execute("ALTER TABLE episodic_memory ADD COLUMN latency_ms INTEGER DEFAULT 0")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_facts (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _extract_facts(self, user_text: str) -> None:
        name_match = _NAME_RE.search(user_text or "")
        if name_match:
            candidate = name_match.group(1).strip()
            if candidate.lower() not in ("feeling", "tired", "happy", "sad", "going", "ready", "here"):
                self.set_fact("user_name", candidate)

        like_match = _LIKE_RE.search(user_text or "")
        if like_match:
            item = like_match.group(1).strip().lower()
            existing = self.get_fact("preferences") or ""
            items = [p.strip() for p in existing.split(";") if p.strip()]
            if item not in items:
                items.append(item)
                self.set_fact("preferences", "; ".join(items[-8:]))

    def set_fact(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_facts (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, time.time()),
            )
            conn.commit()

    def get_fact(self, key: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM user_facts WHERE key = ?", (key,)).fetchone()
            return row[0] if row else None

    def get_all_facts(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM user_facts ORDER BY key").fetchall()
            return {r[0]: r[1] for r in rows}

    def add_episode(
        self,
        user_text: str,
        robot_reply: str,
        user_face_emotion: str,
        robot_mood: str,
        valence: float,
        arousal: float,
        warmth: float,
        latency_ms: int = 0,
    ) -> None:
        self._extract_facts(user_text)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO episodic_memory (
                    session_id, timestamp, user_text, robot_reply, user_face_emotion,
                    robot_mood, valence, arousal, warmth, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self._session_id,
                    time.time(),
                    user_text,
                    robot_reply,
                    user_face_emotion,
                    robot_mood,
                    float(valence),
                    float(arousal),
                    float(warmth),
                    int(latency_ms),
                ),
            )
            conn.commit()

    def get_recent_context(self, limit: int = 6) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT timestamp, user_text, robot_reply, user_face_emotion, robot_mood
                FROM episodic_memory
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        rows.reverse()
        return [
            {
                "timestamp": r[0],
                "user_text": r[1],
                "robot_reply": r[2],
                "user_face_emotion": r[3],
                "robot_mood": r[4],
            }
            for r in rows
        ]

    def recall_relevant(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Lightweight keyword recall over older episodic memories."""
        words = [w.lower() for w in re.findall(r"[a-zA-Z]{4,}", query or "")][:5]
        if not words:
            return []
        clauses = " OR ".join("LOWER(user_text) LIKE ? OR LOWER(robot_reply) LIKE ?" for _ in words)
        params: list[Any] = []
        for w in words:
            params.extend([f"%{w}%", f"%{w}%"])
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT timestamp, user_text, robot_reply, user_face_emotion, robot_mood
                FROM episodic_memory
                WHERE {clauses}
                ORDER BY id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            {
                "timestamp": r[0],
                "user_text": r[1],
                "robot_reply": r[2],
                "user_face_emotion": r[3],
                "robot_mood": r[4],
            }
            for r in rows
        ]

    def get_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM episodic_memory").fetchone()[0]
            moods = conn.execute(
                "SELECT robot_mood, COUNT(*) FROM episodic_memory GROUP BY robot_mood"
            ).fetchall()
            avg_val = conn.execute("SELECT AVG(valence) FROM episodic_memory").fetchone()[0]
        return {
            "total_episodes": int(total),
            "mood_counts": {r[0]: int(r[1]) for r in moods},
            "avg_valence": round(float(avg_val or 0.0), 3),
        }

    def load_user_profile(self) -> str:
        facts = self.get_all_facts()
        parts: list[str] = []
        if facts:
            parts.append("Known facts: " + ", ".join(f"{k}={v}" for k, v in facts.items()))
        if self._profile_path.exists():
            text = self._profile_path.read_text(encoding="utf-8").strip()
            if text:
                parts.append(text)
        return "\n".join(parts)

    def sleep_consolidate(self) -> None:
        """Consolidate recent episodes, mood breakdown, and facts into user_profile.txt."""
        recent = self.get_recent_context(limit=24)
        facts = self.get_all_facts()
        if not recent and not facts:
            return

        mood_counter = collections.Counter(item["robot_mood"] for item in recent)
        top_moods = ", ".join(f"{m}({c})" for m, c in mood_counter.most_common(4))

        lines = [
            f"Last consolidated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        ]
        if facts:
            lines.append("User facts: " + "; ".join(f"{k}: {v}" for k, v in facts.items()))
        if top_moods:
            lines.append(f"Recent mood mix: {top_moods}")
        if recent:
            lines.append(f"Recent highlights ({min(8, len(recent))} of {len(recent)}):")
            for item in recent[-8:]:
                lines.append(
                    f"- User ({item['user_face_emotion']}): {item['user_text'][:110]} "
                    f"-> Robot ({item['robot_mood']}): {item['robot_reply'][:110]}"
                )

        self._profile_path.parent.mkdir(parents=True, exist_ok=True)
        self._profile_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[Memory] Consolidated {len(recent)} episodes to {self._profile_path.name}.")
