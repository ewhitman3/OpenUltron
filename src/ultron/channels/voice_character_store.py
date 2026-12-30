"""SQLite-backed store for the active voice character per chat."""

from __future__ import annotations

import sqlite3
import threading
from functools import wraps
from typing import Optional


def _db_locked(func):
    """Serialize access to the shared connection across worker threads."""

    @wraps(func)
    def wrapped(self, *args, **kwargs):
        with self._db_lock:
            return func(self, *args, **kwargs)

    return wrapped


class VoiceCharacterStore:
    """Maps (channel, conversation_id) to the active voice character key."""

    def __init__(self, db_path: str) -> None:
        self._db_lock = threading.RLock()
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._create_tables()

    @_db_locked
    def _create_tables(self) -> None:
        self._db.executescript(
            """\
            CREATE TABLE IF NOT EXISTS voice_characters (
                channel         TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                character_key   TEXT NOT NULL,
                PRIMARY KEY (channel, conversation_id)
            );
            """
        )
        self._db.commit()

    @_db_locked
    def get(self, channel: str, conversation_id: str) -> Optional[str]:
        row = self._db.execute(
            "SELECT character_key FROM voice_characters "
            "WHERE channel = ? AND conversation_id = ?",
            (channel, conversation_id),
        ).fetchone()
        return row[0] if row else None

    @_db_locked
    def set(self, channel: str, conversation_id: str, character_key: str) -> None:
        self._db.execute(
            "INSERT INTO voice_characters (channel, conversation_id, character_key) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT (channel, conversation_id) "
            "DO UPDATE SET character_key = excluded.character_key",
            (channel, conversation_id, character_key),
        )
        self._db.commit()

    @_db_locked
    def clear(self, channel: str, conversation_id: str) -> None:
        self._db.execute(
            "DELETE FROM voice_characters WHERE channel = ? AND conversation_id = ?",
            (channel, conversation_id),
        )
        self._db.commit()
