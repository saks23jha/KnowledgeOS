"""
memory_store.py  (upgraded)
In-memory store with session isolation + JSON persistence.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict

CHAT_LOG = Path("CHAT-LOGS.json")
MAX_TURNS = 5   # keep last 5 exchanges = 10 messages


class MemoryStore:
    """
    One instance per session.
    Keeps last MAX_TURNS * 2 messages in memory.
    Persists all messages to CHAT-LOGS.json.
    """

    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        self._messages: List[Dict] = []

    def add(self, role: str, content: str):
        msg = {
            "session":   self.session_id,
            "time":      datetime.utcnow().isoformat(),
            "role":      role,
            "content":   content,
        }
        self._messages.append(msg)
        # trim to window
        self._messages = self._messages[-(MAX_TURNS * 2):]
        self._persist(msg)

    def get_history(self) -> List[Dict]:
        """Returns [{role, content}] for LLM context."""
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self._messages
        ]

    def get_display(self) -> List[Dict]:
        """Returns full messages including time for UI display."""
        return list(self._messages)

    def clear(self):
        self._messages = []

    # ── persistence ────────────────────────────────────────────────────────
    @staticmethod
    def _persist(msg: Dict):
        try:
            if CHAT_LOG.exists():
                logs = json.loads(CHAT_LOG.read_text())
            else:
                logs = []
            logs.append(msg)
            CHAT_LOG.write_text(json.dumps(logs, indent=2))
        except Exception:
            pass   # never crash the app over logging


# module-level default store (used by Streamlit session state)
_default_store = MemoryStore("default")


def add_message(role: str, content: str, store: MemoryStore = None):
    (store or _default_store).add(role, content)


def get_memory(store: MemoryStore = None) -> List[Dict]:
    return (store or _default_store).get_history()


def get_display(store: MemoryStore = None) -> List[Dict]:
    return (store or _default_store).get_display()