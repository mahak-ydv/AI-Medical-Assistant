from threading import Lock
from typing import Dict, List


class InMemoryConversationStore:
    MAX_MESSAGES = 20

    def __init__(self) -> None:
        self._conversations: Dict[str, List[Dict[str, str]]] = {}
        self._lock = Lock()

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        with self._lock:
            return [message.copy() for message in self._conversations.get(session_id, [])]

    def add_exchange(self, session_id: str, user_message: str, assistant_message: str) -> None:
        with self._lock:
            history = self._conversations.setdefault(session_id, [])
            history.extend([
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ])
            del history[:-self.MAX_MESSAGES]
