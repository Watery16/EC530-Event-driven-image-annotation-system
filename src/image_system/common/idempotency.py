"""Helpers for enforcing idempotent event handling.

Each subscriber wraps its handler with a :class:`ProcessedEventTracker` so
duplicate `event_id`s — whether produced by the event generator's
fault-injection helpers or by an at-least-once broker — never produce
duplicate state. This is the *idempotency* guarantee from the slides.
"""

from __future__ import annotations

from threading import Lock


class ProcessedEventTracker:
    """Tracks processed event IDs to prevent duplicate state changes.

    Thread-safe so the same tracker can be shared between the synchronous
    in-memory broker and a background Redis worker thread.
    """

    def __init__(self) -> None:
        self._processed: set[str] = set()
        self._lock = Lock()

    def mark_processed(self, event_id: str) -> None:
        with self._lock:
            self._processed.add(event_id)

    def has_processed(self, event_id: str) -> bool:
        with self._lock:
            return event_id in self._processed

    def should_process(self, event_id: str) -> bool:
        """Atomically claim `event_id`; returns False on the second call."""
        with self._lock:
            if event_id in self._processed:
                return False
            self._processed.add(event_id)
            return True

    def reset(self) -> None:
        with self._lock:
            self._processed.clear()

    @property
    def processed_count(self) -> int:
        with self._lock:
            return len(self._processed)
