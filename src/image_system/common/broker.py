"""Broker abstractions used by services and tests.

Two implementations live in this package:

* :class:`InMemoryBroker` — synchronous, deterministic, used for unit tests
  and local development.
* :class:`RedisPubSubBroker` (in :mod:`image_system.adapters.redis_runtime`)
  — talks to Redis Cloud / redis.io. The interface defined here is the
  contract both implementations satisfy.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Protocol

from image_system.common.events import Event, EventValidationError


EventHandler = Callable[[Event], None]


class Broker(Protocol):
    def publish(self, event: Event) -> None: ...
    def subscribe(self, topic: str, handler: EventHandler) -> None: ...


@dataclass
class DeadLetterRecord:
    reason: str
    raw_event: Any


@dataclass
class InMemoryBroker:
    """Synchronous broker that delivers events on :meth:`publish`.

    Properties:

    * Delivery order matches publication order per topic.
    * If a subscriber raises, the broker captures the failure in
      ``handler_failures`` instead of propagating it. This implements the
      *robustness* guarantee — one bad subscriber must not crash the others.
    * :meth:`publish_raw` accepts a raw dict and routes malformed events to
      the dead-letter queue.
    """

    subscriptions: dict[str, list[EventHandler]] = field(default_factory=lambda: defaultdict(list))
    published_events: list[Event] = field(default_factory=list)
    dead_letters: list[DeadLetterRecord] = field(default_factory=list)
    handler_failures: list[tuple[str, str]] = field(default_factory=list)
    swallow_handler_errors: bool = True

    def publish(self, event: Event) -> None:
        self.published_events.append(event)
        for handler in list(self.subscriptions[event.topic]):
            try:
                handler(event)
            except Exception as exc:  # noqa: BLE001 — defensive isolation
                self.handler_failures.append((event.event_id, repr(exc)))
                if not self.swallow_handler_errors:
                    raise

    def publish_raw(self, raw: Any) -> None:
        """Robustness path: parse a raw payload and DLQ if it cannot be validated."""
        try:
            event = Event.from_dict(raw) if isinstance(raw, dict) else None
            if event is None:
                raise EventValidationError("raw event must be a dict")
        except (EventValidationError, KeyError, TypeError) as exc:
            self.reject(raw, reason=str(exc))
            return
        self.publish(event)

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        self.subscriptions[topic].append(handler)

    def reject(self, raw_event: Any, reason: str) -> None:
        self.dead_letters.append(DeadLetterRecord(reason=reason, raw_event=raw_event))


@dataclass
class BufferingBroker:
    """Broker that buffers publishes until :meth:`flush` is called.

    Used to simulate *delayed delivery* and *subscriber downtime* in tests:
    subscribers register before publish, but no handler is called until the
    test explicitly flushes. This still passes the ``Broker`` protocol.
    """

    subscriptions: dict[str, list[EventHandler]] = field(default_factory=lambda: defaultdict(list))
    pending: list[Event] = field(default_factory=list)
    delivered_events: list[Event] = field(default_factory=list)
    _lock: Lock = field(default_factory=Lock)

    @property
    def published_events(self) -> list[Event]:
        # Compatibility shim with the InMemoryBroker for tests/CLI introspection.
        return list(self.pending) + list(self.delivered_events)

    def publish(self, event: Event) -> None:
        with self._lock:
            self.pending.append(event)

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        with self._lock:
            self.subscriptions[topic].append(handler)

    def flush(self, *, drop_event_ids: set[str] | None = None) -> int:
        """Deliver buffered events; optionally drop a subset to simulate loss."""
        drop_event_ids = drop_event_ids or set()
        with self._lock:
            pending = list(self.pending)
            self.pending.clear()
        delivered = 0
        for event in pending:
            if event.event_id in drop_event_ids:
                continue
            self.delivered_events.append(event)
            for handler in list(self.subscriptions.get(event.topic, [])):
                try:
                    handler(event)
                    delivered += 1
                except Exception:  # pragma: no cover — same isolation as InMemoryBroker
                    pass
        return delivered
