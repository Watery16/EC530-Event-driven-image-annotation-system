"""Tests for the Redis pub-sub broker using a fake Redis client.

We do not need a real Redis server to exercise the broker logic — we just
need an object that implements ``publish``, ``pubsub``, and ``get_message``.
The fake here is a few dozen lines of plain Python.
"""

from __future__ import annotations

import json
import unittest
from collections import defaultdict
from typing import Any
from unittest.mock import patch

try:
    import redis  # type: ignore  # noqa: F401
    REDIS_AVAILABLE = True
except Exception:  # pragma: no cover
    REDIS_AVAILABLE = False

from image_system.common.events import Event
from image_system.common.topics import IMAGE_SUBMITTED


class _FakePubSub:
    def __init__(self, store: list[tuple[str, str]]) -> None:
        self._store = store
        self._channels: set[str] = set()
        self._cursor = 0

    def subscribe(self, *channels: str) -> None:
        self._channels.update(channels)

    def get_message(self, *, timeout: float = 0.0) -> dict[str, Any] | None:
        while self._cursor < len(self._store):
            channel, payload = self._store[self._cursor]
            self._cursor += 1
            if channel in self._channels:
                return {"type": "message", "channel": channel, "data": payload}
        return None

    def close(self) -> None:
        self._channels.clear()


class _FakeRedis:
    def __init__(self) -> None:
        self.published: list[tuple[str, str]] = []

    def publish(self, channel: str, payload: str) -> int:
        self.published.append((channel, payload))
        return 1

    def pubsub(self, *, ignore_subscribe_messages: bool = True) -> _FakePubSub:
        return _FakePubSub(self.published)

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        pass


def _fake_factory(*args: Any, **kwargs: Any) -> _FakeRedis:
    return _FakeRedis()


@unittest.skipUnless(REDIS_AVAILABLE, "redis package not installed")
class RedisBrokerTests(unittest.TestCase):
    def setUp(self) -> None:
        from image_system.adapters.redis_runtime import RedisPubSubBroker

        self.broker = RedisPubSubBroker(
            redis_url="redis://localhost:6379/0",
            client_factory=_fake_factory,
        )

    def test_publish_then_poll_dispatches_to_handler(self) -> None:
        seen: list[str] = []

        def handler(event: Event) -> None:
            seen.append(event.event_id)

        self.broker.subscribe(IMAGE_SUBMITTED, handler)
        event = Event.new(
            topic=IMAGE_SUBMITTED,
            producer="upload-service",
            payload={"image_id": "img_redis", "path": "p", "source": "camera_A"},
        )
        self.broker.publish(event)
        self.broker.poll(max_messages=10)
        self.assertEqual(seen, [event.event_id])

    def test_malformed_payload_is_dead_lettered(self) -> None:
        client = self.broker._client  # type: ignore[attr-defined]
        client.publish(IMAGE_SUBMITTED, "{not json")
        self.broker.subscribe(IMAGE_SUBMITTED, lambda _: None)
        self.broker.poll(max_messages=10)
        self.assertEqual(len(self.broker.dead_letters), 1)

    def test_handler_exception_isolated(self) -> None:
        good: list[str] = []

        def angry(_: Event) -> None:
            raise RuntimeError("boom")

        def happy(event: Event) -> None:
            good.append(event.event_id)

        self.broker.subscribe(IMAGE_SUBMITTED, angry)
        self.broker.subscribe(IMAGE_SUBMITTED, happy)
        event = Event.new(
            topic=IMAGE_SUBMITTED,
            producer="upload-service",
            payload={"image_id": "img_iso", "path": "p", "source": "s"},
        )
        self.broker.publish(event)
        self.broker.poll(max_messages=10)
        self.assertEqual(good, [event.event_id])
        self.assertEqual(len(self.broker.dead_letters), 1)


if __name__ == "__main__":
    unittest.main()
