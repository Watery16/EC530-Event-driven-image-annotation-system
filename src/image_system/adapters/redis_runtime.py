"""Redis pub-sub broker — engineering path for P1.

Talks to a real Redis broker (local Docker or Redis Cloud / redis.io). It is
designed so the rest of the pipeline does not need to know whether it is
running on Redis or the in-memory broker:

* ``publish`` JSON-encodes the event and publishes on the topic channel.
* ``subscribe`` registers the handler and subscribes to the channel.
* ``start_worker`` launches a daemon thread that drains messages and dispatches
  them to handlers in subscription order. ``stop_worker`` is a clean shutdown.
* ``poll`` is a synchronous drain useful for unit tests and CLI demos.
* ``inject`` lets tests bypass the network entirely while still exercising the
  same dispatch and idempotency logic.

All connection settings (TLS, AUTH, socket timeouts) are pulled from
:class:`AppConfig` so Redis Cloud just works.
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from typing import Any, Callable, Iterable

from image_system.common.events import Event, EventValidationError

EventHandler = Callable[[Event], None]


class RedisPubSubBroker:
    def __init__(
        self,
        *,
        redis_url: str,
        use_tls: bool = False,
        username: str | None = None,
        password: str | None = None,
        socket_timeout: float = 5.0,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        try:
            import redis
        except ImportError as exc:  # pragma: no cover - exercised when redis missing
            raise RuntimeError("redis is required for RedisPubSubBroker") from exc

        factory = client_factory or redis.Redis.from_url
        kwargs: dict[str, Any] = {
            "decode_responses": True,
            "socket_timeout": socket_timeout,
            "socket_connect_timeout": socket_timeout,
        }
        if username:
            kwargs["username"] = username
        if password:
            kwargs["password"] = password
        if use_tls or redis_url.startswith("rediss://"):
            kwargs["ssl"] = True

        self._client = factory(redis_url, **kwargs)
        self._pubsub = self._client.pubsub(ignore_subscribe_messages=True)
        self._subscriptions: dict[str, list[EventHandler]] = defaultdict(list)
        self._dead_letters: list[tuple[str, Any]] = []
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    # ----------------------------------------------------- publish/subscribe

    def publish(self, event: Event) -> None:
        self._client.publish(event.topic, json.dumps(event.to_dict()))

    def subscribe(self, topic: str, handler: EventHandler) -> None:
        self._subscriptions[topic].append(handler)
        self._pubsub.subscribe(topic)

    def ping(self) -> Any:
        return self._client.ping()

    # ------------------------------------------------------------- drain

    def poll(self, *, max_messages: int = 50, timeout: float = 0.05) -> int:
        """Drain up to ``max_messages`` from Redis and dispatch them.

        Returns the number of *successfully* dispatched events; malformed
        events are routed to the in-process dead-letter list rather than
        propagated, preserving the *robustness* guarantee.
        """
        handled = 0
        for _ in range(max_messages):
            message = self._pubsub.get_message(timeout=timeout)
            if not message:
                break
            try:
                event = Event.from_dict(json.loads(message["data"]))
            except (json.JSONDecodeError, EventValidationError, KeyError, TypeError) as exc:
                self._dead_letters.append((str(exc), message.get("data")))
                continue
            self._dispatch(event)
            handled += 1
        return handled

    def inject(self, events: Iterable[Event]) -> int:
        """Test-only: dispatch already-decoded events without touching Redis."""
        delivered = 0
        for event in events:
            self._dispatch(event)
            delivered += 1
        return delivered

    @property
    def dead_letters(self) -> list[tuple[str, Any]]:
        return list(self._dead_letters)

    # --------------------------------------------------------------- worker

    def start_worker(self, *, poll_timeout: float = 0.1) -> None:
        """Launch a daemon thread that calls ``poll`` until ``stop_worker``."""
        if self._worker_thread and self._worker_thread.is_alive():
            return

        self._stop_event.clear()

        def loop() -> None:
            while not self._stop_event.is_set():
                self.poll(timeout=poll_timeout)

        self._worker_thread = threading.Thread(
            target=loop, name="redis-broker-worker", daemon=True
        )
        self._worker_thread.start()

    def stop_worker(self, *, join_timeout: float = 1.0) -> None:
        self._stop_event.set()
        if self._worker_thread:
            self._worker_thread.join(timeout=join_timeout)
            self._worker_thread = None

    def run_forever(self) -> None:  # pragma: no cover - blocking helper
        self.start_worker()
        try:
            self._stop_event.wait()
        finally:
            self.stop_worker()

    def close(self) -> None:
        self.stop_worker()
        try:
            self._pubsub.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._client.close()
        except Exception:  # noqa: BLE001
            pass

    # --------------------------------------------------------------- helper

    def _dispatch(self, event: Event) -> None:
        for handler in list(self._subscriptions.get(event.topic, [])):
            try:
                handler(event)
            except Exception as exc:  # noqa: BLE001
                self._dead_letters.append((repr(exc), event.to_dict()))
