"""Deterministic test event generator with replay and failure injection helpers.

This module implements the *Event Generator* on the slides. It is the source
of truth for unit-test inputs. It supports:

* deterministic mode (seeded RNG) so tests are reproducible
* replay mode (re-emit a prior list of events without mutation)
* duplicate injection (idempotency tests)
* malformed-event injection (robustness tests)
* late / out-of-order delivery (eventual consistency tests)
* subscriber-downtime simulation via the buffering broker
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Iterable

from image_system.common.events import Event
from image_system.common.geo import GeoPoint
from image_system.common.topics import IMAGE_SUBMITTED


_DEFAULT_LOCATIONS: tuple[tuple[float, float], ...] = (
    (42.3505, -71.1054),   # Boston University
    (40.7128, -74.0060),   # NYC
    (37.7749, -122.4194),  # San Francisco
    (47.6062, -122.3321),  # Seattle
)


@dataclass
class EventGenerator:
    seed: int = 530
    producer: str = "event-generator"

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # ----------------------------------------------------- happy-path emitters

    def image_submitted(
        self,
        image_id: str | None = None,
        *,
        location: GeoPoint | None = None,
    ) -> Event:
        suffix = image_id or f"img_{self._rng.randint(1000, 9999)}"
        loc = location or GeoPoint(*self._rng.choice(_DEFAULT_LOCATIONS))
        return Event.new(
            topic=IMAGE_SUBMITTED,
            producer=self.producer,
            payload={
                "image_id": suffix,
                "path": f"images/{suffix}.jpg",
                "source": f"camera_{self._rng.choice(['A', 'B', 'C'])}",
                "location": loc.to_geojson(),
            },
        )

    # --------------------------------------------------- fault-injection helpers

    def duplicate_of(self, event: Event) -> Event:
        """Return a byte-for-byte duplicate (same event_id) — idempotency probe."""
        return Event.from_dict(event.to_dict())

    def malformed_missing_payload(self, event: Event) -> dict[str, Any]:
        raw = event.to_dict()
        raw.pop("payload", None)
        return raw

    def malformed_unknown_topic(self, event: Event) -> dict[str, Any]:
        raw = event.to_dict()
        raw["topic"] = "bogus.topic"
        return raw

    def replay(self, events: Iterable[Event]) -> list[Event]:
        """Round-trip events through ``to_dict``/``from_dict`` to prove serializability."""
        return [Event.from_dict(event.to_dict()) for event in events]

    def shuffle(self, events: Iterable[Event]) -> list[Event]:
        """Deterministic shuffle to simulate out-of-order delivery."""
        items = list(events)
        self._rng.shuffle(items)
        return items
