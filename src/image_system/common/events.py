"""Event contracts shared by all services.

Every event flowing across the bus is an instance of :class:`Event`. The
schema is enforced at construction time so malformed events never reach a
service handler. This is the foundation of the *robustness* guarantee.

Schema (all required unless marked optional):

    event_id        : non-empty string, globally unique
    topic           : string, must appear in TOPIC_REGISTRY
    timestamp       : ISO-8601 UTC string
    producer        : non-empty string (service name)
    payload         : dict (topic-specific structure validated by services)
    schema_version  : non-empty string, defaults to "1.0"
    metadata        : dict (causation/correlation IDs, optional)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from image_system.common.topics import VALID_TOPICS


class EventValidationError(ValueError):
    """Raised when an event does not satisfy the shared message contract."""


def utc_now_iso() -> str:
    """Return a UTC ISO-8601 timestamp with `Z` suffix and second precision."""
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


@dataclass(frozen=True)
class Event:
    event_id: str
    topic: str
    timestamp: str
    producer: str
    payload: dict[str, Any]
    schema_version: str = "1.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ dunder

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # ------------------------------------------------------------- constructors

    @classmethod
    def new(
        cls,
        *,
        topic: str,
        producer: str,
        payload: dict[str, Any],
        event_id: str | None = None,
        timestamp: str | None = None,
        metadata: dict[str, Any] | None = None,
        schema_version: str = "1.0",
    ) -> "Event":
        event = cls(
            event_id=event_id or f"evt_{uuid4().hex[:12]}",
            topic=topic,
            timestamp=timestamp or utc_now_iso(),
            producer=producer,
            payload=payload,
            schema_version=schema_version,
            metadata=metadata or {},
        )
        event.validate()
        return event

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Event":
        try:
            event = cls(
                event_id=raw["event_id"],
                topic=raw["topic"],
                timestamp=raw["timestamp"],
                producer=raw["producer"],
                payload=raw["payload"],
                schema_version=raw.get("schema_version", "1.0"),
                metadata=raw.get("metadata", {}),
            )
        except KeyError as exc:
            raise EventValidationError(f"missing required field: {exc.args[0]}") from exc
        event.validate()
        return event

    # ----------------------------------------------------------------- validate

    def validate(self) -> None:
        if not self.event_id or not isinstance(self.event_id, str):
            raise EventValidationError("event_id must be a non-empty string")
        if self.topic not in VALID_TOPICS:
            raise EventValidationError(f"unknown topic: {self.topic}")
        if not self.timestamp or not isinstance(self.timestamp, str):
            raise EventValidationError("timestamp must be a non-empty ISO string")
        if not self.producer or not isinstance(self.producer, str):
            raise EventValidationError("producer must be a non-empty string")
        if not isinstance(self.payload, dict):
            raise EventValidationError("payload must be a dictionary")
        if not isinstance(self.metadata, dict):
            raise EventValidationError("metadata must be a dictionary")
        if not isinstance(self.schema_version, str) or not self.schema_version:
            raise EventValidationError("schema_version must be a non-empty string")
