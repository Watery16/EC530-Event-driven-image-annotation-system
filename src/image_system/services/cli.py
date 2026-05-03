"""CLI-facing facade for uploads, queries, and corrections.

This is *not* the argparse entry point — that lives in
:mod:`image_system.cli`. ``CLIService`` is the programmatic surface that the
CLI binary, the demo script, and the tests all share. It hides the
event-bus mechanics behind plain method calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from image_system.common.broker import Broker
from image_system.common.events import Event
from image_system.common.topics import (
    ANNOTATION_CORRECTED,
    QUERY_COMPLETED,
    QUERY_SUBMITTED,
)
from image_system.services.upload import UploadService


@dataclass
class CLIService:
    broker: Broker
    upload_service: UploadService
    producer_name: str = "cli-service"
    completed_queries: dict[str, dict[str, Any]] = field(default_factory=dict)

    def start(self) -> None:
        self.broker.subscribe(QUERY_COMPLETED, self.handle_query_completed)

    # --------------------------------------------------------------- upload

    def upload_image(
        self,
        *,
        image_id: str,
        path: str,
        source: str,
        camera: str | None = None,
        location: Any = None,
    ) -> Event:
        return self.upload_service.submit_image(
            image_id=image_id,
            path=path,
            source=source,
            camera=camera,
            location=location,
        )

    # ---------------------------------------------------------------- query

    def search_text(self, text: str, *, target: str = "image", top_k: int = 3) -> dict[str, Any]:
        return self._submit_query(
            payload={
                "query_type": "text",
                "text": text,
                "target": target,
                "top_k": top_k,
            }
        )

    def search_by_image(self, image_id: str, *, target: str = "image", top_k: int = 3) -> dict[str, Any]:
        return self._submit_query(
            payload={
                "query_type": "image",
                "image_id": image_id,
                "target": target,
                "top_k": top_k,
            }
        )

    def search_geo(
        self,
        *,
        lat: float,
        lng: float,
        radius_km: float = 50.0,
        top_k: int = 3,
    ) -> dict[str, Any]:
        return self._submit_query(
            payload={
                "query_type": "geo",
                "lat": float(lat),
                "lng": float(lng),
                "radius_km": float(radius_km),
                "top_k": top_k,
            }
        )

    # ------------------------------------------------------------ correct

    def correct_annotation(
        self,
        *,
        image_id: str,
        object_edits: list[dict[str, Any]] | None = None,
        notes: list[str] | None = None,
        status: str = "corrected",
    ) -> Event:
        event = Event.new(
            topic=ANNOTATION_CORRECTED,
            producer="review-service",
            payload={
                "image_id": image_id,
                "object_edits": object_edits or [],
                "notes": notes or [],
                "status": status,
            },
        )
        self.broker.publish(event)
        return event

    # ---------------------------------------------------------- internals

    def _submit_query(self, *, payload: dict[str, Any]) -> dict[str, Any]:
        query_id = f"qry_{uuid4().hex[:10]}"
        event = Event.new(
            topic=QUERY_SUBMITTED,
            producer=self.producer_name,
            payload={**payload, "query_id": query_id},
        )
        self.broker.publish(event)
        return self.completed_queries.get(query_id, {"query_id": query_id, "matches": []})

    def handle_query_completed(self, event: Event) -> None:
        self.completed_queries[event.payload["query_id"]] = event.payload
