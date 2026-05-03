"""Query service: text, image, and geographic similarity retrieval.

The CLI service publishes ``query.submitted`` events with one of three
``query_type`` values:

* ``"text"``   — embed the text and rank image / object vectors by cosine
* ``"image"``  — fetch the stored image vector and rank by cosine
* ``"geo"``    — rank image entries by haversine distance from a point

In every case, the query service emits ``query.completed`` with enriched
results that pull labels, source, and location back from the annotation
document. The caller (CLI service) listens on ``query.completed`` and stores
the result keyed by ``query_id``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from image_system.common.broker import Broker
from image_system.common.events import Event
from image_system.common.geo import GeoPoint
from image_system.common.idempotency import ProcessedEventTracker
from image_system.common.topics import QUERY_COMPLETED, QUERY_SUBMITTED
from image_system.services.embedding import EmbeddingService
from image_system.services.repositories import InMemoryAnnotationRepository
from image_system.services.vector_index import VectorIndexService


@dataclass
class QueryService:
    broker: Broker
    vector_index_service: VectorIndexService
    annotation_repository: InMemoryAnnotationRepository
    embedding_service: EmbeddingService
    producer_name: str = "query-service"
    tracker: ProcessedEventTracker = field(default_factory=ProcessedEventTracker)

    def start(self) -> None:
        self.broker.subscribe(QUERY_SUBMITTED, self.handle_query_submitted)

    # -------------------------------------------------------------- handler

    def handle_query_submitted(self, event: Event) -> None:
        if not self.tracker.should_process(event.event_id):
            return

        payload = event.payload
        query_type = payload["query_type"]
        target = payload.get("target", "image")
        top_k = int(payload.get("top_k", 3))

        try:
            if query_type == "text":
                query_vector = self.embedding_service.embed_text(payload["text"])
                matches = self.vector_index_service.search(query_vector, target=target, top_k=top_k)
            elif query_type == "image":
                image_id = payload["image_id"]
                query_vector = self.vector_index_service.get_image_vector(image_id)
                if query_vector is None:
                    raise ValueError(f"image vector missing for {image_id}")
                matches = self.vector_index_service.search(query_vector, target=target, top_k=top_k)
            elif query_type == "geo":
                point = GeoPoint(lat=float(payload["lat"]), lng=float(payload["lng"]))
                radius_km = float(payload.get("radius_km", 50.0))
                matches = self.vector_index_service.search_geo(
                    point, radius_km=radius_km, top_k=top_k
                )
            else:
                raise ValueError(f"unsupported query type: {query_type}")
        except Exception as exc:  # noqa: BLE001
            # Robustness: the CLI sees an empty result with an explicit error
            # rather than the broker receiving a thrown exception.
            self._publish_completed(
                payload=payload,
                query_type=query_type,
                target=target,
                matches=[],
                error=str(exc),
                source_event_id=event.event_id,
            )
            return

        enriched = [self._enrich_match(match, query_type=query_type) for match in matches]
        self._publish_completed(
            payload=payload,
            query_type=query_type,
            target=target if query_type != "geo" else "image",
            matches=enriched,
            error=None,
            source_event_id=event.event_id,
        )

    # ----------------------------------------------------------- internals

    def _publish_completed(
        self,
        *,
        payload: dict[str, Any],
        query_type: str,
        target: str,
        matches: list[dict[str, Any]],
        error: str | None,
        source_event_id: str,
    ) -> None:
        completed_payload: dict[str, Any] = {
            "query_id": payload["query_id"],
            "query_type": query_type,
            "target": target,
            "matches": matches,
        }
        if error is not None:
            completed_payload["error"] = error
        completed_event = Event.new(
            topic=QUERY_COMPLETED,
            producer=self.producer_name,
            payload=completed_payload,
            metadata={"source_event_id": source_event_id},
        )
        self.broker.publish(completed_event)

    def _enrich_match(self, match: dict[str, Any], *, query_type: str) -> dict[str, Any]:
        document = self.annotation_repository.get(match["image_id"])
        enriched: dict[str, Any] = {
            "image_id": match["image_id"],
            "entity_type": match.get("entity_type", "image"),
            "labels": [obj["label"] for obj in document["objects"]] if document else [],
            "source": document["source"] if document else None,
            "location": (document or {}).get("location"),
        }
        if "score" in match:
            enriched["score"] = round(float(match["score"]), 4)
        if "distance_km" in match:
            enriched["distance_km"] = round(float(match["distance_km"]), 4)
        if match.get("entity_type") == "object":
            enriched["object_id"] = match.get("object_id")
            enriched["label"] = match.get("label")
            enriched["bbox"] = match.get("bbox")
        return enriched
