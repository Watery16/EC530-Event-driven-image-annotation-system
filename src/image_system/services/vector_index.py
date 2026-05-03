"""Vector index service: the *sole owner* of similarity-search state.

Subscribes to:

* ``embedding.created`` — to upsert image-level + object-level vectors and
  store the per-image GeoJSON location alongside the image entry. The image
  entry's location enables the geo query path.
* ``annotation.corrected`` — to refresh stale entries when a label changes.
  We delete and re-upsert by ``image_id`` so old object vectors with the old
  label do not pollute the index.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from image_system.common.broker import Broker
from image_system.common.events import Event
from image_system.common.geo import GeoPoint
from image_system.common.idempotency import ProcessedEventTracker
from image_system.common.topics import (
    ANNOTATION_CORRECTED,
    EMBEDDING_CREATED,
)
from image_system.services.repositories import (
    InMemoryAnnotationRepository,
    InMemoryVectorIndexRepository,
)


@dataclass
class VectorIndexService:
    broker: Broker
    vector_repository: InMemoryVectorIndexRepository
    annotation_repository: InMemoryAnnotationRepository
    producer_name: str = "vector-index-service"
    tracker: ProcessedEventTracker = field(default_factory=ProcessedEventTracker)
    correction_tracker: ProcessedEventTracker = field(default_factory=ProcessedEventTracker)

    def start(self) -> None:
        self.broker.subscribe(EMBEDDING_CREATED, self.handle_embedding_created)
        self.broker.subscribe(ANNOTATION_CORRECTED, self.handle_annotation_corrected)

    # ----------------------------------------------------- embedding.created

    def handle_embedding_created(self, event: Event) -> None:
        if not self.tracker.should_process(event.event_id):
            return

        payload = event.payload
        image_id = payload["image_id"]
        document = self.annotation_repository.get(image_id)
        if document is None:
            # Robustness: late embedding before the document landed; drop.
            return

        # Replacing all entries for the image keeps the index in sync after
        # corrections rename or remove labels.
        self.vector_repository.remove_image(image_id)

        image_entry: dict[str, Any] = {
            "entry_id": f"image::{image_id}",
            "entity_type": "image",
            "image_id": image_id,
            "label": ",".join(obj["label"] for obj in document["objects"]),
            "vector": payload["image_embedding"],
        }
        location = payload.get("location") or document.get("location")
        if location:
            image_entry["location"] = location
        self.vector_repository.upsert_entry(image_entry)

        for object_embedding in payload["object_embeddings"]:
            self.vector_repository.upsert_entry(
                {
                    "entry_id": f"object::{object_embedding['object_id']}",
                    "entity_type": "object",
                    "image_id": image_id,
                    "object_id": object_embedding["object_id"],
                    "label": object_embedding["label"],
                    "bbox": object_embedding["bbox"],
                    "vector": object_embedding["vector"],
                    "location": location,
                }
            )

    # -------------------------------------------------- annotation.corrected

    def handle_annotation_corrected(self, event: Event) -> None:
        # The vector index does not need to act on the correction event itself —
        # the annotation service re-emits ``annotation.stored``, which triggers
        # the embedding service, which re-emits ``embedding.created`` (handled
        # above). We track the event id only for observability/replay safety.
        self.correction_tracker.should_process(event.event_id)

    # ------------------------------------------------------------- search

    def search(self, query_vector: list[float], *, target: str, top_k: int) -> list[dict[str, Any]]:
        return self.vector_repository.search(query_vector, target=target, top_k=top_k)

    def search_geo(self, point: GeoPoint, *, radius_km: float, top_k: int) -> list[dict[str, Any]]:
        if not hasattr(self.vector_repository, "search_geo"):
            return []
        return self.vector_repository.search_geo(point, radius_km=radius_km, top_k=top_k)

    def get_image_vector(self, image_id: str) -> list[float] | None:
        return self.vector_repository.get_image_vector(image_id)
