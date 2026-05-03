"""Embedding service: simulated image-level and object-level vector generator.

This is the *P3 — simulation of image processing / embeddings* component, and
it is also where latitude/longitude becomes part of the embedding signal.

Image embedding tokens (mean-pooled, then L2-normalised):

    [source, camera, model_version, label_1, ..., label_N,
     geo_lat_<lat_cell>, geo_lng_<lng_cell>, geo_cell_<lat>_<lng>]

Object embedding tokens (mean-pooled, then L2-normalised):

    [label, source, x1//10, y1//10, x2//10, y2//10]

The geo tokens snap coordinates to a coarse grid. After mean-pooling and
L2 normalisation, two images at the *same* location with similar object sets
land near each other in cosine space, but distance-only similarity must go
through the geo path on the vector index, not the cosine path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from image_system.common.broker import Broker
from image_system.common.embedding_math import DeterministicEmbedder
from image_system.common.events import Event
from image_system.common.geo import GeoPoint, geo_tokens
from image_system.common.idempotency import ProcessedEventTracker
from image_system.common.topics import ANNOTATION_STORED, EMBEDDING_CREATED
from image_system.services.repositories import InMemoryAnnotationRepository


@dataclass
class EmbeddingService:
    broker: Broker
    annotation_repository: InMemoryAnnotationRepository
    embedder: DeterministicEmbedder = field(default_factory=DeterministicEmbedder)
    producer_name: str = "embedding-service"
    embedding_model: str = "deterministic-embedder-v1"
    tracker: ProcessedEventTracker = field(default_factory=ProcessedEventTracker)

    def start(self) -> None:
        self.broker.subscribe(ANNOTATION_STORED, self.handle_annotation_stored)

    def handle_annotation_stored(self, event: Event) -> None:
        if not self.tracker.should_process(event.event_id):
            return

        image_id = event.payload["image_id"]
        document = self.annotation_repository.get(image_id)
        if document is None:
            # Robustness: emit nothing rather than crash; the reviewer/replay
            # will retrigger when the document lands.
            return

        image_embedding = self._embed_image(document)
        object_embeddings = [self._embed_object(document, obj) for obj in document["objects"]]

        embedding_event = Event.new(
            topic=EMBEDDING_CREATED,
            producer=self.producer_name,
            payload={
                "image_id": image_id,
                "image_embedding": image_embedding,
                "object_embeddings": object_embeddings,
                "embedding_model": self.embedding_model,
                "location": document.get("location"),
            },
            metadata={"source_event_id": event.event_id},
        )
        self.broker.publish(embedding_event)

    # -------------------------------------------------------------- public

    def embed_text(self, text: str) -> list[float]:
        return self.embedder.embed_text(text)

    def embed_object_query(self, label: str) -> list[float]:
        return self.embedder.embed_tokens([label])

    # ---------------------------------------------------------- internals

    def _embed_image(self, document: dict[str, Any]) -> list[float]:
        tokens = [document["source"], document["camera"], document["model_version"]]
        tokens.extend(obj["label"] for obj in document["objects"])
        location = document.get("location")
        if location:
            try:
                tokens.extend(geo_tokens(GeoPoint.from_geojson(location)))
            except Exception:  # noqa: BLE001
                pass
        return self.embedder.embed_tokens(tokens)

    def _embed_object(self, document: dict[str, Any], obj: dict[str, Any]) -> dict[str, Any]:
        bbox_tokens = [str(int(value) // 10) for value in obj["bbox"]]
        vector = self.embedder.embed_tokens([obj["label"], document["source"], *bbox_tokens])
        return {
            "object_id": obj["object_id"],
            "label": obj["label"],
            "bbox": obj["bbox"],
            "confidence": obj.get("confidence"),
            "vector": vector,
        }
