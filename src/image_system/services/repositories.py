"""In-memory repositories used as the default backend.

These mirror the cloud adapters in :mod:`image_system.adapters` exactly, so
flipping ``ANNOTATION_STORE`` / ``VECTOR_STORE`` between ``inmemory`` and
``mongo`` / ``faiss`` requires no changes to the service code that calls
into them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from image_system.common.embedding_math import cosine_similarity
from image_system.common.geo import GeoPoint, haversine_km


# ---------------------------------------------------------------- annotations


@dataclass
class InMemoryAnnotationRepository:
    """Stores annotation documents keyed by image_id."""

    records: dict[str, dict[str, Any]] = field(default_factory=dict)

    def upsert(self, image_id: str, document: dict[str, Any]) -> None:
        self.records[image_id] = document

    def get(self, image_id: str) -> dict[str, Any] | None:
        record = self.records.get(image_id)
        return dict(record) if record else None

    def all(self) -> list[dict[str, Any]]:
        return [dict(record) for record in self.records.values()]

    def near(self, point: GeoPoint, *, radius_km: float, limit: int = 10) -> list[dict[str, Any]]:
        """Linear-scan haversine search; mirrors a Mongo $near query."""
        scored: list[tuple[float, dict[str, Any]]] = []
        for document in self.records.values():
            doc_point = _document_point(document)
            if doc_point is None:
                continue
            distance = haversine_km(point, doc_point)
            if distance <= radius_km:
                scored.append((distance, dict(document)))
        scored.sort(key=lambda pair: pair[0])
        return [
            {**document, "distance_km": round(distance, 4)}
            for distance, document in scored[:limit]
        ]


def _document_point(document: dict[str, Any]) -> GeoPoint | None:
    location = document.get("location")
    if location is None:
        return None
    try:
        return GeoPoint.from_geojson(location)
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------- vectors


@dataclass
class InMemoryVectorIndexRepository:
    """Stores vector index entries and supports text/image/object search.

    Entry shape::

        {
            "entry_id":   "image::img_42" | "object::img_42_obj_cat_0",
            "entity_type": "image" | "object",
            "image_id":   "img_42",
            "object_id":  None | "img_42_obj_cat_0",
            "label":      "cat",
            "bbox":       [...],
            "vector":     [12 floats, normalized],
            "location":   {"type": "Point", "coordinates": [lng, lat]} | None,
        }
    """

    entries: list[dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------- mutate

    def upsert_entry(self, entry: dict[str, Any]) -> None:
        entry_id = entry["entry_id"]
        self.entries = [existing for existing in self.entries if existing["entry_id"] != entry_id]
        self.entries.append(entry)

    def remove_image(self, image_id: str) -> int:
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.get("image_id") != image_id]
        return before - len(self.entries)

    # -------------------------------------------------------------- read

    def get_entry(self, entry_id: str) -> dict[str, Any] | None:
        for entry in self.entries:
            if entry["entry_id"] == entry_id:
                return entry
        return None

    def get_image_vector(self, image_id: str) -> list[float] | None:
        for entry in self.entries:
            if entry["entity_type"] == "image" and entry["image_id"] == image_id:
                return entry["vector"]
        return None

    # ------------------------------------------------------------ search

    def search(self, query_vector: list[float], *, target: str, top_k: int) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []
        for entry in self.entries:
            if entry["entity_type"] != target:
                continue
            score = cosine_similarity(query_vector, entry["vector"])
            scored.append({**entry, "score": score})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:top_k]

    def search_geo(self, point: GeoPoint, *, radius_km: float, top_k: int) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for entry in self.entries:
            if entry["entity_type"] != "image":
                continue
            location = entry.get("location")
            if not location:
                continue
            try:
                entry_point = GeoPoint.from_geojson(location)
            except Exception:  # noqa: BLE001
                continue
            distance = haversine_km(point, entry_point)
            if distance <= radius_km:
                results.append({**entry, "distance_km": distance})
        results.sort(key=lambda item: item["distance_km"])
        return results[:top_k]
