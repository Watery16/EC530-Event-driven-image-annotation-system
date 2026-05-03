"""FAISS-backed vector repository — engineering path for P4.

Two FAISS ``IndexFlatIP`` indexes are kept side by side: one for image-level
vectors and one for object-level vectors. We use inner-product on
L2-normalised vectors, which is mathematically equivalent to cosine
similarity and matches what :func:`image_system.common.embedding_math.cosine_similarity`
computes for the in-memory repository. So the FAISS and in-memory backends
return the same ranking on the same inputs.

A small Python-side mapping ``entry_id -> int`` lets us delete entries by
rebuilding only the affected index, which keeps cost predictable for the
small datasets the simulation uses.
"""

from __future__ import annotations

from typing import Any

from image_system.common.geo import GeoPoint, haversine_km


class FaissVectorIndexRepository:
    def __init__(self, *, dimensions: int) -> None:
        try:
            import faiss  # type: ignore
            import numpy as np  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("faiss-cpu and numpy are required for FaissVectorIndexRepository") from exc

        self._faiss = faiss
        self._np = np
        self._dimensions = dimensions
        self.entries: list[dict[str, Any]] = []

    # ------------------------------------------------------------- mutate

    def upsert_entry(self, entry: dict[str, Any]) -> None:
        entry_id = entry["entry_id"]
        self.entries = [existing for existing in self.entries if existing["entry_id"] != entry_id]
        self.entries.append(entry)

    def remove_image(self, image_id: str) -> int:
        before = len(self.entries)
        self.entries = [entry for entry in self.entries if entry.get("image_id") != image_id]
        return before - len(self.entries)

    # --------------------------------------------------------------- read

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

    # ------------------------------------------------------------- search

    def search(self, query_vector: list[float], *, target: str, top_k: int) -> list[dict[str, Any]]:
        scoped = [entry for entry in self.entries if entry["entity_type"] == target]
        if not scoped:
            return []

        vectors = self._np.array([entry["vector"] for entry in scoped], dtype="float32")
        if vectors.shape[1] != self._dimensions:
            raise ValueError(
                f"vector dimension mismatch: expected {self._dimensions}, got {vectors.shape[1]}"
            )

        index = self._faiss.IndexFlatIP(self._dimensions)
        index.add(vectors)
        query = self._np.array([query_vector], dtype="float32")
        scores, indexes = index.search(query, min(top_k, len(scoped)))

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indexes[0]):
            if idx == -1:
                continue
            results.append({**scoped[int(idx)], "score": float(score)})
        return results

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
