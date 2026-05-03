"""Tests for the FAISS-backed vector repository (skipped if faiss missing)."""

from __future__ import annotations

import unittest

try:
    import faiss  # type: ignore  # noqa: F401
    import numpy  # type: ignore  # noqa: F401
    FAISS_AVAILABLE = True
except Exception:  # pragma: no cover
    FAISS_AVAILABLE = False


@unittest.skipUnless(FAISS_AVAILABLE, "faiss-cpu / numpy not installed")
class FaissRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        from image_system.adapters.faiss_repository import FaissVectorIndexRepository

        self.repo = FaissVectorIndexRepository(dimensions=4)
        # Two image entries pointing in different directions, so cosine
        # similarity ranks them deterministically.
        self.repo.upsert_entry({
            "entry_id": "image::img_a",
            "entity_type": "image",
            "image_id": "img_a",
            "label": "cat",
            "vector": [1.0, 0.0, 0.0, 0.0],
            "location": {"type": "Point", "coordinates": [-71.10, 42.35]},
        })
        self.repo.upsert_entry({
            "entry_id": "image::img_b",
            "entity_type": "image",
            "image_id": "img_b",
            "label": "dog",
            "vector": [0.0, 1.0, 0.0, 0.0],
            "location": {"type": "Point", "coordinates": [-122.4, 37.77]},
        })

    def test_search_ranks_aligned_vector_first(self) -> None:
        results = self.repo.search([1.0, 0.0, 0.0, 0.0], target="image", top_k=2)
        self.assertEqual(results[0]["image_id"], "img_a")
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_geo_search_is_radius_bounded(self) -> None:
        from image_system.common.geo import GeoPoint

        results = self.repo.search_geo(
            GeoPoint(lat=42.35, lng=-71.10), radius_km=20.0, top_k=5
        )
        self.assertEqual([r["image_id"] for r in results], ["img_a"])

    def test_remove_image_removes_all_entries(self) -> None:
        removed = self.repo.remove_image("img_a")
        self.assertEqual(removed, 1)
        ids = {e["image_id"] for e in self.repo.entries}
        self.assertEqual(ids, {"img_b"})


if __name__ == "__main__":
    unittest.main()
