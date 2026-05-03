"""Tests for the Mongo annotation repository using a hand-rolled fake client.

We use a tiny in-Python stub that implements just the methods the repository
calls (``replace_one``, ``find_one``, ``find``, ``aggregate``, ``create_index``).
This proves the call shape is correct without spinning up MongoDB.
"""

from __future__ import annotations

import unittest

try:
    import pymongo  # noqa: F401
    PYMONGO_AVAILABLE = True
except Exception:  # pragma: no cover
    PYMONGO_AVAILABLE = False


class _FakeCursor(list):
    def sort(self, *_args, **_kwargs):
        return self


class _FakeCollection:
    def __init__(self) -> None:
        self.documents: dict[str, dict] = {}
        self.indexes: list[tuple[list, bool | None]] = []
        self.aggregations: list[list] = []

    def create_index(self, keys, *, unique: bool = False, **_kwargs) -> str:
        self.indexes.append((list(keys), unique))
        return "ok"

    def replace_one(self, filt: dict, document: dict, *, upsert: bool = False) -> None:
        image_id = filt["image_id"]
        if image_id in self.documents or upsert:
            self.documents[image_id] = dict(document)

    def find_one(self, filt: dict, projection: dict | None = None) -> dict | None:
        document = self.documents.get(filt.get("image_id"))
        if document is None:
            return None
        out = dict(document)
        if projection and "_id" in projection and projection["_id"] == 0:
            out.pop("_id", None)
        return out

    def find(self, _filt: dict, projection: dict | None = None) -> _FakeCursor:
        return _FakeCursor([dict(d) for d in self.documents.values()])

    def aggregate(self, pipeline) -> list[dict]:
        # Trivial fake: ignore the geo math, return docs unchanged.
        self.aggregations.append(pipeline)
        return [dict(d, distance_m=0.0) for d in self.documents.values()]


class _FakeDatabase:
    def __init__(self) -> None:
        self._collections: dict[str, _FakeCollection] = {}

    def __getitem__(self, name: str) -> _FakeCollection:
        return self._collections.setdefault(name, _FakeCollection())


class _FakeMongoClient:
    def __init__(self, *_args, **_kwargs) -> None:
        self._dbs: dict[str, _FakeDatabase] = {}

    def __getitem__(self, name: str) -> _FakeDatabase:
        return self._dbs.setdefault(name, _FakeDatabase())


@unittest.skipUnless(PYMONGO_AVAILABLE, "pymongo not installed")
class MongoAnnotationRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        from image_system.adapters.mongo_repository import MongoAnnotationRepository

        self.repo = MongoAnnotationRepository(
            uri="mongodb://localhost:27017",
            database="ec530",
            collection="annotations",
            client_factory=_FakeMongoClient,
            ensure_indexes=True,
        )

    def test_upsert_and_read_round_trip(self) -> None:
        document = {
            "image_id": "img_42",
            "objects": [{"label": "cat"}],
            "location": {"type": "Point", "coordinates": [-71.10, 42.35]},
        }
        self.repo.upsert("img_42", document)
        loaded = self.repo.get("img_42")
        self.assertEqual(loaded["image_id"], "img_42")
        self.assertEqual(loaded["objects"][0]["label"], "cat")

    def test_indexes_were_created(self) -> None:
        coll = self.repo._collection  # type: ignore[attr-defined]
        index_keys = [keys for keys, _ in coll.indexes]
        self.assertTrue(any(("image_id", 1) in keys for keys in index_keys))
        self.assertTrue(any(("location", "2dsphere") in keys for keys in index_keys))

    def test_near_uses_geonear(self) -> None:
        from image_system.common.geo import GeoPoint

        self.repo.upsert(
            "img_42",
            {
                "image_id": "img_42",
                "location": {"type": "Point", "coordinates": [-71.10, 42.35]},
            },
        )
        result = self.repo.near(GeoPoint(lat=42.35, lng=-71.10), radius_km=10.0)
        self.assertEqual(len(result), 1)
        self.assertIn("distance_km", result[0])


if __name__ == "__main__":
    unittest.main()
