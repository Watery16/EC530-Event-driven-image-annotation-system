"""MongoDB-backed annotation repository — engineering path for P2.

Designed for both local MongoDB and MongoDB Atlas (``mongodb+srv://``):

* The connection string carries TLS configuration when needed; we only have
  to pass through ``app_name`` and a server-selection timeout.
* On construction we ensure a unique index on ``image_id`` (so accidental
  duplicate writes still produce a single document) and a ``2dsphere`` index
  on ``location`` (so geographic queries can use ``$near``).
* ``near`` uses the proper ``$geoNear`` aggregation stage so the database does
  the haversine work, matching the in-memory repository's API.
"""

from __future__ import annotations

from typing import Any, Callable

from image_system.common.geo import GeoPoint, haversine_km


class MongoAnnotationRepository:
    def __init__(
        self,
        *,
        uri: str,
        database: str,
        collection: str,
        app_name: str = "ec530-event-driven-image-system",
        server_selection_timeout_ms: int = 5000,
        client_factory: Callable[..., Any] | None = None,
        ensure_indexes: bool = True,
    ) -> None:
        try:
            from pymongo import MongoClient
            from pymongo import ASCENDING, GEOSPHERE
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("pymongo is required for MongoAnnotationRepository") from exc

        factory = client_factory or MongoClient
        client = factory(
            uri,
            appname=app_name,
            serverSelectionTimeoutMS=server_selection_timeout_ms,
        )
        self._collection = client[database][collection]
        if ensure_indexes:
            try:
                self._collection.create_index([("image_id", ASCENDING)], unique=True)
                self._collection.create_index([("location", GEOSPHERE)])
            except Exception:  # noqa: BLE001
                # Index creation can fail on read-only fixtures; we still want
                # to operate without crashing.
                pass

    # ------------------------------------------------------------- mutate

    def upsert(self, image_id: str, document: dict[str, Any]) -> None:
        self._collection.replace_one({"image_id": image_id}, document, upsert=True)

    # --------------------------------------------------------------- read

    def get(self, image_id: str) -> dict[str, Any] | None:
        result = self._collection.find_one({"image_id": image_id}, {"_id": 0})
        return dict(result) if result else None

    def all(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._collection.find({}, {"_id": 0})]

    def near(self, point: GeoPoint, *, radius_km: float, limit: int = 10) -> list[dict[str, Any]]:
        """``$geoNear`` ranked search; falls back to a Python scan if Mongo is offline."""
        try:
            cursor = self._collection.aggregate(
                [
                    {
                        "$geoNear": {
                            "near": point.to_geojson(),
                            "distanceField": "distance_m",
                            "maxDistance": radius_km * 1000.0,
                            "spherical": True,
                            "key": "location",
                        }
                    },
                    {"$limit": int(limit)},
                    {"$project": {"_id": 0}},
                ]
            )
            results: list[dict[str, Any]] = []
            for raw in cursor:
                doc = dict(raw)
                if "distance_m" in doc:
                    doc["distance_km"] = round(doc.pop("distance_m") / 1000.0, 4)
                results.append(doc)
            return results
        except Exception:  # noqa: BLE001 - fall through to client-side scan
            return [
                {**document, "distance_km": round(haversine_km(point, GeoPoint.from_geojson(document["location"])), 4)}
                for document in self.all()
                if document.get("location")
                and haversine_km(point, GeoPoint.from_geojson(document["location"])) <= radius_km
            ][:limit]
