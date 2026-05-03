"""Geographic helpers used by lat/long-aware image processing simulation.

The system treats geographic location as a first-class signal:

* Each image carries an optional `(lat, long)` tuple captured at upload.
* The annotation document stores it as GeoJSON (`{"type":"Point","coordinates":[lng,lat]}`)
  so that MongoDB can build a `2dsphere` index when the cloud backend is used.
* The embedding service folds the location into the deterministic image
  embedding so that nearby images push toward each other in cosine space.
* The vector index also carries a parallel geo store, which the query service
  can use to answer pure geographic queries (top-k by haversine distance).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

EARTH_RADIUS_KM = 6371.0088


class GeoValidationError(ValueError):
    """Raised when latitude or longitude are outside the valid range."""


@dataclass(frozen=True)
class GeoPoint:
    """A latitude/longitude point validated against WGS-84 ranges."""

    lat: float
    lng: float

    def __post_init__(self) -> None:  # noqa: D401 - dataclass hook
        if not (-90.0 <= float(self.lat) <= 90.0):
            raise GeoValidationError(f"latitude out of range: {self.lat}")
        if not (-180.0 <= float(self.lng) <= 180.0):
            raise GeoValidationError(f"longitude out of range: {self.lng}")

    # GeoJSON uses [longitude, latitude] order — preserve that convention so we
    # can hand the dict directly to MongoDB for a 2dsphere index.
    def to_geojson(self) -> dict[str, Any]:
        return {"type": "Point", "coordinates": [float(self.lng), float(self.lat)]}

    @classmethod
    def from_geojson(cls, raw: dict[str, Any]) -> "GeoPoint":
        if not isinstance(raw, dict) or raw.get("type") != "Point":
            raise GeoValidationError(f"not a GeoJSON Point: {raw!r}")
        coords = raw.get("coordinates")
        if not (isinstance(coords, (list, tuple)) and len(coords) == 2):
            raise GeoValidationError(f"GeoJSON Point coordinates must have 2 entries: {coords!r}")
        lng, lat = coords
        return cls(lat=float(lat), lng=float(lng))

    @classmethod
    def maybe(cls, value: Any) -> "GeoPoint | None":
        """Tolerantly parse a GeoPoint, dict, [lng,lat], (lat,lng) — or None."""
        if value is None:
            return None
        if isinstance(value, GeoPoint):
            return value
        if isinstance(value, dict):
            if value.get("type") == "Point":
                return cls.from_geojson(value)
            if "lat" in value and ("lng" in value or "long" in value):
                lng = value.get("lng", value.get("long"))
                return cls(lat=float(value["lat"]), lng=float(lng))
        if isinstance(value, (list, tuple)) and len(value) == 2:
            # default is GeoJSON ordering [lng, lat]
            lng, lat = value
            return cls(lat=float(lat), lng=float(lng))
        raise GeoValidationError(f"cannot parse GeoPoint from {value!r}")


def haversine_km(a: GeoPoint, b: GeoPoint) -> float:
    """Great-circle distance between two points, in kilometres.

    Uses the standard haversine formula:

        a = sin^2(Δφ/2) + cos(φ_1)·cos(φ_2)·sin^2(Δλ/2)
        c = 2·atan2(√a, √(1−a))
        d = R·c

    where φ is latitude in radians, λ is longitude in radians, and R is the
    mean Earth radius. The formula is numerically stable for small distances
    because the squared sines avoid the catastrophic cancellation of the
    spherical-law-of-cosines form.
    """
    lat1 = math.radians(a.lat)
    lat2 = math.radians(b.lat)
    dlat = lat2 - lat1
    dlng = math.radians(b.lng - a.lng)
    h = math.sin(dlat / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, h)))


def geo_tokens(point: GeoPoint, *, precision: int = 1) -> list[str]:
    """Quantised tokens for folding location into deterministic embeddings.

    We snap coordinates to a coarse lat/long grid (default 1° ≈ 111 km cells)
    so two images taken at *similar* locations produce overlapping tokens and
    therefore similar deterministic embeddings, while distant images do not.
    """
    factor = 10 ** precision
    lat_cell = round(point.lat * factor) / factor
    lng_cell = round(point.lng * factor) / factor
    return [
        f"geo_lat_{lat_cell:.{precision}f}",
        f"geo_lng_{lng_cell:.{precision}f}",
        f"geo_cell_{lat_cell:.{precision}f}_{lng_cell:.{precision}f}",
    ]
