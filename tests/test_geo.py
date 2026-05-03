"""GeoPoint, haversine, and lat-long folding into embeddings."""

from __future__ import annotations

import math
import unittest

from image_system.common.embedding_math import cosine_similarity
from image_system.common.geo import (
    GeoPoint,
    GeoValidationError,
    geo_tokens,
    haversine_km,
)


class GeoPointTests(unittest.TestCase):
    def test_valid_geojson_round_trip(self) -> None:
        point = GeoPoint(lat=42.35, lng=-71.10)
        as_json = point.to_geojson()
        self.assertEqual(as_json["type"], "Point")
        self.assertEqual(as_json["coordinates"], [-71.10, 42.35])
        rebuilt = GeoPoint.from_geojson(as_json)
        self.assertEqual(rebuilt, point)

    def test_rejects_out_of_range(self) -> None:
        with self.assertRaises(GeoValidationError):
            GeoPoint(lat=99.0, lng=0.0)
        with self.assertRaises(GeoValidationError):
            GeoPoint(lat=0.0, lng=999.0)

    def test_maybe_parses_dict_and_tuple(self) -> None:
        self.assertEqual(GeoPoint.maybe(None), None)
        self.assertEqual(GeoPoint.maybe({"lat": 1.0, "lng": 2.0}), GeoPoint(1.0, 2.0))
        self.assertEqual(GeoPoint.maybe({"lat": 1.0, "long": 2.0}), GeoPoint(1.0, 2.0))
        self.assertEqual(GeoPoint.maybe([2.0, 1.0]), GeoPoint(1.0, 2.0))


class HaversineTests(unittest.TestCase):
    def test_zero_distance_is_zero(self) -> None:
        a = GeoPoint(lat=10, lng=20)
        self.assertAlmostEqual(haversine_km(a, a), 0.0, places=6)

    def test_known_distance_boston_to_nyc(self) -> None:
        boston = GeoPoint(lat=42.3601, lng=-71.0589)
        nyc = GeoPoint(lat=40.7128, lng=-74.0060)
        # The standard great-circle distance is ~306 km, well under 320.
        d = haversine_km(boston, nyc)
        self.assertGreater(d, 290)
        self.assertLess(d, 320)

    def test_antipodal_distance_close_to_half_circumference(self) -> None:
        n = GeoPoint(lat=0, lng=0)
        s = GeoPoint(lat=0, lng=180)
        d = haversine_km(n, s)
        # half the great-circle (≈ 20015 km)
        self.assertAlmostEqual(d, math.pi * 6371.0088, delta=1.0)


class GeoTokensTests(unittest.TestCase):
    def test_nearby_points_share_tokens(self) -> None:
        a = GeoPoint(lat=42.35, lng=-71.10)
        b = GeoPoint(lat=42.36, lng=-71.10)
        self.assertEqual(set(geo_tokens(a)), set(geo_tokens(b)))

    def test_distant_points_have_disjoint_tokens(self) -> None:
        a = GeoPoint(lat=42.35, lng=-71.10)
        b = GeoPoint(lat=37.77, lng=-122.42)
        self.assertEqual(set(geo_tokens(a)) & set(geo_tokens(b)), set())


class CosineSimilarityTests(unittest.TestCase):
    def test_zero_on_dimension_mismatch(self) -> None:
        self.assertEqual(cosine_similarity([1, 0, 0], [1, 0]), 0.0)

    def test_zero_on_empty(self) -> None:
        self.assertEqual(cosine_similarity([], []), 0.0)

    def test_self_similarity_is_one_for_normalised(self) -> None:
        v = [3 / 5, 4 / 5]
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
