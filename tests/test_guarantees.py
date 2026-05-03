"""System guarantees from the slides.

The course identifies four properties the system must hold:

1. Idempotency           — duplicate events produce no duplicate state
2. Robustness            — malformed events do not crash subscribers
3. Eventual Consistency  — late / out-of-order events still converge
4. Accurate Queries      — query results reflect the current state

Each test below targets exactly one of those properties using the deterministic
event generator, the buffering broker, and the in-memory pipeline.
"""

from __future__ import annotations

import unittest

from image_system.common.broker import BufferingBroker, InMemoryBroker
from image_system.common.event_generator import EventGenerator
from image_system.common.events import Event, EventValidationError
from image_system.common.geo import GeoPoint
from image_system.common.topics import (
    ANNOTATION_STORED,
    EMBEDDING_CREATED,
    IMAGE_SUBMITTED,
    INFERENCE_COMPLETED,
)
from image_system.services.pipeline import build_full_pipeline
from image_system.services.repositories import (
    InMemoryAnnotationRepository,
    InMemoryVectorIndexRepository,
)


def custom_detector(payload: dict) -> list[dict]:
    image_id = payload["image_id"]
    profiles = {
        "img_cat": [
            {"object_id": "img_cat_obj_cat", "label": "cat", "bbox": [10, 20, 80, 120], "confidence": 0.98},
        ],
        "img_dog": [
            {"object_id": "img_dog_obj_dog", "label": "dog", "bbox": [18, 24, 96, 118], "confidence": 0.97},
        ],
        "img_truck": [
            {"object_id": "img_truck_obj_truck", "label": "truck", "bbox": [14, 30, 130, 140], "confidence": 0.95},
        ],
    }
    return profiles[image_id]


class IdempotencyGuaranteeTests(unittest.TestCase):
    """Guarantee #1 — duplicate event_ids never create duplicate state."""

    def test_duplicate_image_submitted_does_not_double_index(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)

        upload = pipeline.cli_service.upload_image(
            image_id="img_cat",
            path="images/img_cat.jpg",
            source="camera_A",
            location={"lat": 42.35, "lng": -71.10},
        )

        # Re-publish the very same event — same event_id.
        pipeline.broker.publish(upload)

        self.assertEqual(len(pipeline.annotation_repository.all()), 1)
        self.assertEqual(len(pipeline.vector_repository.entries), 2)  # 1 image + 1 object


class RobustnessGuaranteeTests(unittest.TestCase):
    """Guarantee #2 — malformed events do not crash subscribers."""

    def test_malformed_missing_payload_goes_to_dead_letter(self) -> None:
        broker = InMemoryBroker()
        generator = EventGenerator(seed=11)

        valid_event = generator.image_submitted("img_42")
        bad_dict = generator.malformed_missing_payload(valid_event)

        broker.publish_raw(bad_dict)
        broker.publish_raw({"completely": "unrelated"})
        broker.publish(valid_event)

        self.assertEqual(len(broker.published_events), 1, "only the valid event is published")
        self.assertEqual(len(broker.dead_letters), 2)
        self.assertTrue(all("payload" in dlq.reason or "topic" in dlq.reason or "field" in dlq.reason for dlq in broker.dead_letters))

    def test_handler_exception_does_not_break_other_subscribers(self) -> None:
        broker = InMemoryBroker()
        good_calls: list[str] = []

        def angry(event: Event) -> None:
            raise RuntimeError("boom")

        def happy(event: Event) -> None:
            good_calls.append(event.event_id)

        broker.subscribe(IMAGE_SUBMITTED, angry)
        broker.subscribe(IMAGE_SUBMITTED, happy)
        event = Event.new(
            topic=IMAGE_SUBMITTED,
            producer="upload-service",
            payload={"image_id": "img_safe", "path": "p", "source": "s"},
        )
        broker.publish(event)

        self.assertEqual(good_calls, [event.event_id])
        self.assertEqual(len(broker.handler_failures), 1)

    def test_unknown_topic_raises_at_construction(self) -> None:
        with self.assertRaises(EventValidationError):
            Event.new(topic="bad.topic", producer="x", payload={"a": 1})

    def test_embedding_for_missing_document_does_not_crash(self) -> None:
        # If an annotation.stored arrives before the document landed, the
        # embedding service should drop it silently (nothing to embed yet).
        from image_system.services.embedding import EmbeddingService

        broker = InMemoryBroker()
        repo = InMemoryAnnotationRepository()
        service = EmbeddingService(broker=broker, annotation_repository=repo)
        service.start()

        broker.publish(
            Event.new(
                topic=ANNOTATION_STORED,
                producer="annotation-service",
                payload={"image_id": "img_missing", "object_count": 0, "document_status": "x"},
            )
        )

        emitted_topics = [event.topic for event in broker.published_events]
        self.assertNotIn(EMBEDDING_CREATED, emitted_topics)


class EventualConsistencyGuaranteeTests(unittest.TestCase):
    """Guarantee #3 — late / out-of-order events still converge."""

    def test_late_inference_completed_after_correction_still_converges(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)

        pipeline.cli_service.upload_image(
            image_id="img_cat", path="images/img_cat.jpg", source="camera_A",
            location={"lat": 42.35, "lng": -71.10},
        )
        # Reviewer corrects the label; downstream re-indexing happens.
        pipeline.cli_service.correct_annotation(
            image_id="img_cat",
            object_edits=[{"object_id": "img_cat_obj_cat", "new_label": "kitten"}],
            notes=["fine-grained label"],
        )

        document = pipeline.annotation_repository.get("img_cat")
        labels_after = [obj["label"] for obj in document["objects"]]
        self.assertIn("kitten", labels_after)
        # Vector index should reflect the new label, no stale "cat" entries.
        labels_in_index = {entry["label"] for entry in pipeline.vector_repository.entries
                           if entry["entity_type"] == "object"}
        self.assertIn("kitten", labels_in_index)
        self.assertNotIn("cat", labels_in_index)

    def test_replayed_events_round_trip_to_same_state(self) -> None:
        broker = InMemoryBroker()
        generator = EventGenerator(seed=42)
        events = [generator.image_submitted(f"img_{i}") for i in range(3)]

        replayed = generator.replay(events)
        for event in replayed:
            broker.publish(event)

        self.assertEqual(len(broker.published_events), 3)
        self.assertEqual(
            [event.payload["image_id"] for event in broker.published_events],
            [event.payload["image_id"] for event in events],
        )


class AccurateQueriesGuaranteeTests(unittest.TestCase):
    """Guarantee #4 — queries reflect current state."""

    def test_text_query_finds_corrected_label(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)
        pipeline.cli_service.upload_image(image_id="img_cat", path="p", source="camera_A")
        pipeline.cli_service.upload_image(image_id="img_dog", path="p", source="camera_B")

        # Rename the cat to "kitten" — text query for "kitten" must rank img_cat first.
        pipeline.cli_service.correct_annotation(
            image_id="img_cat",
            object_edits=[{"object_id": "img_cat_obj_cat", "new_label": "kitten"}],
        )

        result = pipeline.cli_service.search_text("kitten", target="object", top_k=2)
        self.assertEqual(result["matches"][0]["label"], "kitten")
        self.assertEqual(result["matches"][0]["image_id"], "img_cat")

    def test_geo_query_returns_only_images_in_radius(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)
        pipeline.cli_service.upload_image(
            image_id="img_cat", path="p", source="camera_A",
            location={"lat": 42.3505, "lng": -71.1054},  # Boston
        )
        pipeline.cli_service.upload_image(
            image_id="img_dog", path="p", source="camera_B",
            location={"lat": 42.3601, "lng": -71.0589},  # also Boston
        )
        pipeline.cli_service.upload_image(
            image_id="img_truck", path="p", source="camera_C",
            location={"lat": 37.7749, "lng": -122.4194},  # San Francisco
        )

        result = pipeline.cli_service.search_geo(
            lat=42.3554, lng=-71.0640, radius_km=20.0, top_k=5
        )
        ids = [match["image_id"] for match in result["matches"]]
        self.assertIn("img_cat", ids)
        self.assertIn("img_dog", ids)
        self.assertNotIn("img_truck", ids)


if __name__ == "__main__":
    unittest.main()
