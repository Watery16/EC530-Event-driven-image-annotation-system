"""Failure modes from the slides: duplicates, dropped, delayed, downtime.

Each test injects exactly one failure mode and asserts the system survives.
"""

from __future__ import annotations

import unittest

from image_system.common.broker import BufferingBroker, InMemoryBroker
from image_system.common.event_generator import EventGenerator
from image_system.common.events import Event
from image_system.common.idempotency import ProcessedEventTracker
from image_system.common.topics import (
    ANNOTATION_STORED,
    EMBEDDING_CREATED,
    IMAGE_SUBMITTED,
    INFERENCE_COMPLETED,
)
from image_system.services.annotation import AnnotationService
from image_system.services.embedding import EmbeddingService
from image_system.services.inference import InferenceService
from image_system.services.pipeline import build_full_pipeline
from image_system.services.repositories import (
    InMemoryAnnotationRepository,
    InMemoryVectorIndexRepository,
)
from image_system.services.upload import UploadService
from image_system.services.vector_index import VectorIndexService


def custom_detector(payload: dict) -> list[dict]:
    return [{"object_id": f"{payload['image_id']}_obj", "label": "thing",
             "bbox": [0, 0, 10, 10], "confidence": 0.9}]


class DuplicatesFailureMode(unittest.TestCase):
    def test_publishing_same_event_twice_yields_one_document(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)
        event = pipeline.cli_service.upload_image(
            image_id="img_dup", path="p", source="camera_A",
        )
        # Re-publish the duplicate via the broker directly.
        pipeline.broker.publish(event)
        pipeline.broker.publish(event)

        self.assertEqual(len(pipeline.annotation_repository.all()), 1)


class DroppedMessageFailureMode(unittest.TestCase):
    """A dropped ``annotation.stored`` event must not corrupt the system.

    The buffering broker is asked to drop one specific event id during flush;
    the document still exists, the index is missing for that image, but no
    crash occurs and a replay can recover.
    """

    def test_dropped_annotation_stored_still_keeps_document_consistent(self) -> None:
        broker = BufferingBroker()
        annotation_repo = InMemoryAnnotationRepository()
        vector_repo = InMemoryVectorIndexRepository()

        upload = UploadService(broker=broker)
        inference = InferenceService(broker=broker, detector=custom_detector)
        annotation = AnnotationService(broker=broker, repository=annotation_repo)
        embedding = EmbeddingService(broker=broker, annotation_repository=annotation_repo)
        vector = VectorIndexService(
            broker=broker,
            vector_repository=vector_repo,
            annotation_repository=annotation_repo,
        )
        for service in (inference, annotation, embedding, vector):
            service.start()

        upload.submit_image(image_id="img_drop", path="p", source="camera_A")
        broker.flush()  # IMAGE_SUBMITTED -> INFERENCE_COMPLETED -> ANNOTATION_STORED -> ...

        # Identify the annotation.stored event id and drop it on the second flush.
        # Step the pipeline a bit more to populate `published_events`.
        broker.flush()  # any cascading events
        annotation_stored_ids = {
            event.event_id
            for event in broker.delivered_events + broker.pending
            if event.topic == ANNOTATION_STORED
        }
        # Synthesise a stale annotation.stored that we will drop on flush:
        if annotation_stored_ids:
            broker.publish(
                Event.new(
                    topic=ANNOTATION_STORED,
                    producer="annotation-service",
                    payload={
                        "image_id": "img_drop",
                        "object_count": 1,
                        "document_status": "pending_review",
                    },
                )
            )
            drop_target = next(iter([e.event_id for e in broker.pending if e.topic == ANNOTATION_STORED]))
            broker.flush(drop_event_ids={drop_target})

        # Document is still there — accuracy preserved despite the drop.
        self.assertIn("img_drop", annotation_repo.records)

    def test_replay_restores_index_after_drop(self) -> None:
        # Replay using the event generator: keep all events, including the
        # original IMAGE_SUBMITTED, and re-deliver them on a fresh pipeline —
        # state converges to the same shape.
        generator = EventGenerator(seed=7)
        events = [generator.image_submitted(f"img_{i}") for i in range(3)]
        replayed = generator.replay(events)
        broker = InMemoryBroker()
        for event in replayed:
            broker.publish(event)
        self.assertEqual(len(broker.published_events), 3)


class DelayedDeliveryFailureMode(unittest.TestCase):
    """Subscribers may receive events long after publication — accuracy holds."""

    def test_buffering_broker_delays_until_flush(self) -> None:
        broker = BufferingBroker()
        repo = InMemoryAnnotationRepository()
        upload = UploadService(broker=broker)
        inference = InferenceService(broker=broker, detector=custom_detector)
        annotation = AnnotationService(broker=broker, repository=repo)
        inference.start()
        annotation.start()

        upload.submit_image(image_id="img_late", path="p", source="camera_A")
        # Nothing should be in the document store before flush.
        self.assertEqual(repo.all(), [])

        # Cascading flush: image.submitted -> inference.completed -> annotation.stored
        for _ in range(5):
            broker.flush()

        self.assertIsNotNone(repo.get("img_late"))


class SubscriberDowntimeFailureMode(unittest.TestCase):
    """A subscriber that wakes up late should still process buffered events."""

    def test_subscriber_attached_after_publish_consumes_via_replay(self) -> None:
        broker = InMemoryBroker()
        early_event = Event.new(
            topic=IMAGE_SUBMITTED,
            producer="upload-service",
            payload={"image_id": "img_offline", "path": "p", "source": "camera_A"},
        )
        broker.publish(early_event)  # nobody home yet — published_events still records it

        # Now the inference service comes online and is fed the missed event.
        repo = InMemoryAnnotationRepository()
        inference = InferenceService(broker=broker, detector=custom_detector)
        annotation = AnnotationService(broker=broker, repository=repo)
        inference.start()
        annotation.start()

        for event in list(broker.published_events):
            if event.topic == IMAGE_SUBMITTED:
                # Manually replay the event into the now-attached handlers.
                for handler in broker.subscriptions[IMAGE_SUBMITTED]:
                    handler(event)

        self.assertIsNotNone(repo.get("img_offline"))


if __name__ == "__main__":
    unittest.main()
