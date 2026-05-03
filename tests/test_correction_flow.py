"""End-to-end coverage of the annotation.corrected flow.

Reviewer correction must:

* update the annotation document and append history
* re-emit annotation.stored so the embedding service re-runs
* refresh the vector index entries for that image (no stale labels)
"""

from __future__ import annotations

import unittest

from image_system.common.topics import (
    ANNOTATION_CORRECTED,
    ANNOTATION_STORED,
    EMBEDDING_CREATED,
)
from image_system.services.pipeline import build_full_pipeline


def detector(payload: dict) -> list[dict]:
    return [{"object_id": "img_42_obj_car", "label": "car",
             "bbox": [0, 0, 10, 10], "confidence": 0.9}]


class AnnotationCorrectionTests(unittest.TestCase):
    def test_correction_updates_document_history_and_status(self) -> None:
        pipeline = build_full_pipeline(detector=detector)
        pipeline.cli_service.upload_image(image_id="img_42", path="p", source="camera_A")
        pipeline.cli_service.correct_annotation(
            image_id="img_42",
            object_edits=[{"object_id": "img_42_obj_car", "new_label": "truck"}],
            notes=["car -> truck on 2nd pass"],
            status="corrected",
        )

        document = pipeline.annotation_repository.get("img_42")
        self.assertEqual(document["review"]["status"], "corrected")
        self.assertIn("annotation_corrected", document["history"])
        self.assertIn("car -> truck", " ".join(document["review"]["notes"]))

    def test_correction_reindexes_vector_store(self) -> None:
        pipeline = build_full_pipeline(detector=detector)
        pipeline.cli_service.upload_image(image_id="img_42", path="p", source="camera_A")

        before_labels = {
            entry["label"]
            for entry in pipeline.vector_repository.entries
            if entry["entity_type"] == "object"
        }
        self.assertIn("car", before_labels)

        pipeline.cli_service.correct_annotation(
            image_id="img_42",
            object_edits=[{"object_id": "img_42_obj_car", "new_label": "truck"}],
        )

        after_labels = {
            entry["label"]
            for entry in pipeline.vector_repository.entries
            if entry["entity_type"] == "object"
        }
        self.assertIn("truck", after_labels)
        self.assertNotIn("car", after_labels)

    def test_correction_for_unknown_image_does_not_crash(self) -> None:
        pipeline = build_full_pipeline(detector=detector)
        pipeline.cli_service.correct_annotation(
            image_id="img_does_not_exist",
            object_edits=[],
        )
        # No exception is success; no document is created.
        self.assertEqual(pipeline.annotation_repository.all(), [])

    def test_correction_emits_expected_event_topics(self) -> None:
        pipeline = build_full_pipeline(detector=detector)
        pipeline.cli_service.upload_image(image_id="img_42", path="p", source="camera_A")
        pipeline.cli_service.correct_annotation(
            image_id="img_42",
            object_edits=[{"object_id": "img_42_obj_car", "new_label": "truck"}],
        )
        topics = [event.topic for event in pipeline.broker.published_events]
        self.assertIn(ANNOTATION_CORRECTED, topics)
        # annotation.stored happens twice — once on first store, once on correction
        self.assertGreaterEqual(topics.count(ANNOTATION_STORED), 2)
        self.assertGreaterEqual(topics.count(EMBEDDING_CREATED), 2)


if __name__ == "__main__":
    unittest.main()
