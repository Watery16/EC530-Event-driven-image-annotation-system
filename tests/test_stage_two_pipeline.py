import unittest

from image_system.common.events import Event
from image_system.common.topics import ANNOTATION_STORED, IMAGE_SUBMITTED, INFERENCE_COMPLETED
from image_system.services.pipeline import build_stage_two_pipeline


class StageTwoPipelineTests(unittest.TestCase):
    def test_upload_to_annotation_pipeline_stores_document(self) -> None:
        pipeline = build_stage_two_pipeline()

        upload_event = pipeline.upload_service.submit_image(
            image_id="img_3001",
            path="images/img_3001.jpg",
            source="camera_A",
        )

        stored_document = pipeline.repository.get("img_3001")

        self.assertIsNotNone(stored_document)
        assert stored_document is not None
        self.assertEqual(stored_document["image_id"], "img_3001")
        self.assertEqual(stored_document["review"]["status"], "pending_review")
        self.assertEqual(len(stored_document["objects"]), 2)
        self.assertEqual(
            [event.topic for event in pipeline.broker.published_events],
            [IMAGE_SUBMITTED, INFERENCE_COMPLETED, ANNOTATION_STORED],
        )
        self.assertEqual(upload_event.topic, IMAGE_SUBMITTED)

    def test_duplicate_submission_event_is_processed_once(self) -> None:
        pipeline = build_stage_two_pipeline()
        duplicate_event = Event.new(
            topic=IMAGE_SUBMITTED,
            producer="upload-service",
            payload={
                "image_id": "img_duplicate",
                "path": "images/img_duplicate.jpg",
                "source": "camera_B",
                "camera": "camera_B",
            },
            event_id="evt_duplicate_1",
        )

        pipeline.broker.publish(duplicate_event)
        pipeline.broker.publish(duplicate_event)

        stored_document = pipeline.repository.get("img_duplicate")

        self.assertIsNotNone(stored_document)
        self.assertEqual(len(pipeline.repository.all()), 1)
        self.assertEqual(
            [event.topic for event in pipeline.broker.published_events],
            [IMAGE_SUBMITTED, INFERENCE_COMPLETED, ANNOTATION_STORED, IMAGE_SUBMITTED],
        )


if __name__ == "__main__":
    unittest.main()
