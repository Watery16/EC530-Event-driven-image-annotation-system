import json
import unittest
from pathlib import Path

from image_system.common.topics import (
    ANNOTATION_STORED,
    EMBEDDING_CREATED,
    IMAGE_SUBMITTED,
    INFERENCE_COMPLETED,
    QUERY_COMPLETED,
    QUERY_SUBMITTED,
)
from image_system.config import AppConfig
from image_system.services.pipeline import build_full_pipeline, build_simulation_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def custom_detector(payload: dict) -> list[dict]:
    image_id = payload["image_id"]
    profiles = {
        "img_cat": [
            {"object_id": "img_cat_obj_cat", "label": "cat", "bbox": [10, 20, 80, 120], "confidence": 0.98},
            {"object_id": "img_cat_obj_person", "label": "person", "bbox": [110, 25, 160, 180], "confidence": 0.87},
        ],
        "img_dog": [
            {"object_id": "img_dog_obj_dog", "label": "dog", "bbox": [18, 24, 96, 118], "confidence": 0.97},
            {"object_id": "img_dog_obj_person", "label": "person", "bbox": [120, 40, 170, 188], "confidence": 0.85},
        ],
        "img_truck": [
            {"object_id": "img_truck_obj_truck", "label": "truck", "bbox": [14, 30, 130, 140], "confidence": 0.95},
            {"object_id": "img_truck_obj_bicycle", "label": "bicycle", "bbox": [150, 36, 205, 145], "confidence": 0.82},
        ],
    }
    return profiles[image_id]


class FullPipelineTests(unittest.TestCase):
    def test_upload_pipeline_creates_vector_index_entries(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)

        pipeline.cli_service.upload_image(image_id="img_cat", path="images/img_cat.jpg", source="camera_A")
        pipeline.cli_service.upload_image(image_id="img_dog", path="images/img_dog.jpg", source="camera_B")

        self.assertEqual(len(pipeline.annotation_repository.all()), 2)
        self.assertEqual(len(pipeline.vector_repository.entries), 6)
        self.assertEqual(
            [event.topic for event in pipeline.broker.published_events[:8]],
            [
                IMAGE_SUBMITTED,
                INFERENCE_COMPLETED,
                ANNOTATION_STORED,
                EMBEDDING_CREATED,
                IMAGE_SUBMITTED,
                INFERENCE_COMPLETED,
                ANNOTATION_STORED,
                EMBEDDING_CREATED,
            ],
        )

    def test_text_query_returns_matching_image(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)
        pipeline.cli_service.upload_image(image_id="img_cat", path="images/img_cat.jpg", source="camera_A")
        pipeline.cli_service.upload_image(image_id="img_dog", path="images/img_dog.jpg", source="camera_B")
        pipeline.cli_service.upload_image(image_id="img_truck", path="images/img_truck.jpg", source="camera_C")

        result = pipeline.cli_service.search_text("cat", target="image", top_k=2)

        self.assertEqual(result["target"], "image")
        self.assertEqual(result["matches"][0]["image_id"], "img_cat")
        self.assertIn("cat", result["matches"][0]["labels"])

    def test_text_query_returns_matching_object(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)
        pipeline.cli_service.upload_image(image_id="img_cat", path="images/img_cat.jpg", source="camera_A")
        pipeline.cli_service.upload_image(image_id="img_dog", path="images/img_dog.jpg", source="camera_B")

        result = pipeline.cli_service.search_text("dog", target="object", top_k=3)

        self.assertEqual(result["target"], "object")
        self.assertEqual(result["matches"][0]["label"], "dog")
        self.assertEqual(result["matches"][0]["image_id"], "img_dog")

    def test_image_query_returns_same_image_first(self) -> None:
        pipeline = build_full_pipeline(detector=custom_detector)
        pipeline.cli_service.upload_image(image_id="img_cat", path="images/img_cat.jpg", source="camera_A")
        pipeline.cli_service.upload_image(image_id="img_dog", path="images/img_dog.jpg", source="camera_B")

        result = pipeline.cli_service.search_by_image("img_cat", target="image", top_k=2)

        self.assertEqual(result["matches"][0]["image_id"], "img_cat")
        self.assertEqual(result["matches"][0]["entity_type"], "image")
        self.assertIn(QUERY_COMPLETED, [event.topic for event in pipeline.broker.published_events])
        self.assertIn(QUERY_SUBMITTED, [event.topic for event in pipeline.broker.published_events])

    def test_simulation_dataset_pipeline_uses_local_fixtures(self) -> None:
        config = AppConfig()
        pipeline, dataset = build_simulation_pipeline(config, PROJECT_ROOT, external_backends=False)

        for image in dataset.images:
            pipeline.cli_service.upload_image(
                image_id=image["image_id"],
                path=image["path"],
                source=image["source"],
                camera=image.get("camera"),
            )

        detections = json.loads((PROJECT_ROOT / config.simulation_detection_path).read_text())
        self.assertEqual(len(dataset.images), 4)
        self.assertEqual(len(pipeline.annotation_repository.all()), 4)
        first_labels = [obj["label"] for obj in pipeline.annotation_repository.get("img_cat_demo")["objects"]]
        self.assertEqual(first_labels, [item["label"] for item in detections["img_cat_demo"]])


if __name__ == "__main__":
    unittest.main()
