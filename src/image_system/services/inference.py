"""Inference service: simulates an object-detection model.

The course explicitly forbids training a real detector, so this service is
a pure simulation: given an image submission payload, it returns a
deterministic list of detected objects. Two paths are supported:

1. ``default_mock_detector`` — hash-derived synthetic detections, used when
   no fixture dataset is available.
2. ``SimulationDataset.detector`` (see ``simulation/fixtures.py``) — looks up
   pre-baked detections by ``image_id`` so the test outputs are stable across
   runs and across machines.

Latitude/longitude metadata is forwarded unchanged so it reaches the
annotation service. The detector itself never sees coordinates because, in a
real system, the vision model is location-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from image_system.common.broker import Broker
from image_system.common.events import Event
from image_system.common.idempotency import ProcessedEventTracker
from image_system.common.topics import IMAGE_SUBMITTED, INFERENCE_COMPLETED

DetectionFn = Callable[[dict[str, Any]], list[dict[str, Any]]]


DETECTION_PROFILES = (
    (("car", 0.93), ("person", 0.88)),
    (("dog", 0.94), ("person", 0.87)),
    (("truck", 0.92), ("bicycle", 0.85)),
    (("cat", 0.95), ("person", 0.86)),
)


def default_mock_detector(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic, hash-derived detection profile keyed by image_id+source."""
    image_id = payload["image_id"]
    source = payload.get("source", "camera_unknown")
    seed = sum(ord(char) for char in f"{image_id}:{source}")
    profile = DETECTION_PROFILES[seed % len(DETECTION_PROFILES)]
    objects: list[dict[str, Any]] = []
    for index, (label, confidence) in enumerate(profile):
        x1 = 20 + ((seed + index * 37) % 160)
        y1 = 30 + ((seed + index * 23) % 90)
        width = 70 + ((seed + index * 19) % 50)
        height = 90 + ((seed + index * 17) % 60)
        objects.append(
            {
                "object_id": f"{image_id}_obj_{label}_{index}",
                "label": label,
                "bbox": [x1, y1, x1 + width, y1 + height],
                "confidence": confidence,
            }
        )
    return objects


@dataclass
class InferenceService:
    broker: Broker
    detector: DetectionFn = default_mock_detector
    producer_name: str = "inference-service"
    model_version: str = "mock-detector-v1"
    tracker: ProcessedEventTracker = field(default_factory=ProcessedEventTracker)

    def start(self) -> None:
        self.broker.subscribe(IMAGE_SUBMITTED, self.handle_image_submitted)

    def handle_image_submitted(self, event: Event) -> None:
        if not self.tracker.should_process(event.event_id):
            return

        payload = event.payload
        objects = self.detector(payload)

        completed_payload: dict[str, Any] = {
            "image_id": payload["image_id"],
            "path": payload["path"],
            "source": payload["source"],
            "camera": payload.get("camera", payload["source"]),
            "objects": objects,
            "model_version": self.model_version,
            "status": "completed",
        }
        # Carry the location forward so the document database stores it.
        if "location" in payload:
            completed_payload["location"] = payload["location"]

        completed_event = Event.new(
            topic=INFERENCE_COMPLETED,
            producer=self.producer_name,
            payload=completed_payload,
            metadata={"source_event_id": event.event_id},
        )
        self.broker.publish(completed_event)
