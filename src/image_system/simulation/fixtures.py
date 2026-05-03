"""Simulation dataset helpers for deterministic image-processing demos.

The dataset is the pre-baked ground truth that the inference service uses
during the simulation: each image manifest entry has a fixed list of
detected objects keyed by ``image_id``. Loading + lookup is split out so
unit tests can assemble small bespoke datasets in code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from image_system.common.geo import GeoPoint


@dataclass(frozen=True)
class SimulationDataset:
    images: list[dict[str, Any]]
    detections: dict[str, list[dict[str, Any]]]

    @classmethod
    def load(
        cls,
        project_root: Path,
        image_manifest: str,
        detection_manifest: str,
    ) -> "SimulationDataset":
        images = json.loads((project_root / image_manifest).read_text())
        detections = json.loads((project_root / detection_manifest).read_text())
        return cls(images=images, detections=detections)

    def detector(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        image_id = payload["image_id"]
        if image_id not in self.detections:
            raise KeyError(f"No simulated detection fixture found for {image_id}")
        # Return deep-ish copies so a caller mutating the result does not
        # corrupt the fixture for the next image.
        return [dict(obj) for obj in self.detections[image_id]]

    def location_for(self, image: dict[str, Any]) -> GeoPoint | None:
        loc = image.get("location")
        return GeoPoint.maybe(loc) if loc else None
