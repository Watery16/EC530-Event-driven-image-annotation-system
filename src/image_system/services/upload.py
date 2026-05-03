"""Upload service: the only entrypoint for new images into the pipeline.

Responsibilities (see ``services/contracts.py``):

* Validate the metadata supplied by the CLI / API caller.
* Optionally validate the geographic location.
* Emit ``image.submitted`` so the inference service can pick it up.

The service deliberately does NOT touch the document database — that
ownership belongs to the annotation service. Only one service per data store
is one of the explicit course constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from image_system.common.broker import Broker
from image_system.common.events import Event
from image_system.common.geo import GeoPoint
from image_system.common.topics import IMAGE_SUBMITTED


@dataclass
class UploadService:
    broker: Broker
    producer_name: str = "upload-service"

    def submit_image(
        self,
        *,
        image_id: str,
        path: str,
        source: str,
        camera: str | None = None,
        location: Any = None,
    ) -> Event:
        if not image_id:
            raise ValueError("image_id is required")
        if not path:
            raise ValueError("path is required")
        if not source:
            raise ValueError("source is required")

        payload: dict[str, Any] = {
            "image_id": image_id,
            "path": path,
            "source": source,
            "camera": camera or source,
        }
        geo = GeoPoint.maybe(location)
        if geo is not None:
            payload["location"] = geo.to_geojson()

        event = Event.new(topic=IMAGE_SUBMITTED, producer=self.producer_name, payload=payload)
        self.broker.publish(event)
        return event
