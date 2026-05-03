"""Annotation service: the *sole owner* of the annotation document database.

Two event handlers live here:

* ``handle_inference_completed`` writes a fresh document for a new image and
  emits ``annotation.stored``.
* ``handle_annotation_corrected`` applies a reviewer correction (label edits,
  status change, free-text notes), updates the document history, and emits
  a new ``annotation.stored`` so the embedding and vector-index services
  re-index. This implements the *eventual consistency* guarantee: when a
  correction lands late, downstream state catches up.

Because every document carries a ``source_event_id`` and a ``history`` list,
the database is also a useful audit trail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from image_system.common.broker import Broker
from image_system.common.events import Event
from image_system.common.idempotency import ProcessedEventTracker
from image_system.common.topics import (
    ANNOTATION_CORRECTED,
    ANNOTATION_STORED,
    INFERENCE_COMPLETED,
)
from image_system.services.repositories import InMemoryAnnotationRepository


@dataclass
class AnnotationService:
    broker: Broker
    repository: InMemoryAnnotationRepository
    producer_name: str = "annotation-service"
    tracker: ProcessedEventTracker = field(default_factory=ProcessedEventTracker)
    correction_tracker: ProcessedEventTracker = field(default_factory=ProcessedEventTracker)

    def start(self) -> None:
        self.broker.subscribe(INFERENCE_COMPLETED, self.handle_inference_completed)
        self.broker.subscribe(ANNOTATION_CORRECTED, self.handle_annotation_corrected)

    # -------------------------------------------------- inference.completed

    def handle_inference_completed(self, event: Event) -> None:
        if not self.tracker.should_process(event.event_id):
            return

        payload = event.payload
        document = self._build_document(payload, source_event_id=event.event_id)
        self.repository.upsert(payload["image_id"], document)

        self._emit_stored(
            image_id=payload["image_id"],
            object_count=len(payload["objects"]),
            document_status=document["review"]["status"],
            source_event_id=event.event_id,
            reason="inference_completed",
        )

    # -------------------------------------------------- annotation.corrected

    def handle_annotation_corrected(self, event: Event) -> None:
        if not self.correction_tracker.should_process(event.event_id):
            return

        payload = event.payload
        image_id = payload["image_id"]
        existing = self.repository.get(image_id)
        if existing is None:
            # Robustness: log and drop, do not crash. The reviewer can replay
            # once the original document has been written.
            return

        # Apply object-level edits (rename labels, change confidence) ----------
        edits = payload.get("object_edits", []) or []
        new_objects = [dict(obj) for obj in existing["objects"]]
        edits_applied: list[str] = []
        for edit in edits:
            for obj in new_objects:
                if obj["object_id"] == edit["object_id"]:
                    if "new_label" in edit:
                        edits_applied.append(f"{obj['label']} -> {edit['new_label']}")
                        obj["label"] = edit["new_label"]
                    if "new_confidence" in edit:
                        obj["confidence"] = edit["new_confidence"]
                    if "new_bbox" in edit:
                        obj["bbox"] = list(edit["new_bbox"])
                    break

        review_status = payload.get("status", "corrected")
        notes = list(existing["review"].get("notes", []))
        for note in payload.get("notes", []) or []:
            notes.append(note)
        notes.extend(edits_applied)

        updated = {
            **existing,
            "objects": new_objects,
            "review": {"status": review_status, "notes": notes},
            "history": existing.get("history", []) + ["annotation_corrected"],
            "last_correction_event_id": event.event_id,
        }
        self.repository.upsert(image_id, updated)

        self._emit_stored(
            image_id=image_id,
            object_count=len(new_objects),
            document_status=review_status,
            source_event_id=event.event_id,
            reason="annotation_corrected",
        )

    # --------------------------------------------------------------- helpers

    def _emit_stored(
        self,
        *,
        image_id: str,
        object_count: int,
        document_status: str,
        source_event_id: str,
        reason: str,
    ) -> None:
        stored_event = Event.new(
            topic=ANNOTATION_STORED,
            producer=self.producer_name,
            payload={
                "image_id": image_id,
                "object_count": object_count,
                "document_status": document_status,
                "reason": reason,
            },
            metadata={"source_event_id": source_event_id},
        )
        self.broker.publish(stored_event)

    def _build_document(self, payload: dict[str, Any], *, source_event_id: str) -> dict[str, Any]:
        document: dict[str, Any] = {
            "image_id": payload["image_id"],
            "path": payload["path"],
            "source": payload["source"],
            "camera": payload.get("camera", payload["source"]),
            "objects": payload["objects"],
            "review": {
                "status": "pending_review",
                "notes": [],
            },
            "history": [
                "submitted",
                "inference_completed",
                "annotation_stored",
            ],
            "model_version": payload["model_version"],
            "source_event_id": source_event_id,
        }
        if "location" in payload:
            document["location"] = payload["location"]
        return document
