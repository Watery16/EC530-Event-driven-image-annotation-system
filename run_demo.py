"""End-to-end demo entrypoint for the EC530 event-driven image system.

Runs through every grading-rubric requirement in one script:

* P1 pub-sub: every state change is an event published on a topic.
* P2 document DB: annotation documents are stored in the (in-memory or Mongo)
  store with full GeoJSON location.
* P3 simulation + lat-long: the inference service replays the simulation
  fixtures, the embedding service folds latitude/longitude into the image
  vector, and a geographic query is demonstrated.
* P4 embedding DB: the vector index is populated with image-level and
  object-level vectors. Switch to FAISS with ``VECTOR_STORE=faiss``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from image_system.config import AppConfig  # noqa: E402
from image_system.services.pipeline import build_simulation_pipeline  # noqa: E402


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    config = AppConfig.from_env()
    pipeline, dataset = build_simulation_pipeline(
        config, PROJECT_ROOT, external_backends=False
    )

    _print_section("Config")
    print(json.dumps(config.__dict__, indent=2))

    _print_section("Final Story")
    print(
        "Upload -> Redis/InMemory PubSub -> Inference Simulation -> "
        "Mongo/InMemory Document DB -> Embedding (with lat/lng) -> "
        "FAISS/InMemory Vector Search -> Retrieval"
    )

    _print_section("Uploading Simulated Images (P1+P2+P3)")
    for image in dataset.images:
        pipeline.cli_service.upload_image(
            image_id=image["image_id"],
            path=image["path"],
            source=image["source"],
            camera=image.get("camera"),
            location=image.get("location"),
        )
        loc = image.get("location", {})
        print(
            f"uploaded {image['image_id']} :: "
            f"{image.get('scene', 'scene')} :: "
            f"expected={image.get('expected_labels', [])} :: "
            f"loc=({loc.get('lat')},{loc.get('lng')})"
        )

    _print_section("Stored Annotation Documents (P2)")
    for document in pipeline.annotation_repository.all():
        labels = [obj["label"] for obj in document["objects"]]
        loc = document.get("location", {}).get("coordinates", [None, None])
        print(
            f"{document['image_id']}: labels={labels}, "
            f"review={document['review']['status']}, "
            f"loc(lng,lat)={loc}, "
            f"history={document['history']}"
        )

    _print_section("Text Query: cat (image target)")
    print(json.dumps(
        pipeline.cli_service.search_text("cat", target="image", top_k=config.top_k_default),
        indent=2,
    ))

    _print_section("Object Query: dog (object target)")
    print(json.dumps(
        pipeline.cli_service.search_text("dog", target="object", top_k=config.top_k_default),
        indent=2,
    ))

    first_image_id = dataset.images[0]["image_id"]
    _print_section(f"Image Query: {first_image_id}")
    print(json.dumps(
        pipeline.cli_service.search_by_image(
            first_image_id, target="image", top_k=config.top_k_default
        ),
        indent=2,
    ))

    _print_section("Geographic Query: near Boston (P3)")
    print(json.dumps(
        pipeline.cli_service.search_geo(
            lat=42.3554, lng=-71.0640, radius_km=20.0, top_k=3
        ),
        indent=2,
    ))

    _print_section("Annotation Correction (cat -> kitten on img_cat_demo)")
    pipeline.cli_service.correct_annotation(
        image_id="img_cat_demo",
        object_edits=[
            {"object_id": "img_cat_demo_obj_cat", "new_label": "kitten"}
        ],
        notes=["fine-grained relabel demo"],
    )
    corrected = pipeline.annotation_repository.get("img_cat_demo")
    print(json.dumps(
        {
            "review": corrected["review"],
            "history": corrected["history"],
            "labels": [obj["label"] for obj in corrected["objects"]],
        },
        indent=2,
    ))

    _print_section("Re-query after correction: kitten (object target)")
    print(json.dumps(
        pipeline.cli_service.search_text("kitten", target="object", top_k=2),
        indent=2,
    ))

    if hasattr(pipeline.vector_repository, "entries"):
        _print_section("Vector Index Summary (P4)")
        entries = pipeline.vector_repository.entries
        image_count = sum(1 for entry in entries if entry["entity_type"] == "image")
        object_count = sum(1 for entry in entries if entry["entity_type"] == "object")
        print(f"image vectors={image_count}, object vectors={object_count}, total={len(entries)}")


if __name__ == "__main__":
    main()
