"""External-backend demo runner: Redis + MongoDB + FAISS.

Set the env vars first:

    export BROKER_MODE=redis ANNOTATION_STORE=mongo VECTOR_STORE=faiss
    export REDIS_URL="rediss://default:<password>@<host>:<port>"
    export MONGODB_URI="mongodb+srv://<user>:<password>@<cluster>.mongodb.net"
    python3 scripts/run_external_demo.py

Because Redis pub-sub does not buffer messages for offline subscribers, this
script:

* Builds the pipeline (which subscribes the inference / annotation / embedding
  / vector-index / query / cli services to their topics).
* Uploads each fixture image and then drains the Redis broker by polling
  several rounds, so each cascading event reaches its handler in turn.
* Prints a short summary plus a sample query.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from image_system.config import AppConfig  # noqa: E402
from image_system.services.pipeline import build_simulation_pipeline  # noqa: E402


def _drain(broker, *, rounds: int = 6) -> int:
    if not hasattr(broker, "poll"):
        return 0
    total = 0
    for _ in range(rounds):
        total += broker.poll(max_messages=20, timeout=0.05)
    return total


def main() -> None:
    config = AppConfig.from_env()
    if config.broker_mode != "redis":
        raise RuntimeError("Set BROKER_MODE=redis before running the external demo")
    if config.annotation_store != "mongo":
        raise RuntimeError("Set ANNOTATION_STORE=mongo before running the external demo")
    if config.vector_store != "faiss":
        raise RuntimeError("Set VECTOR_STORE=faiss before running the external demo")

    pipeline, dataset = build_simulation_pipeline(
        config, PROJECT_ROOT, external_backends=True
    )

    print("Running external-backend simulation demo with Redis + MongoDB + FAISS")
    for image in dataset.images:
        pipeline.cli_service.upload_image(
            image_id=image["image_id"],
            path=image["path"],
            source=image["source"],
            camera=image.get("camera"),
            location=image.get("location"),
        )
        _drain(pipeline.broker)

    _drain(pipeline.broker, rounds=10)

    print("Stored annotation count:", len(pipeline.annotation_repository.all()))
    if hasattr(pipeline.vector_repository, "entries"):
        print("Vector entries:", len(pipeline.vector_repository.entries))

    text_result = pipeline.cli_service.search_text(
        "cat", target="image", top_k=config.top_k_default
    )
    _drain(pipeline.broker)
    print("Text query cat:", json.dumps(text_result, indent=2, default=str))

    geo_result = pipeline.cli_service.search_geo(
        lat=42.3554, lng=-71.0640, radius_km=20.0, top_k=3
    )
    _drain(pipeline.broker)
    print("Geo query Boston:", json.dumps(geo_result, indent=2, default=str))


if __name__ == "__main__":
    main()
