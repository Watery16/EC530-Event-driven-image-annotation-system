"""Real argparse CLI: ``python -m image_system.cli ...``.

Subcommands:

* ``demo``               — run the full simulated pipeline end-to-end
* ``upload``             — submit a single image (with optional lat/lng)
* ``query-text``         — text similarity search (image or object target)
* ``query-image``        — image-similarity search by ``image_id``
* ``query-geo``          — top-k images near (lat, lng) within a radius
* ``correct``            — emit an ``annotation.corrected`` event
* ``list-annotations``   — print the current document database contents
* ``topics``             — print the topic registry (publisher / subscribers)
* ``backends``           — show the resolved configuration
* ``check-backends``     — ping Redis / Mongo / FAISS dependencies

Every subcommand prints JSON so the output is pipe-friendly. The CLI uses
the in-memory pipeline by default; export ``BROKER_MODE=redis``,
``ANNOTATION_STORE=mongo``, ``VECTOR_STORE=faiss`` to switch to the cloud
backends.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from image_system.common.topics import TOPIC_REGISTRY
from image_system.config import AppConfig
from image_system.services.contracts import SERVICE_CONTRACTS
from image_system.services.pipeline import (
    FullPipeline,
    build_full_pipeline,
    build_simulation_pipeline,
)
from image_system.simulation.fixtures import SimulationDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------- helpers


def _print(value: Any) -> None:
    """Emit JSON to stdout — pipe-friendly, no trailing newline noise."""
    print(json.dumps(value, indent=2, default=str))


def _load_pipeline(config: AppConfig, *, with_dataset: bool = True) -> tuple[FullPipeline, SimulationDataset | None]:
    if with_dataset:
        pipeline, dataset = build_simulation_pipeline(
            config, PROJECT_ROOT, external_backends=_uses_external_backends(config)
        )
        return pipeline, dataset
    return build_full_pipeline(), None


def _uses_external_backends(config: AppConfig) -> bool:
    return (
        config.broker_mode != "inmemory"
        or config.annotation_store != "inmemory"
        or config.vector_store != "inmemory"
    )


def _seed_with_simulation(pipeline: FullPipeline, dataset: SimulationDataset) -> None:
    for image in dataset.images:
        pipeline.cli_service.upload_image(
            image_id=image["image_id"],
            path=image["path"],
            source=image["source"],
            camera=image.get("camera"),
            location=image.get("location"),
        )
        if hasattr(pipeline.broker, "poll"):
            pipeline.broker.poll(max_messages=20)


# --------------------------------------------------------------- commands


def cmd_demo(args: argparse.Namespace, config: AppConfig) -> int:
    pipeline, dataset = _load_pipeline(config, with_dataset=True)
    _seed_with_simulation(pipeline, dataset)
    output = {
        "config": config.__dict__,
        "annotation_count": len(pipeline.annotation_repository.all()),
        "vector_entries": _len_or_unknown(pipeline.vector_repository, "entries"),
        "text_query_cat": pipeline.cli_service.search_text("cat", target="image", top_k=2),
        "text_query_dog_object": pipeline.cli_service.search_text("dog", target="object", top_k=2),
        "image_query": pipeline.cli_service.search_by_image(
            dataset.images[0]["image_id"], target="image", top_k=2
        ),
        "geo_query_boston": pipeline.cli_service.search_geo(
            lat=42.3554, lng=-71.0640, radius_km=20.0, top_k=3
        ),
    }
    _print(output)
    return 0


def cmd_upload(args: argparse.Namespace, config: AppConfig) -> int:
    pipeline, _ = _load_pipeline(config, with_dataset=False)
    location = None
    if args.lat is not None and args.lng is not None:
        location = {"lat": args.lat, "lng": args.lng}
    event = pipeline.cli_service.upload_image(
        image_id=args.image_id,
        path=args.path,
        source=args.source,
        camera=args.camera,
        location=location,
    )
    _print(event.to_dict())
    return 0


def cmd_query_text(args: argparse.Namespace, config: AppConfig) -> int:
    pipeline, dataset = _load_pipeline(config, with_dataset=True)
    _seed_with_simulation(pipeline, dataset)
    result = pipeline.cli_service.search_text(args.text, target=args.target, top_k=args.top_k)
    _print(result)
    return 0


def cmd_query_image(args: argparse.Namespace, config: AppConfig) -> int:
    pipeline, dataset = _load_pipeline(config, with_dataset=True)
    _seed_with_simulation(pipeline, dataset)
    result = pipeline.cli_service.search_by_image(
        args.image_id, target=args.target, top_k=args.top_k
    )
    _print(result)
    return 0


def cmd_query_geo(args: argparse.Namespace, config: AppConfig) -> int:
    pipeline, dataset = _load_pipeline(config, with_dataset=True)
    _seed_with_simulation(pipeline, dataset)
    result = pipeline.cli_service.search_geo(
        lat=args.lat, lng=args.lng, radius_km=args.radius_km, top_k=args.top_k
    )
    _print(result)
    return 0


def cmd_correct(args: argparse.Namespace, config: AppConfig) -> int:
    pipeline, dataset = _load_pipeline(config, with_dataset=True)
    _seed_with_simulation(pipeline, dataset)
    edits: list[dict[str, Any]] = []
    if args.object_id and args.new_label:
        edits.append({"object_id": args.object_id, "new_label": args.new_label})
    event = pipeline.cli_service.correct_annotation(
        image_id=args.image_id,
        object_edits=edits,
        notes=args.note or [],
        status=args.status,
    )
    _print({
        "event": event.to_dict(),
        "document_after_correction": pipeline.annotation_repository.get(args.image_id),
    })
    return 0


def cmd_list_annotations(args: argparse.Namespace, config: AppConfig) -> int:
    pipeline, dataset = _load_pipeline(config, with_dataset=True)
    _seed_with_simulation(pipeline, dataset)
    _print(pipeline.annotation_repository.all())
    return 0


def cmd_topics(args: argparse.Namespace, config: AppConfig) -> int:
    _print(
        {
            "topics": [t.__dict__ for t in TOPIC_REGISTRY],
            "services": [c.__dict__ for c in SERVICE_CONTRACTS],
        }
    )
    return 0


def cmd_backends(args: argparse.Namespace, config: AppConfig) -> int:
    _print(config.__dict__)
    return 0


def cmd_check_backends(args: argparse.Namespace, config: AppConfig) -> int:
    report: dict[str, Any] = {"config": config.__dict__, "checks": {}}

    for name, importer in (
        ("redis", lambda: __import__("redis")),
        ("pymongo", lambda: __import__("pymongo")),
        ("faiss", lambda: __import__("faiss")),
        ("numpy", lambda: __import__("numpy")),
    ):
        try:
            importer()
            report["checks"][f"package:{name}"] = "ok"
        except Exception as exc:  # noqa: BLE001
            report["checks"][f"package:{name}"] = f"missing: {exc}"

    if config.broker_mode == "redis":
        try:
            import redis

            client = redis.Redis.from_url(
                config.redis_url,
                decode_responses=True,
                ssl=config.redis_use_tls or config.redis_url.startswith("rediss://"),
                socket_timeout=config.redis_socket_timeout,
                username=config.redis_username,
                password=config.redis_password,
            )
            report["checks"]["redis:ping"] = bool(client.ping())
        except Exception as exc:  # noqa: BLE001
            report["checks"]["redis:ping"] = f"failed: {exc}"

    if config.annotation_store == "mongo":
        try:
            from pymongo import MongoClient

            client = MongoClient(
                config.mongodb_uri,
                appname=config.mongodb_app_name,
                serverSelectionTimeoutMS=config.mongodb_server_selection_timeout_ms,
            )
            report["checks"]["mongodb:ping"] = client.admin.command("ping")
        except Exception as exc:  # noqa: BLE001
            report["checks"]["mongodb:ping"] = f"failed: {exc}"

    _print(report)
    return 0


# --------------------------------------------------------------- helpers


def _len_or_unknown(repository: Any, attr: str) -> int | str:
    if hasattr(repository, attr):
        return len(getattr(repository, attr))
    return "unknown"


# --------------------------------------------------------------- argparse


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="image-system",
        description="Event-driven image annotation and retrieval system (EC530 Project 2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run the simulated pipeline end-to-end.")

    upload = sub.add_parser("upload", help="Submit an image into the pipeline.")
    upload.add_argument("--image-id", required=True)
    upload.add_argument("--path", required=True)
    upload.add_argument("--source", required=True)
    upload.add_argument("--camera", default=None)
    upload.add_argument("--lat", type=float, default=None)
    upload.add_argument("--lng", type=float, default=None)

    qt = sub.add_parser("query-text", help="Text similarity search.")
    qt.add_argument("text")
    qt.add_argument("--target", choices=("image", "object"), default="image")
    qt.add_argument("--top-k", type=int, default=3)

    qi = sub.add_parser("query-image", help="Image similarity search by image_id.")
    qi.add_argument("image_id")
    qi.add_argument("--target", choices=("image", "object"), default="image")
    qi.add_argument("--top-k", type=int, default=3)

    qg = sub.add_parser("query-geo", help="Geographic similarity search.")
    qg.add_argument("--lat", type=float, required=True)
    qg.add_argument("--lng", type=float, required=True)
    qg.add_argument("--radius-km", type=float, default=50.0)
    qg.add_argument("--top-k", type=int, default=3)

    correct = sub.add_parser("correct", help="Issue an annotation correction.")
    correct.add_argument("--image-id", required=True)
    correct.add_argument("--object-id", default=None)
    correct.add_argument("--new-label", default=None)
    correct.add_argument("--status", default="corrected")
    correct.add_argument("--note", action="append", default=[])

    sub.add_parser("list-annotations", help="Print all annotation documents.")
    sub.add_parser("topics", help="Print the topic / service registry.")
    sub.add_parser("backends", help="Print the resolved AppConfig.")
    sub.add_parser("check-backends", help="Ping Redis / Mongo and report status.")

    return parser


_DISPATCH = {
    "demo": cmd_demo,
    "upload": cmd_upload,
    "query-text": cmd_query_text,
    "query-image": cmd_query_image,
    "query-geo": cmd_query_geo,
    "correct": cmd_correct,
    "list-annotations": cmd_list_annotations,
    "topics": cmd_topics,
    "backends": cmd_backends,
    "check-backends": cmd_check_backends,
}


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    config = AppConfig.from_env()
    handler = _DISPATCH[args.command]
    return handler(args, config)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
