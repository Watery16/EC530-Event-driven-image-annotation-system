"""Helpers for wiring local, simulation, and cloud-backed pipelines.

Three flavours are exposed:

* :func:`build_stage_two_pipeline` — upload → inference → annotation only.
* :func:`build_full_pipeline` — full local in-memory stack with embeddings,
  vector index, query service, and CLI facade.
* :func:`build_configured_full_pipeline` — same wiring but using whatever
  backend the :class:`AppConfig` selects (Redis / Mongo / FAISS).

The ``detector`` argument lets every test inject a deterministic stub.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from image_system.common.broker import InMemoryBroker
from image_system.config import AppConfig
from image_system.runtime import (
    create_annotation_repository,
    create_broker,
    create_vector_repository,
)
from image_system.services.annotation import AnnotationService
from image_system.services.cli import CLIService
from image_system.services.embedding import EmbeddingService
from image_system.services.inference import (
    DetectionFn,
    InferenceService,
    default_mock_detector,
)
from image_system.services.query import QueryService
from image_system.services.repositories import (
    InMemoryAnnotationRepository,
    InMemoryVectorIndexRepository,
)
from image_system.services.upload import UploadService
from image_system.services.vector_index import VectorIndexService
from image_system.simulation.fixtures import SimulationDataset


# ----------------------------------------------------------------- bundles


@dataclass
class StageTwoPipeline:
    broker: Any
    repository: Any
    upload_service: UploadService
    inference_service: InferenceService
    annotation_service: AnnotationService


@dataclass
class FullPipeline:
    broker: Any
    annotation_repository: Any
    vector_repository: Any
    upload_service: UploadService
    inference_service: InferenceService
    annotation_service: AnnotationService
    embedding_service: EmbeddingService
    vector_index_service: VectorIndexService
    query_service: QueryService
    cli_service: CLIService


# --------------------------------------------------------------- builders


def build_stage_two_pipeline(detector: DetectionFn | None = None) -> StageTwoPipeline:
    broker: Any = InMemoryBroker()
    repository: Any = InMemoryAnnotationRepository()
    upload_service = UploadService(broker=broker)
    inference_service = InferenceService(broker=broker, detector=detector or default_mock_detector)
    annotation_service = AnnotationService(broker=broker, repository=repository)

    inference_service.start()
    annotation_service.start()

    return StageTwoPipeline(
        broker=broker,
        repository=repository,
        upload_service=upload_service,
        inference_service=inference_service,
        annotation_service=annotation_service,
    )


def build_full_pipeline(
    detector: DetectionFn | None = None,
    *,
    broker: Any | None = None,
    annotation_repository: Any | None = None,
    vector_repository: Any | None = None,
) -> FullPipeline:
    return _build_pipeline_from_components(
        broker=broker or InMemoryBroker(),
        annotation_repository=annotation_repository or InMemoryAnnotationRepository(),
        vector_repository=vector_repository or InMemoryVectorIndexRepository(),
        detector=detector or default_mock_detector,
    )


def build_configured_full_pipeline(
    config: AppConfig, detector: DetectionFn | None = None
) -> FullPipeline:
    broker = create_broker(config)
    annotation_repository = create_annotation_repository(config)
    vector_repository = create_vector_repository(config)
    return _build_pipeline_from_components(
        broker=broker,
        annotation_repository=annotation_repository,
        vector_repository=vector_repository,
        detector=detector or default_mock_detector,
    )


def build_simulation_pipeline(
    config: AppConfig,
    project_root: Path,
    *,
    external_backends: bool = False,
) -> tuple[FullPipeline, SimulationDataset]:
    dataset = SimulationDataset.load(
        project_root, config.sample_data_path, config.simulation_detection_path
    )
    if external_backends:
        pipeline = build_configured_full_pipeline(config, detector=dataset.detector)
    else:
        pipeline = build_full_pipeline(detector=dataset.detector)
    return pipeline, dataset


# --------------------------------------------------------------- internal


def _build_pipeline_from_components(
    *,
    broker: Any,
    annotation_repository: Any,
    vector_repository: Any,
    detector: DetectionFn,
) -> FullPipeline:
    upload_service = UploadService(broker=broker)
    inference_service = InferenceService(broker=broker, detector=detector)
    annotation_service = AnnotationService(broker=broker, repository=annotation_repository)
    embedding_service = EmbeddingService(broker=broker, annotation_repository=annotation_repository)
    vector_index_service = VectorIndexService(
        broker=broker,
        vector_repository=vector_repository,
        annotation_repository=annotation_repository,
    )
    query_service = QueryService(
        broker=broker,
        vector_index_service=vector_index_service,
        annotation_repository=annotation_repository,
        embedding_service=embedding_service,
    )
    cli_service = CLIService(broker=broker, upload_service=upload_service)

    inference_service.start()
    annotation_service.start()
    embedding_service.start()
    vector_index_service.start()
    query_service.start()
    cli_service.start()

    return FullPipeline(
        broker=broker,
        annotation_repository=annotation_repository,
        vector_repository=vector_repository,
        upload_service=upload_service,
        inference_service=inference_service,
        annotation_service=annotation_service,
        embedding_service=embedding_service,
        vector_index_service=vector_index_service,
        query_service=query_service,
        cli_service=cli_service,
    )
