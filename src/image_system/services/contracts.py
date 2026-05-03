"""Service ownership definitions used in architecture documentation and tests.

The instructor's slides require that *only one service* own each data store.
This registry is consulted by tests so an accidental violation of that
invariant fails CI.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServiceContract:
    name: str
    owns_data: str
    responsibility: str


SERVICE_CONTRACTS: tuple[ServiceContract, ...] = (
    ServiceContract(
        name="cli-service",
        owns_data="No persistent store",
        responsibility=(
            "Accepts uploads, queries (text/image/geo), and corrections; "
            "publishes the corresponding events; displays completed results."
        ),
    ),
    ServiceContract(
        name="upload-service",
        owns_data="No persistent store",
        responsibility=(
            "Validates upload metadata, parses optional latitude/longitude, "
            "and emits image.submitted."
        ),
    ),
    ServiceContract(
        name="inference-service",
        owns_data="No persistent store",
        responsibility=(
            "Simulates object detection (or runs the fixture-based detector) "
            "and emits inference.completed; forwards location metadata."
        ),
    ),
    ServiceContract(
        name="annotation-service",
        owns_data="Document database (Mongo / in-memory)",
        responsibility=(
            "Sole owner of the annotation document store; subscribes to "
            "inference.completed and annotation.corrected; emits "
            "annotation.stored on every write."
        ),
    ),
    ServiceContract(
        name="embedding-service",
        owns_data="No persistent store",
        responsibility=(
            "Generates deterministic image-level and object-level embeddings, "
            "folding latitude/longitude into the image embedding tokens; "
            "emits embedding.created."
        ),
    ),
    ServiceContract(
        name="vector-index-service",
        owns_data="Vector index (FAISS / in-memory)",
        responsibility=(
            "Sole owner of similarity-search state. Indexes embeddings for "
            "text/image cosine search and image-level geographic search."
        ),
    ),
    ServiceContract(
        name="query-service",
        owns_data="No persistent store",
        responsibility=(
            "Coordinates text / image / geo retrieval, enriches matches "
            "with annotation context, and emits query.completed."
        ),
    ),
    ServiceContract(
        name="review-service",
        owns_data="No persistent store",
        responsibility=(
            "Issues annotation.corrected events on behalf of human reviewers; "
            "represented at runtime by the CLI service for demo purposes."
        ),
    ),
)
