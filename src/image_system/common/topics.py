"""Topic definitions for the event-driven pipeline.

The topic registry is the single source of truth for *who publishes what* and
*who subscribes to what*. Tests, documentation, and CLI introspection all read
from this registry so the architecture cannot drift between code and design.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TopicSubscription:
    topic: str
    publisher: str
    subscribers: tuple[str, ...]
    description: str


# --- Pipeline event topics ---------------------------------------------------

IMAGE_SUBMITTED = "image.submitted"
INFERENCE_COMPLETED = "inference.completed"
ANNOTATION_STORED = "annotation.stored"
EMBEDDING_CREATED = "embedding.created"
QUERY_SUBMITTED = "query.submitted"
QUERY_COMPLETED = "query.completed"
ANNOTATION_CORRECTED = "annotation.corrected"


TOPIC_REGISTRY: tuple[TopicSubscription, ...] = (
    TopicSubscription(
        topic=IMAGE_SUBMITTED,
        publisher="upload-service",
        subscribers=("inference-service",),
        description=(
            "A new image upload (with optional latitude/longitude) is ready "
            "for asynchronous detection."
        ),
    ),
    TopicSubscription(
        topic=INFERENCE_COMPLETED,
        publisher="inference-service",
        subscribers=("annotation-service",),
        description="Simulated object detection finished for an image.",
    ),
    TopicSubscription(
        topic=ANNOTATION_STORED,
        publisher="annotation-service",
        subscribers=("embedding-service",),
        description="Annotation document was written to the document database.",
    ),
    TopicSubscription(
        topic=EMBEDDING_CREATED,
        publisher="embedding-service",
        subscribers=("vector-index-service",),
        description="Image-level and object-level embeddings are ready for indexing.",
    ),
    TopicSubscription(
        topic=QUERY_SUBMITTED,
        publisher="cli-service",
        subscribers=("query-service",),
        description="A user submitted a text, image, or geo similarity search request.",
    ),
    TopicSubscription(
        topic=QUERY_COMPLETED,
        publisher="query-service",
        subscribers=("cli-service",),
        description="Query results are ready to display to the caller.",
    ),
    TopicSubscription(
        topic=ANNOTATION_CORRECTED,
        publisher="review-service",
        subscribers=("annotation-service", "embedding-service", "vector-index-service"),
        description=(
            "A human reviewer corrected an annotation; downstream services must "
            "update the document and re-index the embeddings."
        ),
    ),
)


VALID_TOPICS: frozenset[str] = frozenset(entry.topic for entry in TOPIC_REGISTRY)


def describe_topic(topic: str) -> TopicSubscription | None:
    for entry in TOPIC_REGISTRY:
        if entry.topic == topic:
            return entry
    return None
