"""Deterministic embedding utilities for the simulated image-processing layer.

The course explicitly forbids training a real model, so the *embedding
service* uses a hash-based deterministic embedder that has the relevant
properties of a real one for testing the system:

1. Same tokens → same vector (idempotency / replay safety).
2. Independent tokens → near-orthogonal vectors (so unrelated images do not
   collide in cosine space).
3. Mean pooling of token vectors gives an image-level vector that drifts
   toward the centroid of its constituent tokens.
4. After L2 normalisation, ``inner_product == cosine_similarity``, which
   matches what FAISS ``IndexFlatIP`` computes — so the in-memory and FAISS
   backends produce the same ranking.

This is presented as a *simulation* of an embedding model, not a claim of
representation learning. It exists purely to exercise the architecture.
"""

from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence


def _token_to_vector(token: str, dimensions: int) -> list[float]:
    """Map a single token to a deterministic real-valued vector in [-1, 1]^d.

    We reuse the SHA-256 digest in two passes to allow ``dimensions`` up to
    64 without collisions. Each byte ``b`` maps to ``(b / 127.5) - 1.0`` so
    the values are roughly centred at zero.
    """
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    if dimensions > len(digest):
        # Extend deterministically by hashing the digest itself.
        digest = digest + hashlib.sha256(digest).digest()
    return [(digest[i] / 127.5) - 1.0 for i in range(dimensions)]


def normalize(vector: Sequence[float]) -> list[float]:
    """Return ``v / ||v||_2`` (or zeros if the vector has zero magnitude)."""
    magnitude = math.sqrt(sum(value * value for value in vector))
    if magnitude == 0:
        return [0.0 for _ in vector]
    return [value / magnitude for value in vector]


def mean_pool(vectors: Iterable[Sequence[float]], dimensions: int) -> list[float]:
    """Component-wise mean of a stream of ``dimensions``-D vectors."""
    total = [0.0] * dimensions
    count = 0
    for vector in vectors:
        count += 1
        for index, value in enumerate(vector):
            total[index] += value
    if count == 0:
        return total
    return [value / count for value in total]


class DeterministicEmbedder:
    """Token-bag embedder used as a stand-in for a real vision/text model."""

    def __init__(self, dimensions: int = 12) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed_tokens(self, tokens: Iterable[str]) -> list[float]:
        cleaned = [token.strip().lower() for token in tokens if token and str(token).strip()]
        if not cleaned:
            return [0.0] * self.dimensions
        pooled = mean_pool(
            (_token_to_vector(token, self.dimensions) for token in cleaned),
            self.dimensions,
        )
        return normalize(pooled)

    def embed_text(self, text: str) -> list[float]:
        # Replace punctuation-ish underscores so "fruit_stall" matches "fruit".
        return self.embed_tokens(text.replace("_", " ").replace("-", " ").split())


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Inner product of two normalised vectors == cosine similarity.

    Returns 0.0 on dimension mismatch or empty input rather than raising,
    because the query path needs to be defensive against malformed embeddings.
    """
    if not left or not right or len(left) != len(right):
        return 0.0
    return sum(l * r for l, r in zip(left, right))
