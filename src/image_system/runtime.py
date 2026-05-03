"""Runtime factory helpers for swapping local, simulation, and cloud backends.

The intent is *configuration-driven backend selection*: every service in the
pipeline is the same regardless of which broker / repository is wired in.
"""

from __future__ import annotations

from typing import Any

from image_system.adapters.faiss_repository import FaissVectorIndexRepository
from image_system.adapters.mongo_repository import MongoAnnotationRepository
from image_system.adapters.redis_runtime import RedisPubSubBroker
from image_system.common.broker import InMemoryBroker
from image_system.config import AppConfig
from image_system.services.repositories import (
    InMemoryAnnotationRepository,
    InMemoryVectorIndexRepository,
)


def create_broker(config: AppConfig) -> Any:
    if config.broker_mode == "inmemory":
        return InMemoryBroker()
    if config.broker_mode == "redis":
        return RedisPubSubBroker(
            redis_url=config.redis_url,
            use_tls=config.redis_use_tls,
            username=config.redis_username,
            password=config.redis_password,
            socket_timeout=config.redis_socket_timeout,
        )
    raise ValueError(f"Unsupported broker mode: {config.broker_mode}")


def create_annotation_repository(config: AppConfig) -> Any:
    if config.annotation_store == "inmemory":
        return InMemoryAnnotationRepository()
    if config.annotation_store == "mongo":
        return MongoAnnotationRepository(
            uri=config.mongodb_uri,
            database=config.mongodb_database,
            collection=config.annotation_collection,
            app_name=config.mongodb_app_name,
            server_selection_timeout_ms=config.mongodb_server_selection_timeout_ms,
        )
    raise ValueError(f"Unsupported annotation store: {config.annotation_store}")


def create_vector_repository(config: AppConfig) -> Any:
    if config.vector_store == "inmemory":
        return InMemoryVectorIndexRepository()
    if config.vector_store == "faiss":
        return FaissVectorIndexRepository(dimensions=config.faiss_dimensions)
    raise ValueError(f"Unsupported vector store: {config.vector_store}")
