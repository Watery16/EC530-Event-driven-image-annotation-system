"""Configuration helpers for local, simulation, and cloud-backed runs.

The same dataclass is used by tests, the demo script, and the CLI. Every
field has a sane default so the in-memory pipeline boots with no env vars,
and every field is overridable from the environment so the cloud backends
(Redis Cloud, MongoDB Atlas, FAISS) can be enabled without code changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class AppConfig:
    # Backend selection ------------------------------------------------------
    broker_mode: str = "inmemory"               # {inmemory, redis}
    annotation_store: str = "inmemory"          # {inmemory, mongo}
    vector_store: str = "inmemory"              # {inmemory, faiss}

    # Redis (P1, supports redis.io / Redis Cloud) ----------------------------
    redis_url: str = "redis://localhost:6379/0"
    redis_use_tls: bool = False                 # set True for rediss://, Redis Cloud
    redis_username: str | None = None
    redis_password: str | None = None
    redis_socket_timeout: float = 5.0

    # Mongo (P2, supports MongoDB Atlas) -------------------------------------
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "ec530_image_system"
    annotation_collection: str = "annotations"
    mongodb_app_name: str = "ec530-event-driven-image-system"
    mongodb_server_selection_timeout_ms: int = 5000

    # Simulation / vector params (P3, P4) ------------------------------------
    faiss_dimensions: int = 12
    top_k_default: int = 3
    geo_radius_km_default: float = 50.0
    sample_data_path: str = "sample_data/images.json"
    simulation_detection_path: str = "sample_data/simulated_detections.json"

    # ------------------------------------------------------------------ env

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            broker_mode=os.getenv("BROKER_MODE", "inmemory"),
            annotation_store=os.getenv("ANNOTATION_STORE", "inmemory"),
            vector_store=os.getenv("VECTOR_STORE", "inmemory"),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
            redis_use_tls=_get_bool("REDIS_USE_TLS", False),
            redis_username=os.getenv("REDIS_USERNAME"),
            redis_password=os.getenv("REDIS_PASSWORD"),
            redis_socket_timeout=float(os.getenv("REDIS_SOCKET_TIMEOUT", "5.0")),
            mongodb_uri=os.getenv("MONGODB_URI", "mongodb://localhost:27017"),
            mongodb_database=os.getenv("MONGODB_DATABASE", "ec530_image_system"),
            annotation_collection=os.getenv("ANNOTATION_COLLECTION", "annotations"),
            mongodb_app_name=os.getenv("MONGODB_APP_NAME", "ec530-event-driven-image-system"),
            mongodb_server_selection_timeout_ms=int(
                os.getenv("MONGODB_SERVER_SELECTION_TIMEOUT_MS", "5000")
            ),
            faiss_dimensions=int(os.getenv("FAISS_DIMENSIONS", "12")),
            top_k_default=int(os.getenv("TOP_K_DEFAULT", "3")),
            geo_radius_km_default=float(os.getenv("GEO_RADIUS_KM_DEFAULT", "50.0")),
            sample_data_path=os.getenv("SAMPLE_DATA_PATH", "sample_data/images.json"),
            simulation_detection_path=os.getenv(
                "SIMULATION_DETECTION_PATH",
                "sample_data/simulated_detections.json",
            ),
        )

    # ------------------------------------------------------------ path utils

    def resolve_sample_data_path(self, project_root: Path) -> Path:
        return project_root / self.sample_data_path

    def resolve_detection_data_path(self, project_root: Path) -> Path:
        return project_root / self.simulation_detection_path
