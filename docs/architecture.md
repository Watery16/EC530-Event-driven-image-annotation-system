# Architecture

This project ships a single architecture that runs in two modes:

* **Local / simulation mode** — `InMemoryBroker`, `InMemoryAnnotationRepository`,
  `InMemoryVectorIndexRepository`, deterministic detector fixtures. Zero
  dependencies, used for unit tests and the default demo.
* **Cloud mode** — `RedisPubSubBroker` (Redis / Redis Cloud / redis.io),
  `MongoAnnotationRepository` (MongoDB / Atlas), `FaissVectorIndexRepository`
  (FAISS `IndexFlatIP`). Same service code; only the wiring changes.

## Event flow

```mermaid
flowchart LR
    CLI["CLI Service"] -->|"image.submitted"| Broker[("Broker / Redis")]
    Broker --> Inference["Inference Service<br/>(simulation)"]
    Inference -->|"inference.completed"| Broker
    Broker --> Annotation["Annotation Service"]
    Annotation -->|"annotation.stored"| Broker
    Broker --> Embedding["Embedding Service<br/>(folds lat/lng tokens)"]
    Embedding -->|"embedding.created"| Broker
    Broker --> VectorIndex["Vector Index Service"]

    CLI -->|"query.submitted (text/image/geo)"| Broker
    Broker --> Query["Query Service"]
    Query -->|"query.completed"| Broker
    Broker --> CLI

    CLI -->|"annotation.corrected"| Broker
    Broker --> Annotation
    Annotation --> DocumentDB[("Document DB<br/>Mongo / InMemory")]
    VectorIndex --> VectorDB[("Vector DB<br/>FAISS / InMemory")]
    Query --> DocumentDB
    Query --> VectorDB
```

## Topic registry

| Topic | Publisher | Subscribers | Notes |
| --- | --- | --- | --- |
| `image.submitted` | upload-service | inference-service | carries optional GeoJSON `location` |
| `inference.completed` | inference-service | annotation-service | objects array, model_version |
| `annotation.stored` | annotation-service | embedding-service | also emitted on correction |
| `embedding.created` | embedding-service | vector-index-service | image + object vectors, location |
| `query.submitted` | cli-service | query-service | `query_type ∈ {text, image, geo}` |
| `query.completed` | query-service | cli-service | enriched matches |
| `annotation.corrected` | review-service | annotation-service, embedding-service, vector-index-service | reviewer edits |

`common/topics.py` is the single source of truth and the test suite consults
it so the diagram never drifts from the code.

## Service ownership

Only one service is the *owner* of any persistent store. This matches the
instructor's explicit constraint.

| Service | Owns data | Reads from |
| --- | --- | --- |
| upload-service | none | n/a |
| inference-service | none | n/a |
| **annotation-service** | **document DB** | n/a |
| embedding-service | none | document DB (read-only) |
| **vector-index-service** | **vector DB** | document DB (read-only) |
| query-service | none | vector DB + document DB (read-only) |
| review-service / cli-service | none | n/a |

`services/contracts.py` encodes this list and tests assert that no other
service writes to either store.

## Lat-long handling (P3)

1. **Upload**: `UploadService.submit_image(..., location=...)` accepts a
   `GeoPoint` / dict / `[lng, lat]` tuple, validates WGS-84 ranges, and stores
   it as GeoJSON in the event payload.
2. **Inference**: passes the location through unchanged — the simulated
   detector itself is location-agnostic.
3. **Annotation**: stores the GeoJSON in the document. In Mongo mode the
   `2dsphere` index is created at startup so `$geoNear` queries are O(log n).
4. **Embedding**: the image embedding is built from
   `[source, camera, model_version, ...labels..., geo_tokens(location)]`.
   The geo tokens snap coordinates to a 0.1° grid (~11 km) so close points
   share tokens and distant points do not.
5. **Vector index**: each entry carries the GeoJSON location alongside the
   vector. The repository exposes both `search` (cosine) and `search_geo`
   (haversine, `radius_km`-bounded).
6. **Query**: `query_type="geo"` ranks images by haversine distance from a
   query `(lat, lng)`. Results are enriched with the document's labels and
   source so the caller sees a complete record.

## Failure handling

| Failure mode | How the system handles it |
| --- | --- |
| Duplicates | `ProcessedEventTracker` is consulted on every handler call. |
| Dropped messages | `BufferingBroker.flush(drop_event_ids=...)` simulates this in tests. The system does not crash; replay restores convergence. |
| Delayed delivery | `BufferingBroker` defers dispatch until `flush()`. |
| Subscriber downtime | A subscriber attached after publish can be re-fed via the broker's `published_events` log. |
| Malformed events | `Event.from_dict` raises `EventValidationError`; `InMemoryBroker.publish_raw` and `RedisPubSubBroker.poll` route those to the dead-letter queue. |
| Handler crashes | The broker captures the exception in `handler_failures` instead of propagating, so other subscribers continue to run. |

## Backend swap

```python
from image_system.config import AppConfig
from image_system.services.pipeline import build_configured_full_pipeline

config = AppConfig.from_env()
pipeline = build_configured_full_pipeline(config)
```

The factory in `runtime.py` selects the broker and repository based on the
config, and `pipeline._build_pipeline_from_components` wires the same set of
services regardless of backend.
