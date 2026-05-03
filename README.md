# Event-Driven Image Annotation and Retrieval System

EC530 Project 2 — a master-level architecture exercise. The repository
implements every item on the whiteboard rubric:

| Tag | Whiteboard requirement                              | Where it lives                                                           |
| --- | --------------------------------------------------- | ------------------------------------------------------------------------ |
| P1  | **Tested pub-sub system**, online Redis.io ready    | `common/broker.py`, `adapters/redis_runtime.py`, `tests/test_redis_broker.py`, `tests/test_failure_modes.py` |
| P2  | **Document DB implemented**, online MongoDB Atlas   | `adapters/mongo_repository.py`, `tests/test_mongo_repository.py`         |
| P3  | **Simulated image processing / embeddings (lat-long)** | `services/inference.py`, `services/embedding.py`, `common/geo.py`, `simulation/fixtures.py` |
| P4  | **Embedding DB FAISS**                              | `adapters/faiss_repository.py`, `tests/test_faiss_repository.py`         |

The same architecture flips between **local in-memory mode** (default,
zero-config, deterministic for unit testing) and **cloud mode** (Redis Cloud,
MongoDB Atlas, FAISS) by setting environment variables — no service code
changes.

---

## TL;DR

```bash
cd "/Users/wangtianyi/Documents/course/EC 530/event-driven-image-annotation-system"

# 1. Run the full pipeline end-to-end (in-memory backends, no setup needed):
PYTHONPATH=src python3 -m image_system.cli demo

# 2. Run the test suite:
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 3. Try the CLI:
PYTHONPATH=src python3 -m image_system.cli topics
PYTHONPATH=src python3 -m image_system.cli query-text cat --target image --top-k 3
PYTHONPATH=src python3 -m image_system.cli query-geo --lat 42.3554 --lng -71.0640 --radius-km 20
```

---

## Architecture

```
┌──────┐  image.submitted   ┌────────────┐  inference.completed   ┌──────────────┐
│ CLI  │ ─────────────────▶ │ Inference  │ ─────────────────────▶ │ Annotation   │
└──┬───┘                    │  Service   │                        │  Service     │──┐
   │                        └────────────┘                        └──────┬───────┘  │
   │                                                                     │ owns DB  │ annotation.stored
   │                                                                     ▼          ▼
   │                                                              ┌────────────┐  ┌────────────┐
   │                                                              │ Document   │  │ Embedding  │
   │                                                              │ DB (Mongo) │  │  Service   │
   │                                                              └────────────┘  └─────┬──────┘
   │                                                                                    │
   │                                                                                    │ embedding.created
   │     query.submitted ─▶ Query ─▶ Vector Index Service ─▶ FAISS / In-memory  ◀──────┘
   │ ◀── query.completed   Service                          (image + object vectors,
   │                          ▲                              + lat/lng for geo search)
   │                          │
   └── correct ─▶ annotation.corrected ─▶ Annotation Service
                                          (re-emits annotation.stored,
                                           re-runs embeddings, re-indexes)
```

* **Topic registry** (`common/topics.py`) is the single source of truth for
  publisher / subscriber relationships. Tests, the CLI, and the docs all
  reference it.
* **Idempotency** (`common/idempotency.py`) is enforced per subscriber via a
  thread-safe `ProcessedEventTracker`.
* **Robustness** is guaranteed by `Event` schema validation at construction
  and by handler-exception isolation in the broker.
* **Eventual consistency** is exercised by the `BufferingBroker` and by the
  `annotation.corrected` re-indexing flow.
* **Accurate queries**: text / image / geo search all read the *current* state
  of the document store + vector index.

See `docs/architecture.md` for a full mermaid diagram and event-flow narrative.

---

## What "P3 simulation with lat-long" means

The instructor explicitly said **do not train models** and **do not implement
ANN algorithms**. The image-processing layer is therefore a *simulation*:

1. The `InferenceService` reads `sample_data/simulated_detections.json` and
   returns a deterministic list of detected objects per image.
2. The `EmbeddingService` produces deterministic 12-dimensional embeddings:
   - **Image embedding**: mean-pooled SHA-256-derived vectors over
     `[source, camera, model_version, ...labels..., geo_lat_<cell>, geo_lng_<cell>, geo_cell_<lat>_<lng>]`,
     L2-normalised.
   - **Object embedding**: `[label, source, x1//10, y1//10, x2//10, y2//10]`,
     mean-pooled and L2-normalised.
3. Latitude / longitude is therefore folded **into** the image embedding
   (similarity-by-content also rewards similarity-by-place) **and** is also
   stored separately for pure geographic queries.
4. After L2 normalisation, inner-product equals cosine similarity, so the
   FAISS `IndexFlatIP` and the in-memory cosine search produce the same
   ranking.

This is presented as a simulation, not a claim of representation learning.

---

## Configuration

`.env.example` documents every variable. The defaults boot the in-memory
pipeline with zero dependencies. To target the cloud backends:

```bash
# Redis Cloud (redis.io)
export BROKER_MODE=redis
export REDIS_URL=rediss://<user>:<pass>@<host>:<port>
export REDIS_USE_TLS=true            # implied by rediss:// but set explicitly
export REDIS_USERNAME=<user>          # optional, if not in URL
export REDIS_PASSWORD=<pass>          # optional, if not in URL

# MongoDB Atlas
export ANNOTATION_STORE=mongo
export MONGODB_URI="mongodb+srv://<user>:<pass>@<cluster>.mongodb.net"
export MONGODB_DATABASE=ec530_image_system
export ANNOTATION_COLLECTION=annotations

# FAISS (local index, in-process)
export VECTOR_STORE=faiss
export FAISS_DIMENSIONS=12

# Then verify connectivity:
PYTHONPATH=src python3 -m image_system.cli check-backends
PYTHONPATH=src python3 -m image_system.cli demo
```

Provided indexes:
* MongoDB: unique `image_id`, `2dsphere` on `location`.
* FAISS: `IndexFlatIP` on L2-normalised vectors.

---

## CLI

`python -m image_system.cli <subcommand>`. All output is JSON.

| Subcommand | Purpose |
| --- | --- |
| `demo` | Full end-to-end run with the simulated dataset. |
| `upload --image-id X --path P --source S [--lat LAT --lng LNG]` | Submit an image. |
| `query-text TEXT [--target image|object] [--top-k K]` | Cosine search by text. |
| `query-image IMAGE_ID [--target image|object] [--top-k K]` | Cosine search by stored image vector. |
| `query-geo --lat LAT --lng LNG [--radius-km R] [--top-k K]` | Haversine search. |
| `correct --image-id X --object-id O --new-label L [--note ... --status corrected]` | Issue an `annotation.corrected` event. |
| `list-annotations` | Print all annotation documents. |
| `topics` | Print the topic + service-contract registry. |
| `backends` | Print the resolved configuration. |
| `check-backends` | Ping Redis / MongoDB and report dependency status. |

---

## Test coverage

The 57-test suite is organised by purpose:

| File | What it covers |
| --- | --- |
| `tests/test_events.py` | Event schema, validation errors |
| `tests/test_broker.py` | In-memory broker delivery, dead-letter |
| `tests/test_event_generator.py` | Determinism, replay, malformed fixtures |
| `tests/test_idempotency.py` | `ProcessedEventTracker` |
| `tests/test_stage_two_pipeline.py` | Upload → inference → annotation |
| `tests/test_full_pipeline.py` | Upload → embed → index → text/image query |
| `tests/test_geo.py` | `GeoPoint`, haversine, geo tokens, cosine math |
| `tests/test_correction_flow.py` | `annotation.corrected` end-to-end |
| `tests/test_guarantees.py` | Idempotency, robustness, eventual consistency, accurate queries |
| `tests/test_failure_modes.py` | Duplicates, dropped, delayed, subscriber downtime |
| `tests/test_redis_broker.py` | Redis broker via fake client (skipped if `redis` missing) |
| `tests/test_mongo_repository.py` | Mongo adapter via fake client (skipped if `pymongo` missing) |
| `tests/test_faiss_repository.py` | FAISS adapter (skipped if `faiss-cpu` missing) |
| `tests/test_cli.py` | argparse CLI smoke |

Run all tests:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## What to show your instructor

1. `python3 -m image_system.cli topics` — proves topic registry, ownership.
2. `python3 -m image_system.cli demo` — full run including:
   * 4 documents stored in the (in-memory or Mongo) document DB
   * vector index populated with image + object vectors
   * text query, image query, and **geographic query** working
3. `python3 -m image_system.cli correct --image-id img_cat_demo --object-id img_cat_demo_obj_cat --new-label kitten` — proves the correction flow re-indexes the embeddings.
4. `python3 -m unittest discover -s tests -v` — 57 tests, including the 4 system guarantees and the 4 failure modes from the slides.
5. Flip `BROKER_MODE`, `ANNOTATION_STORE`, `VECTOR_STORE` to `redis`, `mongo`, `faiss` to switch to the cloud backends without changing code.
