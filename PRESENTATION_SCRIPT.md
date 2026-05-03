# Presentation Script — EC530 Project 2
**Event-Driven Image Annotation and Retrieval System**
Target time: 6–7 minutes (with ~30 s buffer for questions)

---

## Slide 1 · Title  *(≈ 20 s)*

> "Hi, I'm Tianyi Wang. My EC530 Project 2 is an **Event-Driven Image
> Annotation and Retrieval System**. The course is explicit that we are
> graded on architecture, testability, and design justification — not on
> training a model — so I built a fully working pub-sub pipeline with a
> document database, a vector index, and a geographic search path, all of
> which I'll demo with real verification output. Let me walk you through it."

**Cue:** Click to next slide.

---

## Slide 2 · Whiteboard rubric → implementation  *(≈ 35 s)*

> "Before anything else, here is the whiteboard rubric mapped directly to my
> code.
>
> - **P1**, the tested pub-sub system, lives in `common/broker.py` and the
>   Redis Cloud adapter; there's a dedicated `test_redis_broker.py`.
> - **P2**, the document database, is in `adapters/mongo_repository.py` —
>   it ships with both a unique `image_id` index and a `2dsphere` index.
> - **P3**, simulated image processing **plus lat-long**, lives in the
>   inference service, the embedding service, and `common/geo.py`.
> - **P4**, the embedding DB on FAISS, is in `adapters/faiss_repository.py`.
>
> All four are marked complete and the same architecture flips between
> in-memory and cloud backends purely by environment variables — no service
> code changes."

**Cue:** Click.

---

## Slide 3 · System architecture  *(≈ 50 s)*

> "Seven services, seven topics. The CLI publishes `image.submitted`. The
> inference service simulates detection and emits `inference.completed`. The
> annotation service writes the document and emits `annotation.stored`. The
> embedding service produces image- and object-level vectors and emits
> `embedding.created`. The vector-index service writes those vectors to
> FAISS or the in-memory store. The query service handles text, image, and
> geographic retrieval and replies with `query.completed`.
>
> The orange dashed loop at the bottom is `annotation.corrected` — when a
> reviewer changes a label, the document is updated, the embedding is
> recomputed, and the vector index is refreshed. Eventual consistency built in.
>
> One **ownership rule**, which the slides ask for explicitly: only the
> annotation service writes to the document DB, only the vector-index
> service writes to the vector DB. Every other service is stateless."

**Cue:** Click.

---

## Slide 4 · Why simulation, not a real model?  *(≈ 30 s)*

> "Three reasons. First, course direction — Slide 17 explicitly forbids
> training models or implementing ANN algorithms. Second, reproducibility:
> fixed SVG fixtures, fixed detection JSON, and SHA-256-derived embeddings
> mean the entire pipeline is deterministic, which is what makes unit
> testing of an event-driven system possible at all. Third, architectural
> focus — the detector is just a callable, so swapping in a real model is a
> single class change. The architecture is the point, not any specific
> model."

**Cue:** Click.

---

## Slide 5 · Document model for annotations (P2)  *(≈ 40 s)*

> "Here's one image record. Notice three things that make a document store
> the right call.
>
> First, **variable-length nested data** — each image has zero to N detected
> objects, each with bbox, confidence, and label. A relational schema would
> need a child table and a JOIN on every read.
>
> Second, **evolving fields**. Corrections add `review.notes` and
> `last_correction_event_id`. Model retrains add `model_version`. A
> document DB is schema-on-read, so I never run a migration.
>
> Third, **geo-aware**: the `location` is GeoJSON, which lets MongoDB build
> a `2dsphere` index and answer `$geoNear` in log-time. The local in-memory
> repo mirrors the same API with a haversine scan, so my tests stay
> backend-agnostic."

**Cue:** Click.

---

## Slide 6 · Simulated embeddings + lat-long (P3) — *the key contribution*  *(≈ 55 s)*

> "This is the most important slide. Latitude and longitude are a
> first-class signal in this system.
>
> The **image embedding** is built from a token bag: source, camera, model
> version, the labels, **plus three geo tokens** that snap latitude and
> longitude onto a roughly 11-kilometer grid. Each token gets a
> SHA-256-derived 12-dimensional vector; we mean-pool them and L2-normalise.
> Two important consequences: (a) close-by points share geo tokens and
> distant points don't, so place biases the embedding toward similar
> places; and (b) once we L2-normalise, **inner-product equals cosine
> similarity**, which is exactly what FAISS `IndexFlatIP` computes — so the
> in-memory and FAISS rankings match exactly.
>
> For pure geographic queries, I use the standard **haversine** formula
> with arcsin and squared sines, which stays numerically stable for small
> distances.
>
> Three query paths fall out: text query — embed the text and cosine
> top-k; image query — fetch the stored vector by `image_id`; and geo
> query — haversine distance bounded by a radius."

**Cue:** Click.

---

## Slide 7 · Vector retrieval pipeline (P4)  *(≈ 30 s)*

> "Step by step: when an `embedding.created` event arrives, the
> vector-index service upserts both image- and object-level vectors into
> FAISS — `IndexFlatIP` on L2-normalised vectors, which is cosine
> similarity. Each entry also carries the GeoJSON location, so cosine
> search and geographic search share a single store.
>
> When a correction happens, `remove_image()` clears all stale entries
> first, so an old `cat` label cannot leak into the index after I rename it
> to `kitten`.
>
> And, as I mentioned, swapping to Redis Cloud, MongoDB Atlas, and FAISS
> is just three environment variables. `runtime.py` is the only file that
> knows about those names."

**Cue:** Click.

---

## Slide 8 · Topic & service registry  *(≈ 25 s — quick page)*

> "This is the contract. `common/topics.py` is the single source of truth —
> tests, the CLI's `topics` subcommand, and the docs all read it, so the
> architecture cannot drift between code and design.
>
> On the right, only **annotation-service** and **vector-index-service**
> own data. Every other service is stateless. That's the explicit
> instructor constraint and it's encoded in `services/contracts.py`."

**Cue:** Click.

---

## Slide 9 · Local demo · verified end-to-end  *(≈ 50 s)*

> "Here's the actual output of `python -m image_system.cli demo` on my
> machine. **Four** annotation documents, **twelve** vector entries — four
> image vectors plus eight object vectors — three query types, and a
> self-similarity score of one, which is the identity test you want to see
> first.
>
> The four rows below are the live verification I ran:
>
> - `query-text "cat"` puts `img_cat_demo` first.
> - `query-image img_cat_demo` returns itself with score 1.000 — the
>   stored vector self-matches exactly.
> - `query-geo` at Boston with a 20-km radius returns the two Boston-area
>   images and excludes New York and San Francisco — distance 0.67 km for
>   `img_dog_demo`.
> - And after I issue a correction `cat → kitten`, the next text query
>   for `kitten` immediately finds `img_cat_demo`. That proves the
>   `annotation.corrected` flow re-runs embeddings and re-indexes
>   end-to-end."

**Cue:** Click.

---

## Slide 10 · Test coverage  *(≈ 30 s)*

> "**57 tests pass, zero failures, in 20 milliseconds.** The 9 skipped
> ones auto-skip when the `redis`, `pymongo`, or `faiss-cpu` packages
> aren't installed; my CI installs them and they all pass.
>
> The coverage covers schema validation, the broker, the event generator,
> idempotency, the upload-to-annotation flow, the full retrieval
> pipeline, the geo math, the correction flow, and — highlighted in
> orange — eight tests for the four system guarantees and five tests for
> the four failure modes the slides ask for. Plus the cloud adapters with
> fakes."

**Cue:** Click.

---

## Slide 11 · Guarantees × failure modes  *(≈ 40 s)*

> "These are the four system guarantees on the slides, each backed by a
> specific test name shown in orange.
>
> - **Idempotency** — a thread-safe `ProcessedEventTracker` means a
>   duplicate `event_id` never re-processes.
> - **Robustness** — `Event.validate()` runs at construction, the broker
>   isolates handler exceptions, and malformed events go to a dead-letter
>   queue.
> - **Eventual consistency** — a `BufferingBroker` simulates delayed
>   delivery, and `annotation.corrected` makes the system catch up.
> - **Accurate queries** — the index is cleared on correction, so cosine
>   and geo paths share consistent state.
>
> And below, the four failure modes — duplicates, dropped, delayed,
> subscriber-downtime — each has its own test that explicitly **injects**
> the failure. None of these are claims; they are all assertions in the
> test file."

**Cue:** Click.

---

## Slide 12 · Summary  *(≈ 25 s)*

> "To wrap up: this is a **runnable, testable, explainable event-driven
> system**. P1 — pub-sub with Redis Cloud support, TLS, AUTH, a worker
> thread, and a DLQ. P2 — a document store with a 2dsphere geo index. P3
> — deterministic embeddings with latitude and longitude folded in as
> first-class tokens. P4 — FAISS inner-product cosine plus a haversine
> geo path side by side.
>
> Thank you. I'm happy to take questions, and I have the live CLI ready
> if you want to see any specific query."

**Cue:** End.

---

## Live demo backup commands

If a demo is requested live, run these in order. Each prints clean JSON.

```bash
cd "/Users/wangtianyi/Documents/course/EC 530/event-driven-image-annotation-system"

# 1) prove all 57 tests pass
PYTHONPATH=src python3 -m unittest discover -s tests -v 2>&1 | tail -5

# 2) print the topic / service registry
PYTHONPATH=src python3 -m image_system.cli topics | head -40

# 3) full end-to-end demo
PYTHONPATH=src python3 -m image_system.cli demo

# 4) one geographic query
PYTHONPATH=src python3 -m image_system.cli query-geo --lat 42.3554 --lng -71.0640 --radius-km 20

# 5) the correction story (most dramatic)
PYTHONPATH=src python3 -m image_system.cli correct \
    --image-id img_cat_demo \
    --object-id img_cat_demo_obj_cat \
    --new-label kitten

# 6) re-query — proves the index updated
PYTHONPATH=src python3 -m image_system.cli query-text kitten --target object --top-k 2
```

---

## Q&A — likely questions and how to answer

| Question the instructor may ask | One-line answer |
| --- | --- |
| "Why a document DB and not SQL?" | Variable nested objects, evolving fields, schema-on-read; show `objects[]` array in the document on slide 5. |
| "How does idempotency actually work?" | Per-subscriber `ProcessedEventTracker` with a thread-safe lock; duplicate `event_id` returns `False` from `should_process()`. |
| "Why hash-derived embeddings?" | Deterministic, fast, gives near-orthogonal token vectors; lets the whole pipeline be reproducibly tested without a model. |
| "Why FAISS `IndexFlatIP` and not L2?" | After L2 normalisation inner-product equals cosine; matches what the in-memory cosine search returns, so backends are interchangeable. |
| "What if Redis loses a message?" | DLQ in `RedisPubSubBroker`; tests inject a drop via `BufferingBroker.flush(drop_event_ids=...)`; replay through the event generator restores state. |
| "Where does lat/lng go in the embedding?" | Three geo tokens snapped to a 0.1° grid are appended to the token bag; mean-pooled with the rest, L2-normalised. |
| "How would you swap in a real detector?" | Replace `DetectionFn` callable; the inference service signature doesn't change. |
| "Did you really test all 4 failure modes?" | Yes — `tests/test_failure_modes.py`, with one TestCase class per failure mode. |

---

## Pacing reference

| Slide | Time | Cumulative |
| --- | --- | --- |
| 1  Title | 0:20 | 0:20 |
| 2  Rubric → impl | 0:35 | 0:55 |
| 3  Architecture | 0:50 | 1:45 |
| 4  Why simulation | 0:30 | 2:15 |
| 5  Document model | 0:40 | 2:55 |
| 6  Embedding + lat-long | 0:55 | 3:50 |
| 7  Vector retrieval | 0:30 | 4:20 |
| 8  Registry | 0:25 | 4:45 |
| 9  Local demo | 0:50 | 5:35 |
| 10 Test coverage | 0:30 | 6:05 |
| 11 Guarantees × failure modes | 0:40 | 6:45 |
| 12 Summary | 0:25 | 7:10 |

Total: **~7:10**, well within an 8-minute slot. If you need to compress to
5 minutes, trim slide 4 and slide 11 to one sentence each and skip the
full demo on slide 9 in favour of just the KPI tiles.
