# Architecture Note

## Pipeline Overview

Two parallel browser streams (camera JPEG frames and 16kHz PCM microphone audio) converge at FastAPI WebSocket `/ws/live` (or `/ws`). Audio drives real-time voice dialogue and asynchronous tool calls via Gemini Live, while an active sweep routes sampled frames through asynchronous vision pipelines and post-sweep processing orchestrated by `SweepManager`.

```text
Mobile / Desktop Browser (static/app.js)
  ├── Mic Audio (PCM16 16kHz mono) ──┐
  ├── Camera (JPEG 640w, q=0.65) ──────┼──▶ FastAPI WebSocket (/ws/live, server.py)
  └── Mode / Controls (shelf / room) ──┘          │
                                                  ├──▶ Gemini Live API (v1beta Bidi, "Alex")
                                                  │       └── 7 NON_BLOCKING tools:
                                                  │             set_sweep_task, detect_books_in_frame,
                                                  │             calibrate_scale (shelf/room/custom_object),
                                                  │             measure_room, price_library (deferred mid-sweep),
                                                  │             log_non_book_item, generate_claim_packet
                                                  │
                                                  └──▶ SweepManager (isolated shelf_frames vs room_frames)
                                                          ├── Bookshelf mode:
                                                          │     FrameSampler.should_capture() (2 fps, max 180)
                                                          │     ──▶ detect_spines() [Semaphore(3), conf >= 0.35]
                                                          │     ──▶ identify_books_batch() [OCR cache]
                                                          │     ──▶ BookTracker (0.65 / long-title bypass) ──▶ WS inventory_update
                                                          └── Room mode:
                                                                store room_frames + room_anchor_frames (skip spine OCR)

Post-Sweep Stage (SweepManager._run_post_sweep):
  Bookshelf: drain frames ──▶ reconcile_book_list() + apply_reconciliation() (final count)
             ──▶ auto_calibrate(scope="shelf") ──▶ measure_spines()
             ──▶ price_library() once [Semaphore(5): Cache ─▶ Open Library ─▶ Google Books ─▶ estimate_price()]
             ──▶ scan_frames_for_non_books(shelf_frames, every 5th, Semaphore(3))
  Room:      auto_calibrate(scope="room", room_anchor_frames) ──▶ estimate_room_surfaces(room_frames) ─▶ WS measurement_update
  Combined:  validate_inventory() ─▶ generate_claim_packet() (+ optional ADK review) ─▶ WS claim_packet_ready
```

## Models

| Task | Model | Why |
|------|-------|-----|
| Voice & video live agent ("Alex") | `gemini-3.8-live` *(overridable via Setup/probe)* | Low-latency bidirectional `v1beta` audio/video streaming with `NON_BLOCKING` function calling & task-mode coaching |
| Spine detection & bounding boxes | `gemini-3.8-flash` *(fallback: `3.1-flash-lite` → `3.5-flash-lite` → `3.6-flash` → `2.5-flash`)* | Structured JSON array of rotated/vertical spine text + pixel bounding boxes (`conf < 0.35` & card text dropped) |
| Title/author OCR & consolidation | Same Flash chain (`ocr_pipeline.py`) | Batched per-frame cleanup (`identify_books_batch`) + post-sweep `reconcile_book_list()` dedup before final count |
| Scale calibration & room surfaces | Same Flash chain (`measurement.py`) | Dual-scope JSON passes detect reference cards, spoken `custom_object` anchors, shelf spacing, door frames, and room extents |
| Non-book detection | Same Flash chain (`non_book_detector.py`) | Structured JSON classification (`decorative`, `electronic`, `personal`, `functional`, `media`) on shelf frames only |

Using a single Gemini Flash family for all vision/OCR steps eliminates native CV dependencies (YOLO/Tesseract/OpenCV) while allowing round-robin key rotation and automatic fallback across Flash variants via `api_keys.py`.

## Scale and Measurement

Physical scale (`pixels_per_cm`) is tracked independently for **shelf** (`calibration`, `scope="shelf"`) and **room** (`room_calibration`, `scope="room"`, backed by `room_anchor_frames`) across five priority levels in `measurement.py` (`auto_calibrate()`):

1. **Spoken custom reference (`calibrate_from_custom_object`):** When the user states a visible object's dimensions in speech (e.g., bag on wall `48 × 30 cm`), Gemini Flash locates it in pixels to derive `pixels_per_cm` and lock a room or shelf anchor.
2. **Standard reference object (`calibrate_from_reference_object`):** Detects a user-held `credit_card` (`8.56 × 5.398 cm`), `us_dollar_bill` (`15.6 × 6.6 cm`), `standard_ruler` (`30.0 × 2.5 cm`), or `a4_paper` (`29.7 × 21.0 cm`) in pixel coordinates.
3. **Known shelf geometry (`calibrate_from_shelf_spacing`):** Measures vertical shelf opening in pixels against standard dimensions (`ikea_billy`: `28.0 cm`, `ikea_kallax`: `33.0 cm`, `ikea_expedit`: `33.0 cm`, `generic_standard`: `26.0 cm`).
4. **Standard door frame (`calibrate_from_door`):** Uses a visible door opening (`203.2 cm` standard height) when no closer reference is found.
5. **Fallback estimate (`ScaleCalibration` `"estimated"`):** Defaults to `10.0 px/cm` (`confidence=0.25`) and is explicitly labeled `"estimated"` — never surfaced as `"measured"`.

`measure_spines()` converts each consolidated `TrackedBook`'s `spine_height_px` and `spine_width_px` to cm (`px / pixels_per_cm`), and `estimate_room_surfaces()` estimates `floor_area_m2`, `wall_area_m2`, `ceiling_height_m`, `room_width_m`, and `room_depth_m` across sampled `room_frames` using visual geometry, locked `room_calibration`, or explicit `user_room_size`.

## Pricing Pipeline

Replacement values in `pricing.py` are strictly non-LLM:

1. **Cache (`PriceCache`):** Checks normalized `(title, author)` and `isbn` in memory.
2. **Open Library (`lookup_open_library`):** Queries `openlibrary.org/search.json` (fuzzy title match threshold `0.6`) primarily to resolve ISBN-13 / ISBN-10.
3. **Google Books (`lookup_google_books`):** Queries `googleapis.com/books/v1/volumes` by ISBN first, falling back to `intitle:` + `inauthor:`. Skips `NOT_FOR_SALE`/`FREE`, prefers `listPrice` then `retailPrice`, retries HTTP `429` once after `2s`, and converts `GBP` (`×1.27`), `EUR` (`×1.09`), `CAD` (`×0.74`), and `AUD` (`×0.65`) to `USD`.
4. **Deterministic formula (`estimate_price`):** Classifies format from physical dimensions (`paperback` `$14.99`, `hardcover` `$27.99` if `height > 23 cm` and `width > 2.5 cm`, `large_format` `$35.00` if `height > 28 cm`), scales by estimated pages (`spine_width_cm * 100`: `<200` `×0.8`, `>400` `×1.15`, `>600` `×1.3`), rounds to `.99` with a `$5.99` floor, and sets `source="estimated"`, `confidence=0.4`.

Non-book item values come deterministically from `CATEGORY_VALUES` in `non_book_detector.py` unless explicitly supplied by the policyholder via `log_non_book_item`.

## Concurrency & Resource Management

- **Key rotation & fallback (`api_keys.py`):** Server-managed env keys rotate round-robin with `60s` cooldowns on `429 RESOURCE_EXHAUSTED` and treat `TimeoutError`, `503`/`504`/`404` as retryable model/key fallbacks; explicit user-entered session keys always pin strictly to that user's key.
- **Bounded parallelism:** `asyncio.Semaphore(3)` caps concurrent spine/OCR and non-book Vision tasks; `asyncio.Semaphore(5)` caps concurrent pricing HTTP lookups.
- **Frame throttling & cap:** Client emits ~`2 fps` (`500ms`); `FrameSampler` / `SweepManager` keep isolated `shelf_frames` and `room_frames` buffers (capped at `max_stored_frames = 180` each).
- **Consolidate-then-price post-sweep:** `SweepManager._run_post_sweep()` runs sequentially per active sweep (dirty flag tracked independently via `_shelf_dirty` / `_room_dirty`) and enforces `price_library` deferral mid-sweep so consolidation finalizes unique book count before pricing runs once.

## State Management & Claim Packet Assembly

`SweepManager` owns the session state machine (`IDLE` → `GREETING` → `CALIBRATING` → `SWEEPING` → `PROCESSING` → `COMPLETE`) and active `sweep_mode` (`bookshelf_sweep` | `room_measurement`) synchronized to `IntakeSession` in `server.py`. `BookTracker` merges repeat sightings across frames (`0.65` normalized similarity threshold, with a `>= 12`-char `>= 0.90` title similarity bypass for co-author splits) followed by `apply_reconciliation()` after `reconcile_book_list()`; `NonBookTracker` deduplicates at `0.7`.

At completion, `claim_packet.py` merges both shelf and room sweep outputs, runs non-gatekeeping `validate_inventory()` checks, computes `overall_confidence` (`0.40 * avg_price_conf + 0.30 * cal_conf + 0.20 * avg_det_conf + 0.10 * room_conf`), totals USD line items in Python, optionally attaches ADK `SequentialAgent` review metadata (`agent.run_adk_claim_workflow()`), and generates the spoken summary via `generate_voice_summary()`.
