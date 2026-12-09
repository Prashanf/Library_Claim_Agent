> **⚠️ Evaluation License:** This repository is shared under an evaluation-only
> license. See [LICENSE](./LICENSE) for terms. No commercial use, redistribution,
> or derivative work rights are granted. All intellectual property remains with
> the author.

---

# Library Contents Claim Agent

A live voice-and-vision insurance claim assistant that guides a policyholder through separate **Bookshelf Sweep** and **Room Measure** camera scans—cataloging and consolidating unique books, estimating physical spine and room dimensions from visual or spoken references, retrieving verifiable replacement prices once, logging non-book shelf items, and exporting a validated `claim_packet.json` + HTML report.

## What This Is

Library Contents Claim Agent pairs a real-time conversational voice agent (**Alex**, powered by Gemini Live) with asynchronous Gemini Flash vision pipelines and deterministic pricing/measurement modules running behind FastAPI + WebSockets. During a **Bookshelf Sweep**, frames are sampled for spine detection and batched OCR while maintaining candidate IDs; once the sweep stops, `SweepManager` drains remaining frames, consolidates duplicate/co-author variants into a final unique book list (`reconcile_book_list`), measures spines, prices each unique book once, and scans sampled frames for non-book items. In **Room Measure** mode, the user can calibrate wall scale with any spoken reference object (`custom_object`) or door frame, scan walls/ceiling into an isolated frame buffer, and merge room dimensions with existing bookshelf results into one combined claim packet.

## Quick Start

### Prerequisites

- Python 3.11+ (3.10+ compatible)
- A Google Gemini API key (`GOOGLE_API_KEY` or `GOOGLE_API_KEYS` for round-robin testing rotation)
- *(Optional)* `GOOGLE_BOOKS_API_KEY` for higher Google Books pricing lookup quota
- A phone or desktop browser (Chrome or Safari) with camera and microphone access
- **HTTPS** when opening from a phone browser over LAN/Internet (browsers require HTTPS for `navigator.mediaDevices.getUserMedia`)

### Setup

```bash
git clone <your-repo-url>
cd Library_Claim_Agent

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY (and optional GOOGLE_BOOKS_API_KEY)

# Local desktop run:
uvicorn server:app --reload --host 127.0.0.1 --port 4177

# Phone access via HTTPS tunnel (e.g., cloudflared or ngrok):
uvicorn server:app --host 0.0.0.0 --port 4177 --proxy-headers
# In a second terminal:
cloudflared tunnel --url http://127.0.0.1:4177
```

Open `http://127.0.0.1:4177` on desktop, or the `https://...` tunnel URL on your phone.

### Using It

1. **Configure Key & Models (Optional):** Tap **Setup & Models** to use your `.env` rotated keys or enter a custom session key, test model availability, and override Live Voice / Vision models if needed.
2. **Connect Voice & Video:** Tap **Talk** (grant mic access) so Alex greets you and asks which task to perform first, then tap **Camera** (grant rear-camera access).
3. **Select Task Mode:** Choose **Bookshelf Sweep** or **Room Measure** in the HUD toolbar (or tell Alex directly, e.g., *"let's scan my bookshelf"* or *"I want to do room dimension measurements"* — invoking `set_sweep_task`).
4. **Calibrate First (Optional but Recommended):**
   - In **Bookshelf Sweep** (`scope="shelf"`): Hold a credit card, ruler, dollar bill, or A4 sheet next to a shelf, mention your shelf brand (*IKEA Billy*, *Kallax*, etc.), or state any visible object's dimensions so `calibrate_scale` locks shelf `pixels_per_cm`.
   - In **Room Measure** (`scope="room"`): Show a door frame or tell Alex any visible room object's dimensions (e.g., *"the bag leaned on the wall is 48 cm by 30 cm"* -> `method="custom_object"`).
5. **Sweep & Process:**
   - **Shelf Sweep:** Tap **Begin Shelf Sweep** and pan slowly left-to-right across each shelf. Mention or show non-book items for `log_non_book_item`. Tap **Stop Sweep** when done — `SweepManager` consolidates unique titles first (`reconcile_book_list`), measures spines, prices each unique book once (`Open Library` → `Google Books` → formula), and scans every 5th shelf frame for non-book items (`price_library` is deferred automatically if triggered mid-sweep).
   - **Room Scan:** Switch to **Room Measure**, tap **Begin Room Scan**, pan smoothly across walls, floor-to-ceiling height, and corners for 6–10 seconds, then tap **Stop Sweep** to compute room dimensions independently and merge them with any completed shelf sweep.
6. **Export Packet & Report:** Review the **Sweep Complete** card and voice recap, tap **Download Claim Packet** to save `claim_packet_<id>.json`, or run `python generate_report.py claim_packet_<id>.json --output report.html`.

## Architecture

See [architecture_note.md](architecture_note.md) for the full single-page technical specification.

```text
Phone Mic (PCM16 16kHz) ──▶ /ws/live ──▶ Gemini Live ("Alex") ──▶ 7 NON_BLOCKING tools
                                                                    (incl. set_sweep_task, custom_object cal)
Phone Camera (2fps JPEG, 640px wide, q=0.65)
    └──▶ /ws/live ──▶ SweepManager (isolated shelf_frames vs room_frames)
                        ├── Bookshelf mode: FrameSampler ──▶ detect_spines() (conf >= 0.35)
                        │                       ──▶ identify_books_batch() ──▶ BookTracker
                        └── Room mode: stored in room_frames / room_anchor_frames (no spine OCR)

Post-sweep (SweepManager._run_post_sweep):
  Bookshelf: drain frames ──▶ reconcile_book_list() (unique count)
             ──▶ auto_calibrate(scope="shelf") ──▶ measure_spines()
             ──▶ price_library() once (Open Library ─▶ Google Books ─▶ estimate_price())
             ──▶ scan_frames_for_non_books(shelf_frames, every 5th + CATEGORY_VALUES)
  Room:      auto_calibrate(scope="room", room_anchor_frames) ──▶ estimate_room_surfaces(room_frames)
  Combined:  validate_inventory() ──▶ generate_claim_packet() ──▶ generate_voice_summary()
```

**Model responsibilities:**
- **Live Voice + Video (`gemini-3.8-live` default, `v1beta` Bidi WebSocket):** Real-time audio conversation, task-mode guidance (`Bookshelf Sweep` vs `Room Measure`), visual coaching, and non-blocking tool invocation.
- **Spine Detection (`gemini-3.8-flash` default; fallback `gemini-3.1-flash-lite` → `3.5-flash-lite` → `3.6-flash` → `2.5-flash`):** Locates book spines and reads raw vertical/horizontal spine text as JSON, dropping low-confidence (`< 0.35`) or calibration-card false positives.
- **OCR Normalization & List Consolidation (`ocr_pipeline.py` via Gemini Flash):** Cleans batched raw spine strings with in-memory caching during capture, and runs a post-sweep `reconcile_book_list()` pass to merge co-author/typo splits before counting and pricing.
- **Calibration & Room Estimation (`measurement.py` via Gemini Flash):** Supports shelf and room calibration scopes (reference card/ruler/bill, spoken `custom_object`, shelf brand, door frame, or explicit fallback) and estimates room dimensions (`floor_area_m2`, `wall_area_m2`, `ceiling_height_m`, width, depth).
- **Non-Book Detection (`non_book_detector.py` via Gemini Flash):** Identifies non-book items on sampled bookshelf frames (skipped in room-only sweeps); values come strictly from `CATEGORY_VALUES`.
- **ADK Workflow (`agent.py`):** `SequentialAgent` (`InventoryAgent`, `ValidateInventory`, `PriceValidation`, `MeasurementValidation`, `FinalClaimPacket`) performs optional post-sweep quality checks alongside deterministic validation.

## Project Structure

```text
Library_Claim_Agent/
├── server.py                  # FastAPI HTTP + WebSocket (/ws/live, /ws), sessions, tool dispatch & deferrals
├── sweep_manager.py           # Multi-sweep orchestrator (shelf/room isolation, consolidate-then-price, combined packet)
├── live_tools.py              # Gemini Live v1beta config, SYSTEM_INSTRUCTION, 7 NON_BLOCKING tools
├── api_keys.py                # Multi-key round-robin pool, 429 cooldowns, TimeoutError/model fallback runner
├── agent.py                   # ADK SequentialAgent validation nodes + deterministic fallback
├── schemas.py                 # Pydantic v2 contracts (BookItem, NonBookItem, ClaimPacket, etc.)
├── spine_detection.py         # Gemini Flash bounding-box + raw spine extractor (confidence >= 0.35 gate)
├── ocr_pipeline.py            # Batched spine OCR cleanup, cache, and post-sweep reconcile_book_list()
├── book_tracker.py            # Stateful cross-frame book deduplication (0.65) + apply_reconciliation()
├── frame_sampler.py           # 2 fps sweep rate limiter + 180-frame cap + frame processor
├── measurement.py             # Dual-scope scale calibration (incl. spoken custom_object) + room estimation
├── pricing.py                 # Async Open Library → Google Books → deterministic formula pricing
├── non_book_detector.py       # Post-sweep every-5th-frame non-book scan + CATEGORY_VALUES lookup
├── claim_packet.py            # Validation rules, weighted confidence, JSON & voice summary builder
├── test_accuracy.py           # Ground-truth accuracy scorer (8 pass-bar checks)
├── generate_report.py         # Standalone HTML claim report generator
├── ground_truth_template.json # Manual ground-truth collection template for sweep evaluation
├── architecture_note.md       # System design, calibration, pricing, and concurrency reference
├── failure_log.md             # Honest failure modes, measured sweep latencies/costs, and roadmap
├── test_log.md                # End-to-end sweep evaluation log (claim_packet_ebe1d39a.json)
├── requirements.txt           # Runtime Python dependencies
├── .env.example               # Documented environment variable template
└── static/
    ├── index.html             # Responsive mobile/desktop UI, Task Mode toolbar, Setup & Models dialog
    ├── app.js                 # WebSocket protocol, 16kHz PCM mic/24kHz playback, HUD, download
    └── styles.css             # Dark responsive layout, HUD pills, mode toolbar, mobile inventory drawer
```

## Configuration

See [`.env.example`](.env.example):

- `GOOGLE_API_KEY` *(required unless `GOOGLE_API_KEYS` is set)* — Primary Gemini API key.
- `GOOGLE_API_KEYS` *(optional)* — Comma-separated Gemini API keys rotated round-robin on server-managed Vision/OCR/Measurement calls; overridden whenever a user supplies a custom key in **Setup & Models**.
- `GOOGLE_GENAI_USE_VERTEXAI` — Set to `False` for Gemini Developer API (AI Studio keys).
- `GOOGLE_BOOKS_API_KEY` *(optional)* — Raises Google Books API quota for title/ISBN pricing lookups.
- `LIBRARY_GEMINI_LIVE_MODEL` *(optional)* — Override default Live model (`gemini-3.8-live`).
- `LIBRARY_FLASH_MODEL` *(optional)* — Override default Vision/OCR model (`gemini-3.8-flash`).
- `LIBRARY_WORKFLOW_MODEL` *(optional)* — Override default ADK workflow model (`gemini-3.8-flash`).
- `LIBRARY_VOICE` *(optional)* — Prebuilt Gemini voice name (default `Kore`).
- `LIBRARY_CORS_ORIGINS` *(optional)* — Comma-separated allowed WebSocket/HTTP origins.

Runtime constants in code:
- Video capture (`static/app.js` / `frame_sampler.py`): `640px` width, JPEG quality `0.65`, `500ms` interval (`~2 fps`), `180`-frame storage cap (`MAX_CAPTURED_FRAMES`).
- Concurrency limits: `asyncio.Semaphore(3)` for frame detection & non-book scans (`sweep_manager.py`, `non_book_detector.py`); `asyncio.Semaphore(5)` for concurrent HTTP pricing lookups (`pricing.py`).
- Dedup thresholds: `0.65` normalized title similarity in `BookTracker`; `0.7` description similarity in `NonBookTracker`.

## What I Kept, Changed, and Threw Away from the Reference

Built after inspecting the multimodal live insurance intake / ADK pattern in the workspace reference:

- **Kept:** Bidirectional audio (`16kHz` PCM16 up / `24kHz` PCM down) + JPEG video WebSocket streaming pattern (`server.py`, `static/app.js`), non-blocking tool execution with `FunctionResponseScheduling` (`live_tools.py`), session-owned FastAPI lifecycle (`IntakeSession`), and ADK `SequentialAgent` validation wrapper (`agent.py`).
- **Changed:** Replaced single-turn claim intake with continuous multi-frame **Bookshelf Sweep** and **Room Measure** orchestration (`SweepManager` with isolated `shelf_frames`/`room_frames` buffers and consolidate-then-price lifecycle), built the two-stage spine detection + batched OCR + post-sweep list consolidation + cross-frame `BookTracker` pipeline, added dual-scope physical/spoken scale calibration + monocular room estimation (`measurement.py`), implemented zero-LLM three-tier pricing (`pricing.py`) and deterministic non-book valuation (`non_book_detector.py`), added runtime API key rotation/probing, and built a mobile-first HUD + task-mode toggle + slide-up inventory drawer.
- **Threw away:** Auto-damage/property-intake prompts, domain-specific policy-check narrative agents, and notebook/text-only summary schemas unrelated to book/shelf contents claims.

## Ground Truth & Testing

Use [`ground_truth_template.json`](ground_truth_template.json) to record manual counts, 20 tape-measured spines, 15 hand-checked book prices, non-book shelf items, and room dimensions prior to running a live evaluation sweep:

```bash
python test_accuracy.py ground_truth.json claim_packet.json
python generate_report.py claim_packet.json --output report.html
```

See [`test_log.md`](test_log.md) for the recorded evaluation results on `claim_packet_ebe1d39a.json` (`7/8` pass bars met).

## Cost & Latency

*Measured from end-to-end live demo sweep (`claim_packet_ebe1d39a.json` + `server.log`, `2026-12-09`; see [`test_log.md`](test_log.md)):*

| Stage | Latency | API Cost |
|-------|---------|----------|
| Spine detection & batched OCR | `53.98s` overlapped (`20` frames, `~2.7s/frame`) | Included in `83` Flash-lite calls (`~$0.01–$0.02`) |
| List consolidation (`reconcile_book_list`) | `0.10s` (`23 → 18` unique books) | `1` Flash-lite call |
| Pricing (`18` books, `Semaphore(5)`) | `23.56s` *(incl. `37` HTTP `429` retries)* | Free (Open Library / Google Books / Formula) |
| Non-book scan (`4` frames, every 5th) | `1.88s` (`10` items) | Included in `83` Flash-lite calls (`<$0.01`) |
| Room & scale calibration (`user_reference`) | `~15.0s` *(incl. `5` model fallbacks)* | Included in `83` Flash-lite calls (`<$0.01`) |
| **Total per session** | **`39.8s` sweep / `~15–24s` post-sweep** | **`~$0.03–$0.06` est. (`$0` on free-tier rotation)** |

## Known Limitations

- Scale calibration accuracy drops to `estimated` fallback (`confidence=0.25`) if no reference card, known shelf unit geometry, or door frame appears clearly in view.
- Unauthenticated Google Books requests easily hit HTTP `429` rate limits, causing books without an API key or Open Library ISBN hit to fall back to `estimate_price()`.
- Monocular room surface estimation (`estimate_room_surfaces`) cannot measure L-shaped alcoves or hidden walls accurately and carries low visual confidence without user room-size input.
- Downscaled `640px` / quality `0.65` JPEG capture at `2 fps` drops illegible or tiny spine typography when panning fast or in low light.
- `BookTracker` fuzzy matching (`0.65` threshold) paired with post-sweep `reconcile_book_list()` consolidation can occasionally over-merge distinct series titles by the same author (observed `18` vs `20` books on `ebe1d39a`).

## License

Evaluation-only license — see [LICENSE](./LICENSE). All intellectual property rights remain exclusively with the author.
