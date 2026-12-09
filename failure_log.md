# Failure Log

## Three Worst Errors

### 1. Post-sweep API burst triggers `429 RESOURCE_EXHAUSTED` fallback failures on free-tier keys

**What happened:** During an end-to-end phone test sweep (`server.log`, `01:52:11`–`01:52:59`), `measurement.py` called `gemini-3.5-flash-lite` and hit a transient `ServerError`, fell back to `gemini-3.6-flash`, and failed with `429 RESOURCE_EXHAUSTED` (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`, limit `20` requests/day on `gemini-3.6-flash`). Meanwhile, `auto_calibrate()` + `estimate_room_surfaces()` triggered multiple consecutive Vision calls on stored frames right after capture stopped.

**Root cause:** `FALLBACK_FLASH_MODELS` placed `gemini-3.6-flash` (strict 20 RPD free-tier quota) ahead of `gemini-3.5-flash-lite` and omitted `gemini-3.1-flash-lite`; `429`/`RESOURCE_EXHAUSTED` was not included in the retryable exception list; and all background pipelines shared a single `genai.Client` bound to one API key without rotation or per-key cooldowns.

**Measured impact:** Observed directly in `server.log` (`01:52:59`): calibration/measurement aborted after hitting `429` on `gemini-3.6-flash`, leaving measurement/room estimation unpopulated for that sweep. *(Fix applied via `api_keys.py` round-robin key rotation + `gemini-3.1-flash-lite` promoted first in `FALLBACK_FLASH_MODELS` + `429` retryability — subsequent `verify_phase3.py` live test caught a transient `ServerError` on `gemini-3.5-flash-lite` and recovered automatically via `gemini-3.1-flash-lite`.)*

**What I'd change further:** Coalesce `auto_calibrate` reference checks and `estimate_room_surfaces` into fewer batched prompts (1–2 calls per sweep instead of probing multiple frames sequentially) and cache calibration geometry once locked so post-sweep requires ≤2 Vision calls regardless of sweep length.

---

### 2. Spine detection drops small/dark titles and `BookTracker` risks merging multi-volume series

**What happened:** In mobile sweeps (`static/app.js`) and oblique shelf angles, narrow spines (`< 12px` width at `640px` capture width) or glossy/dark bindings either return `0` spines or produce heavily truncated OCR text; conversely, books sharing identical series prefixes (e.g., *Harry Potter and the ...* or numbered encyclopedia volumes) risk collapsing into a single `TrackedBook`.

**Root cause:** Video capture downscales every frame to `width = 640px` at JPEG quality `0.65` (`static/app.js`) to fit real-time WebSocket bandwidth limits (`512 KB` frame cap), degrading fine serif typography before spine detection sees it. Furthermore, `BookTracker._find_match()` compares stripped alphanumeric strings at a flat `similarity_threshold = 0.65`, which treats a single differing volume numeral or subtitle word as minor OCR noise.

**Measured impact:** Observed in both `server.log` and `claim_packet_ebe1d39a.json` (`test_log.md`): out of `20` ground-truth shelf titles visible in frames, `BookTracker` initially tracked `23` candidate IDs (`book_001`–`book_023`) and post-sweep consolidation (`23 → 20 → 18`) dropped `2` real books (*India's Most Fearless 3* and *Complex Variables and Applications*), yielding a `10.00%` count error (`18` vs `20`) while cross-contaminating adjacent authors on `2` titles (*Business Law* and *श्रीमद्भगवद्गीता*); meanwhile `3` frames dropped `Malformed spine detection JSON`.

**What I'd change:** Keep full-resolution (`1280px`) local keyframe snapshots or crop high-res spine ROIs using initial bounding boxes for a clean second-pass OCR read; update `BookTracker._similarity()` to perform an exact volume/number check (never merging books whose trailing numbers or distinct Roman numerals differ) before applying the `0.65` fuzzy threshold.

---

### 3. Uncalibrated / angled shelves degrade `pixels_per_cm` and monocular `estimate_room_surfaces` accuracy

**What happened:** When the policyholder skips holding a credit card next to the shelf (or holds it oblique to the camera axis) and no known shelf brand pattern is detected, `auto_calibrate()` falls back to `estimated` (`10.0 px/cm`, confidence `0.25`), while `estimate_room_surfaces()` predicts room dimensions from single-camera bookcase frames. In real-world shelf tests (`verify_phase3.py`), mis-scaled bounding boxes from fallback calibration occasionally produced inflated spine height estimates (>`50 cm`, flagged as validation warnings).

**Root cause:** `measure_spines()` applies one global scalar `pixels_per_cm` derived from the calibration frame across all frames regardless of camera distance changes during the walk-through; it assumes orthographic projection perpendicular to the shelf plane without perspective/homography correction or camera-distance tracking.

**Measured impact:** Observed in `verify_phase3.py` real shelf run where fallback bounding-box scale yielded `72.8 cm` spine heights and confirmed systematically in live session `ebe1d39a` (`test_log.md`): with `standard_ruler` (`conf=0.67`) shelf calibration, `3/18` detected books hit `validate_inventory()` outlier warnings (*Theory of Functions of a Complex Variable* `width=42.69 cm`, *Balidan* `height=51.46 cm`, *Raavan* `height=53.78 cm`), while overall calibrated room and clean spine measurements landed at `9.09%` error relative to the `+10%` ground-truth baseline (`7.00 m²` vs `7.70 m²` floor area).

**What I'd change:** Store per-frame calibration anchors (re-calibrating whenever shelf opening spacing or camera distance shifts significantly across frames), apply basic 4-corner planar rectification on detected rectangular shelf bays or reference cards before dividing `px / pixels_per_cm`, and clamp/re-anchor outliers using median spine height across each shelf row (`20–26 cm` median check).

---

## Cost Per Sweep

*Measured from end-to-end live session `ff6dde0b875d47e2b36e68311118092a` (`claim_packet_ebe1d39a.json` + `server.log`, `2026-12-09`; see [`test_log.md`](test_log.md)):*

| Metric | Value |
|--------|-------|
| Total API cost | `~$0.03 – $0.06` est. (`$0` on free-tier rotated keys) |
| Gemini Flash calls | `83 calls` (`7` probe + spine/OCR/consolidation + non-book + room measurement; `10` auto-fallbacks to `gemini-3.1-flash-lite`) |
| Gemini Live session | `~7.5 minutes` active WebSocket connection (`12:04:44`–`12:12:10 IST`) |
| Open Library lookups | `18 lookups` (free; `0` retail-linked ISBNs resolved) |
| Google Books lookups | `18 primary + 37 HTTP 429 retries` (`0` API hits -> `18` fell back to `estimate_price()`) |
| Total sweep duration | `39.8s` recorded sweep (`72` frames captured across shelf + room) |
| Post-processing time | `~16s` (shelf pricing/non-book) + `~15s` (room estimation) |

## Latency Per Stage

| Stage | Duration | Notes |
|-------|----------|-------|
| Sweep capture | `39.8s` recorded (`~2 fps`) | User-controlled; `72` frames captured (`180`-frame cap) |
| Spine detection & OCR | `53.98s` overlapped (`~2.7s/frame`) | `20` active shelf frames (`243` spines), `Semaphore(3)` |
| List consolidation | `0.10s` | `reconcile_book_list()` (`23 → 20 → 18` candidates) |
| Room calibration & estimation | `~15.0s` | `12:11:55`–`12:12:10` (included `5` `ServerError` retries onto `gemini-3.1-flash-lite`) |
| Book pricing | `23.56s total` | `Semaphore(5)`, `18` books; inflated by `37` HTTP `429` (`2s` retry backoff each) |
| Non-book scan | `1.88s total` | `4` sampled frames (every 5th), `Semaphore(3)` -> `10` items |
| Packet assembly & validation | `<0.1s` | Local deterministic Python (`claim_packet.py`) |
| **Total to packet** | **`~15–24s after sweep end`** | Target: `< 5 minutes` (`300s`) |

## What I'd Do With Two More Weeks

1. **Multi-tier pricing coverage & local ISBN database cache:** Add a fourth lookup tier (e.g., LibraryThing / AbeBooks / used-market valuation for out-of-print books) and distinguish used vs. new replacement condition instead of relying solely on Google Books retail pricing + deterministic formula.
2. **Volume-aware two-pass deduplication & multi-frame OCR fusion:** Add explicit numeral/edition mismatch guards in `BookTracker` and merge partial spine text tokens seen across adjacent frames (`times_seen > 1`) before final OCR cleanup.
3. **Per-shelf scale re-anchoring & planar perspective correction:** Recompute `pixels_per_cm` per bookcase section from shelf divider geometry or reference cards and rectify tilted bounding boxes so walking closer/farther mid-sweep does not skew `spine_height_cm`.
4. **Guided "re-capture low-confidence shelf" flow:** Track frames with high spine count + low OCR confidence and let Alex ask the policyholder to step back to just that shelf before ending the sweep.
5. **Independent checker agent & multi-shelf benchmark expansion:** Add a decoupled verifier pass to audit disagreement between raw spine crops, `reconcile_book_list()` merges, and pricing URLs, and expand [`test_accuracy.py`](test_accuracy.py) evaluation from a single drawer shelf (`20` books) to multi-unit home libraries (`100+` books) alongside [`generate_report.py`](generate_report.py) HTML exports.
