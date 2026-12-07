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

**Measured impact:** *TO BE MEASURED in ground-truth sweep (`test_accuracy.py` — track missed-spine rate on `bookshelf1.jpg`/home sweep and false-merge rate across series volumes).*

**What I'd change:** Keep full-resolution (`1280px`) local keyframe snapshots or crop high-res spine ROIs using initial bounding boxes for a clean second-pass OCR read; update `BookTracker._similarity()` to perform an exact volume/number check (never merging books whose trailing numbers or distinct Roman numerals differ) before applying the `0.65` fuzzy threshold.

---

### 3. Uncalibrated / angled shelves degrade `pixels_per_cm` and monocular `estimate_room_surfaces` accuracy

**What happened:** When the policyholder skips holding a credit card next to the shelf (or holds it oblique to the camera axis) and no known shelf brand pattern is detected, `auto_calibrate()` falls back to `estimated` (`10.0 px/cm`, confidence `0.25`), while `estimate_room_surfaces()` predicts room dimensions from single-camera bookcase frames. In real-world shelf tests (`verify_phase3.py`), mis-scaled bounding boxes from fallback calibration occasionally produced inflated spine height estimates (>`50 cm`, flagged as validation warnings).

**Root cause:** `measure_spines()` applies one global scalar `pixels_per_cm` derived from the calibration frame across all frames regardless of camera distance changes during the walk-through; it assumes orthographic projection perpendicular to the shelf plane without perspective/homography correction or camera-distance tracking.

**Measured impact:** Observed in `verify_phase3.py` real shelf run where fallback bounding-box scale yielded `72.8 cm` spine heights when pixel heights were evaluated against an mismatched per-frame distance scale *(TO BE MEASURED systematically against 20 ruler-measured spines in `ground_truth_template.json`)*.

**What I'd change:** Store per-frame calibration anchors (re-calibrating whenever shelf opening spacing or camera distance shifts significantly across frames), apply basic 4-corner planar rectification on detected rectangular shelf bays or reference cards before dividing `px / pixels_per_cm`, and clamp/re-anchor outliers using median spine height across each shelf row (`20–26 cm` median check).

---

## Cost Per Sweep

*To be filled in after full end-to-end demo sweep (currently placeholders):*

| Metric | Value |
|--------|-------|
| Total API cost | `$X.XX` *(TO BE MEASURED)* |
| Gemini Flash calls | `N calls` *(TO BE MEASURED)* |
| Gemini Live session | `X minutes` *(TO BE MEASURED)* |
| Open Library lookups | `N calls (free)` *(TO BE MEASURED)* |
| Google Books lookups | `N calls` *(TO BE MEASURED)* |
| Total sweep duration | `X:XX` *(TO BE MEASURED)* |
| Post-processing time | `X:XX` *(TO BE MEASURED)* |

## Latency Per Stage

| Stage | Duration | Notes |
|-------|----------|-------|
| Sweep capture | `~180s` *(TO BE MEASURED)* | User-controlled; `2 fps`, `180`-frame cap |
| Spine detection | `~Xs per frame` *(TO BE MEASURED)* | `Semaphore(3)` |
| OCR extraction | `~Xs per frame` *(TO BE MEASURED)* | Batched per frame (`identify_books_batch`) |
| Scale calibration | `~Xs` *(TO BE MEASURED)* | `auto_calibrate` hierarchy |
| Room estimation | `~Xs` *(TO BE MEASURED)* | Single/coalesced Vision call |
| Book pricing | `~Xs total` *(TO BE MEASURED)* | `Semaphore(5)`, cache + APIs + formula |
| Non-book scan | `~Xs total` *(TO BE MEASURED)* | Every 5th frame, `Semaphore(3)` |
| Packet assembly & validation | `<0.1s` | Local deterministic Python (`claim_packet.py`) |
| **Total to packet** | **`~Xs after sweep end`** *(TO BE MEASURED)* | Target: `< 5 minutes` |

## What I'd Do With Two More Weeks

1. **Multi-tier pricing coverage & local ISBN database cache:** Add a fourth lookup tier (e.g., LibraryThing / AbeBooks / used-market valuation for out-of-print books) and distinguish used vs. new replacement condition instead of relying solely on Google Books retail pricing + deterministic formula.
2. **Volume-aware two-pass deduplication & multi-frame OCR fusion:** Add explicit numeral/edition mismatch guards in `BookTracker` and merge partial spine text tokens seen across adjacent frames (`times_seen > 1`) before final OCR cleanup.
3. **Per-shelf scale re-anchoring & planar perspective correction:** Recompute `pixels_per_cm` per bookcase section from shelf divider geometry or reference cards and rectify tilted bounding boxes so walking closer/farther mid-sweep does not skew `spine_height_cm`.
4. **Guided "re-capture low-confidence shelf" flow:** Track frames with high spine count + low OCR confidence and let Alex ask the policyholder to step back to just that shelf before ending the sweep.
5. **Independent checker & HTML report export (`generate_report.py` + `test_accuracy.py`):** Complete `generate_report.py` to output an adjuster-ready HTML report alongside `claim_packet.json`, and run `test_accuracy.py` against a manually measured multi-shelf `ground_truth.json` dataset.
