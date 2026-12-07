"""Vision-based detection and deterministic valuation of non-book shelf items."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

FLASH_MODEL_ID = os.getenv("LIBRARY_FLASH_MODEL", "gemini-3.8-flash")
FALLBACK_FLASH_MODELS = ("gemini-3.6-flash", "gemini-3.5-flash-lite")

_CLIENT: genai.Client | None = None

# Deterministic replacement value lookup by category and sub-type (never LLM-generated)
CATEGORY_VALUES: dict[str, dict[str, float] | float] = {
    "decorative": {
        "vase": 35.00,
        "sculpture": 50.00,
        "figurine": 25.00,
        "candle": 15.00,
        "plant_pot": 20.00,
        "decorative_box": 30.00,
        "ornament": 20.00,
        "artwork": 45.00,
        "default": 25.00,
    },
    "electronic": {
        "speaker": 80.00,
        "lamp": 45.00,
        "clock": 35.00,
        "charger": 20.00,
        "router": 60.00,
        "e_reader": 120.00,
        "tablet_stand": 25.00,
        "default": 50.00,
    },
    "personal": {
        "framed_photo": 30.00,
        "trophy": 25.00,
        "award": 25.00,
        "diploma_frame": 40.00,
        "keepsake": 20.00,
        "default": 25.00,
    },
    "functional": {
        "bookend": 20.00,
        "storage_box": 15.00,
        "magazine_holder": 15.00,
        "desk_organizer": 25.00,
        "globe": 45.00,
        "pencil_holder": 10.00,
        "default": 20.00,
    },
    "media": {
        "vinyl_record": 25.00,
        "dvd_collection": 5.00,
        "board_game": 30.00,
        "cd": 10.00,
        "default": 15.00,
    },
    "default": 25.00,
}

CATEGORY_ALIASES = {
    "decor": "decorative",
    "decoration": "decorative",
    "artwork": "decorative",
    "art": "decorative",
    "collectible": "decorative",
    "electronics": "electronic",
    "device": "electronic",
    "other": "decorative",
}

NON_BOOK_DETECTION_PROMPT = """
Analyze this image of a bookshelf. Identify all NON-BOOK items visible.

Non-book items include: framed photos, vases, sculptures, figurines, plants/pots,
electronic devices (speakers, lamps, clocks, e-readers), trophies, awards,
bookends, storage boxes, decorative objects, candles, globes, board games,
vinyl records, DVDs, or any other object that is NOT a book.

Do NOT include books, magazines, or notebooks.

For each non-book item found, return:
- description: string — a brief description (e.g., "small brass elephant figurine")
- category: one of "decorative", "electronic", "personal", "functional", "media"
- sub_type: more specific type (e.g., "figurine", "speaker", "framed_photo", "bookend")
- location: string — where on the shelf (e.g., "top shelf, right side", "between books on second shelf")
- confidence: float 0-1 — how confident you are this is a non-book item

Return a JSON array of objects. If no non-book items are visible, return an empty array [].

Return ONLY the JSON array.
""".strip()


def _get_client() -> genai.Client:
    global _CLIENT
    if _CLIENT is None:
        if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
        _CLIENT = genai.Client(http_options=types.HttpOptions(timeout=15_000))
    return _CLIENT


def _candidate_models(primary_override: str | None = None) -> list[str]:
    primary = primary_override or os.getenv("LIBRARY_FLASH_MODEL", FLASH_MODEL_ID)
    models = [primary]
    for fallback in FALLBACK_FLASH_MODELS:
        if fallback not in models:
            models.append(fallback)
    return models


def normalize_category(category: str | None) -> str:
    cleaned = (category or "").strip().lower().replace(" ", "_")
    cleaned = CATEGORY_ALIASES.get(cleaned, cleaned)
    if cleaned in CATEGORY_VALUES and isinstance(CATEGORY_VALUES[cleaned], dict):
        return cleaned
    return "decorative"


def estimate_item_value(category: str, sub_type: str = "default") -> float:
    """Deterministic value lookup based on category and sub-type (never uses LLM)."""
    cat_key = normalize_category(category) if category else "default"
    raw_cat = (category or "").strip().lower().replace(" ", "_")
    if raw_cat in CATEGORY_VALUES and isinstance(CATEGORY_VALUES[raw_cat], dict):
        cat_values = CATEGORY_VALUES[raw_cat]
    elif cat_key in CATEGORY_VALUES and category:
        mapped_alias = CATEGORY_ALIASES.get(raw_cat)
        if mapped_alias:
            cat_values = CATEGORY_VALUES[mapped_alias]
        elif raw_cat in CATEGORY_VALUES:
            cat_values = CATEGORY_VALUES[raw_cat]
        else:
            return float(CATEGORY_VALUES["default"])
    else:
        return float(CATEGORY_VALUES["default"])

    sub_key = (sub_type or "default").strip().lower().replace(" ", "_")
    if isinstance(cat_values, dict):
        return float(cat_values.get(sub_key, cat_values.get("default", 25.00)))
    return float(CATEGORY_VALUES["default"])


@dataclass
class NonBookItem:
    """A single non-book item detected on shelves or verbally reported."""

    description: str
    category: str
    sub_type: str = "default"
    estimated_value: float = 25.0
    confidence: float = 0.0
    location_description: str = ""
    frame_index: int = -1
    source: str = "vision"

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "category": self.category,
            "sub_type": self.sub_type,
            "estimated_value": round(float(self.estimated_value), 2),
            "currency": "USD",
            "location_description": self.location_description,
            "confidence": round(float(self.confidence), 2),
            "source": self.source,
        }


@dataclass
class NonBookTracker:
    """Tracks detected and verbal non-book items with fuzzy deduplication."""

    items: list[NonBookItem] = field(default_factory=list)
    _seen_descriptions: list[str] = field(default_factory=list)

    def _is_duplicate(self, description: str) -> bool:
        desc_lower = " ".join(description.lower().split())
        if not desc_lower:
            return True
        for seen in self._seen_descriptions:
            if SequenceMatcher(None, desc_lower, seen).ratio() > 0.7:
                return True
        return False

    def add_item(self, item: NonBookItem) -> bool:
        """Add item if not a duplicate. Returns True if added."""
        if self._is_duplicate(item.description):
            return False
        self.items.append(item)
        self._seen_descriptions.append(" ".join(item.description.lower().split()))
        return True

    def add_verbal_item(
        self,
        description: str,
        category: str = "decorative",
        sub_type: str = "default",
        estimated_value: float | None = None,
        location_description: str = "",
    ) -> tuple[NonBookItem, bool]:
        """Log a non-book item reported verbally or by live vision tool."""
        norm_cat = normalize_category(category)
        norm_sub = (sub_type or "default").strip().lower().replace(" ", "_")
        val = (
            float(estimated_value)
            if estimated_value is not None and estimated_value > 0
            else estimate_item_value(norm_cat, norm_sub)
        )
        item = NonBookItem(
            description=description.strip() or "Unspecified shelf item",
            category=norm_cat,
            sub_type=norm_sub,
            estimated_value=round(val, 2),
            confidence=0.9 if estimated_value is not None else 0.75,
            location_description=location_description.strip(),
            frame_index=-1,
            source="verbal",
        )
        added = self.add_item(item)
        return item, added

    def get_items(self) -> list[NonBookItem]:
        return list(self.items)

    def get_total_value(self) -> float:
        return round(sum(float(item.estimated_value) for item in self.items), 2)

    def _count_by_category(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self.items:
            counts[item.category] = counts.get(item.category, 0) + 1
        return counts

    def get_summary(self) -> dict[str, Any]:
        return {
            "total_items": len(self.items),
            "total_value": self.get_total_value(),
            "by_category": self._count_by_category(),
        }

    def to_session_dicts(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.items]


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _safe_float(value: Any, default: float = 0.5) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def parse_non_book_json(raw_response: str, frame_index: int = -1) -> list[NonBookItem]:
    """Parse Gemini Flash JSON array into NonBookItem objects with deterministic pricing."""
    if not raw_response or not raw_response.strip():
        return []
    cleaned = _strip_markdown_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("Malformed non-book JSON on frame %d: %s", frame_index, exc)
        return []

    if not isinstance(parsed, list):
        return []

    items: list[NonBookItem] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        desc = str(entry.get("description") or "").strip()
        if not desc:
            continue
        category = normalize_category(str(entry.get("category") or "decorative"))
        sub_type = str(entry.get("sub_type") or "default").strip().lower().replace(" ", "_")
        location = str(entry.get("location") or entry.get("location_description") or "").strip()
        confidence = _safe_float(entry.get("confidence"), 0.7)
        val = estimate_item_value(category, sub_type)
        items.append(
            NonBookItem(
                description=desc,
                category=category,
                sub_type=sub_type or "default",
                estimated_value=val,
                confidence=confidence,
                location_description=location,
                frame_index=frame_index,
                source="vision",
            )
        )
    return items


async def detect_non_book_items(
    frame_bytes: bytes,
    frame_index: int = -1,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> list[NonBookItem]:
    """Use Gemini Flash vision to identify non-book items in a shelf frame."""
    if not frame_bytes:
        return []

    active_client = client or _get_client()
    models_to_try = (
        [model_id or os.getenv("LIBRARY_FLASH_MODEL", FLASH_MODEL_ID)]
        if client is not None and model_id is None
        else _candidate_models(model_id)
    )
    contents = [
        types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"),
        types.Part(text=NON_BOOK_DETECTION_PROMPT),
    ]
    config = types.GenerateContentConfig(response_mime_type="application/json")

    for candidate_model in models_to_try:
        try:
            response = await asyncio.wait_for(
                active_client.aio.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                ),
                timeout=15.0,
            )
            items = parse_non_book_json(response.text or "", frame_index=frame_index)
            logger.info(
                "Frame %d (%s): detected %d non-book item(s)",
                frame_index,
                candidate_model,
                len(items),
            )
            return items
        except Exception as exc:
            err_text = str(exc)
            retryable = any(
                code in err_text
                for code in ("503", "504", "404", "DEADLINE_EXCEEDED", "UNAVAILABLE")
            )
            if retryable and candidate_model != models_to_try[-1]:
                logger.warning(
                    "Non-book detection model %s unavailable (%s); trying fallback",
                    candidate_model,
                    type(exc).__name__,
                )
                continue
            logger.warning(
                "Non-book detection failed on frame %d with %s: %s",
                frame_index,
                candidate_model,
                exc,
            )
            return []
    return []


async def scan_frames_for_non_books(
    frames: list[bytes],
    tracker: NonBookTracker,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> dict[str, Any]:
    """Sample every 5th sweep frame post-sweep to detect and deduplicate non-book items."""
    if not frames:
        return {
            "frames_scanned": 0,
            "items_found": len(tracker.get_items()),
            "new_items_added": 0,
            **tracker.get_summary(),
        }

    semaphore = asyncio.Semaphore(3)
    sampled_indices = list(range(0, len(frames), 5))

    async def _scan_one(idx: int) -> int:
        async with semaphore:
            items = await detect_non_book_items(
                frames[idx],
                frame_index=idx,
                model_id=model_id,
                client=client,
            )
            added = 0
            for item in items:
                if tracker.add_item(item):
                    added += 1
            return added

    results = await asyncio.gather(
        *[_scan_one(i) for i in sampled_indices],
        return_exceptions=True,
    )
    total_added = sum(r for r in results if isinstance(r, int))

    return {
        "frames_scanned": len(sampled_indices),
        "items_found": len(tracker.get_items()),
        "new_items_added": total_added,
        **tracker.get_summary(),
    }


__all__ = [
    "CATEGORY_VALUES",
    "NON_BOOK_DETECTION_PROMPT",
    "NonBookItem",
    "NonBookTracker",
    "detect_non_book_items",
    "estimate_item_value",
    "normalize_category",
    "parse_non_book_json",
    "scan_frames_for_non_books",
]
