# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Book spine detection and bounding-box extraction using Gemini Flash vision."""

from __future__ import annotations

# TODO: Replace [AUTHOR_EMAIL] before submission
__author__ = "Prashant Sharma"
__author_email__ = "[AUTHOR_EMAIL]"
__submission__ = "cozmo-ai-library-claim-agent-dec-2026"

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any

from google import genai
from google.genai import types

from api_keys import (
    DEFAULT_FALLBACK_FLASH_MODELS,
    generate_with_fallback,
    get_rotating_client,
    is_retryable_error,
)

logger = logging.getLogger(__name__)

FLASH_MODEL_ID = os.getenv("LIBRARY_FLASH_MODEL", "gemini-3.8-flash")
FALLBACK_FLASH_MODELS = DEFAULT_FALLBACK_FLASH_MODELS

SPINE_DETECTION_PROMPT = """
Inspect this image carefully to check whether real physical book spines are visible.

First rule (CRITICAL): If there are NO real physical books visible in this image (for example: blank walls, rooms, furniture, doors, bags, clothes, storage boxes, toiletries, binders, or empty cupboard panels), immediately return []. NEVER guess or invent generic book titles unless printed text is actually on a physical book spine.

For EACH real book spine clearly visible, return:
- raw_text: ALL text you can actually read on the spine (title, author, publisher), verbatim
- bbox: bounding box as {"x": <left edge pixel>, "y": <top edge pixel>, "width": <pixels>, "height": <pixels>}
- spine_height_px: estimated height of the spine in pixels
- spine_width_px: estimated width of the spine in pixels
- confidence: your confidence that this is a real book spine from 0.0 to 1.0

Rules:
- Only include real physical books (do NOT label folders, boxes, labels, wall patterns, or calibration cards/rulers/banknotes as books)
- Look for both vertically and horizontally oriented book spines
- Do NOT invent text on illegible blurs — skip anything that is not clearly a physical book spine
- Do NOT merge multiple spines into one entry

Return ONLY a JSON array, no other text. Example:
[{"raw_text": "THE GREAT GATSBY F. SCOTT FITZGERALD", "bbox": {"x": 120, "y": 50, "width": 35, "height": 400}, "spine_height_px": 400, "spine_width_px": 35, "confidence": 0.9}]

If no real book spines are visible, return: []
""".strip()

_CLIENT: genai.Client | None = None


def _get_client() -> genai.Client:
    client, _ = get_rotating_client(timeout_ms=25_000)
    return client


def _candidate_models(primary_override: str | None = None) -> list[str]:
    primary = primary_override or os.getenv("LIBRARY_FLASH_MODEL", FLASH_MODEL_ID)
    models = [primary]
    for fallback in FALLBACK_FLASH_MODELS:
        if fallback not in models:
            models.append(fallback)
    return models


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(round(float(value))))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        val = float(value)
        return max(0.0, min(1.0, val))
    except (TypeError, ValueError):
        return default


@dataclass
class DetectedSpine:
    """Single book spine detected in a camera frame."""

    raw_text: str
    bbox: dict[str, int] = field(default_factory=lambda: {"x": 0, "y": 0, "width": 0, "height": 0})
    spine_height_px: int = 0
    spine_width_px: int = 0
    confidence: float = 0.0
    frame_index: int = 0


def parse_spines_json(raw_response: str, frame_index: int = 0) -> list[DetectedSpine]:
    """Parse Gemini Flash JSON array text into DetectedSpine instances."""
    if not raw_response or not raw_response.strip():
        return []
    cleaned = _strip_markdown_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("Malformed spine detection JSON on frame %d: %s", frame_index, exc)
        return []

    if not isinstance(parsed, list):
        logger.warning("Expected JSON list from spine detection on frame %d, got %s", frame_index, type(parsed).__name__)
        return []

    spines: list[DetectedSpine] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        raw_bbox = item.get("bbox") if isinstance(item.get("bbox"), dict) else {}
        bbox = {
            "x": _safe_int(raw_bbox.get("x")),
            "y": _safe_int(raw_bbox.get("y")),
            "width": _safe_int(raw_bbox.get("width")),
            "height": _safe_int(raw_bbox.get("height")),
        }
        spine_h = _safe_int(item.get("spine_height_px"), bbox["height"])
        spine_w = _safe_int(item.get("spine_width_px"), bbox["width"])
        conf = _safe_float(item.get("confidence"))
        raw_txt = str(item.get("raw_text") or "").strip()
        if conf > 0.0 and conf < 0.35:
            continue
        spines.append(
            DetectedSpine(
                raw_text=raw_txt,
                bbox=bbox,
                spine_height_px=spine_h,
                spine_width_px=spine_w,
                confidence=conf,
                frame_index=frame_index,
            )
        )
    return spines


async def detect_spines(
    frame_bytes: bytes,
    frame_index: int = 0,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> list[DetectedSpine]:
    """Send a JPEG frame to Gemini Flash and return detected book spines."""
    if not frame_bytes:
        return []

    models_to_try = (
        [model_id or os.getenv("LIBRARY_FLASH_MODEL", FLASH_MODEL_ID)]
        if client is not None and model_id is None
        else _candidate_models(model_id)
    )
    contents = [
        types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"),
        types.Part(text=SPINE_DETECTION_PROMPT),
    ]
    config = types.GenerateContentConfig(response_mime_type="application/json")

    try:
        raw_text, used_model = await generate_with_fallback(
            models_to_try,
            contents,
            config,
            explicit_client=client,
            timeout_ms=25_000,
            request_timeout_s=28.0,
            op_name="Spine detection",
        )
        spines = parse_spines_json(raw_text, frame_index=frame_index)
        logger.info("Frame %d (%s): detected %d book spine(s)", frame_index, used_model, len(spines))
        return spines
    except Exception as exc:
        if is_retryable_error(exc):
            logger.warning(
                "Spine detection skipped frame %d after model fallbacks (%s)",
                frame_index,
                type(exc).__name__,
            )
        else:
            logger.exception("Spine detection failed on frame %d", frame_index)
        return []


__all__ = [
    "DetectedSpine",
    "FLASH_MODEL_ID",
    "SPINE_DETECTION_PROMPT",
    "detect_spines",
    "parse_spines_json",
]
