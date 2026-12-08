# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Scale calibration, real-world spine measurement, and room surface estimation."""

from __future__ import annotations

# TODO: Replace [AUTHOR_EMAIL] before submission
__author__ = "Prashant Sharma"
__author_email__ = "[AUTHOR_EMAIL]"
__submission__ = "cozmo-ai-library-claim-agent-dec-2026"

import asyncio
import json
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

from api_keys import DEFAULT_FALLBACK_FLASH_MODELS, generate_with_fallback, get_rotating_client

logger = logging.getLogger(__name__)

FLASH_MODEL_ID = os.getenv("LIBRARY_FLASH_MODEL", "gemini-3.8-flash")
FALLBACK_FLASH_MODELS = DEFAULT_FALLBACK_FLASH_MODELS

# Known reference object dimensions in cm
REFERENCE_OBJECTS: dict[str, dict[str, float]] = {
    "credit_card": {"width": 8.56, "height": 5.398},
    "us_dollar_bill": {"width": 15.6, "height": 6.6},
    "standard_ruler": {"width": 30.0, "height": 2.5},
    "a4_paper": {"width": 29.7, "height": 21.0},
}

REFERENCE_OBJECT_ALIASES: dict[str, str] = {
    "credit_card": "credit_card",
    "card": "credit_card",
    "us_dollar_bill": "us_dollar_bill",
    "dollar_bill": "us_dollar_bill",
    "dollar": "us_dollar_bill",
    "standard_ruler": "standard_ruler",
    "ruler": "standard_ruler",
    "a4_paper": "a4_paper",
    "a4": "a4_paper",
}

# Known bookshelf dimensions (shelf spacing in cm)
KNOWN_SHELVES: dict[str, float] = {
    "ikea_billy": 28.0,
    "ikea_kallax": 33.0,
    "ikea_expedit": 33.0,
    "generic_standard": 30.0,
}

# Standard architectural dimensions in cm
STANDARD_DIMENSIONS: dict[str, float] = {
    "interior_door_height": 203.0,
    "interior_door_width": 81.0,
    "standard_ceiling_height": 244.0,
}

ROOM_SIZE_PRESETS: dict[str, tuple[float, float, float]] = {
    # (width_m, depth_m, ceiling_height_m)
    "small_study": (2.5, 3.2, 2.5),       # ~8 m2
    "medium_bedroom": (3.5, 4.3, 2.5),    # ~15 m2
    "large_living_room": (5.0, 6.0, 2.7), # ~30 m2
}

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


def _parse_json_object(raw_response: str) -> dict[str, Any] | None:
    if not raw_response or not raw_response.strip():
        return None
    cleaned = _strip_markdown_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    return parsed if isinstance(parsed, dict) else None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        val = float(value)
        return val if math.isfinite(val) else default
    except (TypeError, ValueError):
        return default


def _clamp_confidence(value: Any, default: float = 0.0) -> float:
    return max(0.0, min(1.0, _safe_float(value, default)))


def _normalize_brand(brand: str | None) -> str:
    if not brand:
        return "generic_standard"
    slug = re.sub(r"[^a-z0-9]+", "_", brand.strip().lower()).strip("_")
    if slug in KNOWN_SHELVES:
        return slug
    if "billy" in slug:
        return "ikea_billy"
    if "kallax" in slug:
        return "ikea_kallax"
    if "expedit" in slug:
        return "ikea_expedit"
    return "generic_standard"


async def _analyze_image_json(
    frame_bytes: bytes,
    prompt: str,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> dict[str, Any] | None:
    if not frame_bytes:
        return None
    models_to_try = (
        [model_id or os.getenv("LIBRARY_FLASH_MODEL", FLASH_MODEL_ID)]
        if client is not None and model_id is None
        else _candidate_models(model_id)
    )
    contents = [
        types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"),
        types.Part(text=prompt),
    ]
    config = types.GenerateContentConfig(response_mime_type="application/json")

    try:
        raw_text, _ = await generate_with_fallback(
            models_to_try,
            contents,
            config,
            explicit_client=client,
            timeout_ms=25_000,
            request_timeout_s=28.0,
            op_name="Measurement",
        )
        return _parse_json_object(raw_text)
    except Exception:
        logger.exception("Measurement Gemini call failed")
        return None


@dataclass
class ScaleCalibration:
    pixels_per_cm: float
    method: str  # "credit_card", "shelf_spacing", "door_frame", "estimated", "user_provided"
    confidence: float = 0.0
    reference_description: str = ""


@dataclass
class SpineMeasurement:
    book_id: str
    height_cm: float
    width_cm: float
    confidence: float = 0.0


@dataclass
class RoomEstimate:
    floor_area_m2: float
    wall_area_m2: float
    room_width_m: float
    room_depth_m: float
    ceiling_height_m: float
    wall_count: int
    calibration_method: str
    confidence: float = 0.0


def _compute_scale_from_detection(
    parsed: dict[str, Any],
    *,
    known_width_cm: float | None,
    known_height_cm: float | None,
    method: str,
    reference_description: str,
    default_confidence: float = 0.8,
) -> ScaleCalibration | None:
    """Compute a ScaleCalibration from a detected bounding box and 1 or 2 known cm dimensions."""
    if not parsed or not parsed.get("found"):
        return None

    bbox = parsed.get("bbox") if isinstance(parsed.get("bbox"), dict) else {}
    px_w = _safe_float(parsed.get("pixel_width"), _safe_float(bbox.get("width")))
    px_h = _safe_float(parsed.get("pixel_height"), _safe_float(bbox.get("height")))
    if max(px_w, px_h) < 8:
        return None

    confidence = _clamp_confidence(parsed.get("confidence"), default_confidence)
    w_cm = float(known_width_cm) if known_width_cm and 1.0 <= float(known_width_cm) <= 1000.0 else 0.0
    h_cm = float(known_height_cm) if known_height_cm and 1.0 <= float(known_height_cm) <= 1000.0 else 0.0
    if w_cm <= 0 and h_cm <= 0:
        return None

    if w_cm > 0 and h_cm > 0:
        longer_cm = max(w_cm, h_cm)
        shorter_cm = min(w_cm, h_cm)
        orientation = str(parsed.get("orientation") or "").strip().lower()
        if orientation == "vertical" or (orientation != "horizontal" and px_h > px_w):
            longer_px = px_h if px_h > 0 else px_w
            shorter_px = px_w if px_w > 0 else 0.0
        else:
            longer_px = px_w if px_w > 0 else px_h
            shorter_px = px_h if px_h > 0 else 0.0

        if longer_px <= 0:
            return None
        primary_ppc = longer_px / longer_cm
        if shorter_px > 0 and shorter_cm > 0:
            secondary_ppc = shorter_px / shorter_cm
            diff_ratio = abs(primary_ppc - secondary_ppc) / max(primary_ppc, secondary_ppc)
            if diff_ratio > 0.20:
                pixels_per_cm = (primary_ppc + secondary_ppc) / 2.0
                confidence = round(confidence * 0.7, 3)
            else:
                pixels_per_cm = primary_ppc
        else:
            pixels_per_cm = primary_ppc
    elif h_cm > 0:
        px = px_h if px_h > 0 else px_w
        if px <= 0:
            return None
        pixels_per_cm = px / h_cm
        confidence = round(min(confidence, 0.75), 3)
    else:
        px = px_w if px_w > 0 else px_h
        if px <= 0:
            return None
        pixels_per_cm = px / w_cm
        confidence = round(min(confidence, 0.75), 3)

    if pixels_per_cm <= 0:
        return None

    return ScaleCalibration(
        pixels_per_cm=round(pixels_per_cm, 3),
        method=method,
        confidence=round(confidence, 3),
        reference_description=reference_description,
    )


async def calibrate_from_reference_object(
    frame_bytes: bytes,
    object_type: str = "credit_card",
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> ScaleCalibration | None:
    """Detect a known reference object in a frame and compute pixels-per-cm."""
    canonical_type = REFERENCE_OBJECT_ALIASES.get(
        re.sub(r"[^a-z0-9]+", "_", object_type.strip().lower()).strip("_"),
        "credit_card",
    )
    dims = REFERENCE_OBJECTS[canonical_type]
    known_width = dims["width"]
    known_height = dims["height"]
    display_name = canonical_type.replace("_", " ")

    prompt = f"""
Look at this image. Find the {display_name} in the image.

A standard {display_name} measures {known_width} cm wide and {known_height} cm tall.

Return a JSON object with:
- found: true/false — whether you can see a {display_name} in the image
- bbox: {{"x": int, "y": int, "width": int, "height": int}} — bounding box in pixels (only if found)
- pixel_width: int — width of the {display_name} in pixels (only if found)
- pixel_height: int — height of the {display_name} in pixels (only if found)
- orientation: "horizontal" or "vertical" — how the {display_name} is oriented (only if found)
- confidence: float 0-1

Return ONLY the JSON object.
""".strip()

    parsed = await _analyze_image_json(frame_bytes, prompt, model_id=model_id, client=client)
    longer_cm = max(known_width, known_height)
    shorter_cm = min(known_width, known_height)
    return _compute_scale_from_detection(
        parsed or {},
        known_width_cm=known_width,
        known_height_cm=known_height,
        method=canonical_type,
        reference_description=f"{display_name} ({longer_cm}x{shorter_cm} cm)",
        default_confidence=0.8,
    )


async def calibrate_from_custom_object(
    frame_bytes: bytes,
    object_description: str,
    known_height_cm: float | None = None,
    known_width_cm: float | None = None,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> ScaleCalibration | None:
    """Detect a user-described object in a frame and calibrate scale from spoken cm dimensions."""
    desc = re.sub(r"\s+", " ", (object_description or "").strip())
    if not desc or not frame_bytes:
        return None
    h_cm = float(known_height_cm) if known_height_cm is not None and known_height_cm > 0 else None
    w_cm = float(known_width_cm) if known_width_cm is not None and known_width_cm > 0 else None
    if h_cm is None and w_cm is None:
        return None

    if h_cm and w_cm:
        dim_text = f"approximately {h_cm:g} cm tall by {w_cm:g} cm wide"
        dim_label = f"{h_cm:g}x{w_cm:g} cm"
    elif h_cm:
        dim_text = f"approximately {h_cm:g} cm tall"
        dim_label = f"{h_cm:g} cm tall"
    else:
        dim_text = f"approximately {w_cm:g} cm wide"
        dim_label = f"{w_cm:g} cm wide"

    prompt = f"""
Look at this image. Find the object described by the user: "{desc}".
The user stated this object measures {dim_text}.

Return a JSON object with:
- found: true/false — whether you can clearly see "{desc}" in the image
- bbox: {{"x": int, "y": int, "width": int, "height": int}} — bounding box in pixels (only if found)
- pixel_width: int — width of the object in pixels (only if found)
- pixel_height: int — height of the object in pixels (only if found)
- orientation: "horizontal" or "vertical" — primary orientation in the image (only if found)
- confidence: float 0-1

Return ONLY the JSON object.
""".strip()

    parsed = await _analyze_image_json(frame_bytes, prompt, model_id=model_id, client=client)
    return _compute_scale_from_detection(
        parsed or {},
        known_width_cm=w_cm,
        known_height_cm=h_cm,
        method="user_reference",
        reference_description=f"{desc} ({dim_label})",
        default_confidence=0.72,
    )


async def calibrate_from_shelf_spacing(
    frame_bytes: bytes,
    shelf_brand: str | None = None,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> ScaleCalibration | None:
    """Detect vertical spacing between shelves and compute pixels-per-cm."""
    prompt = """
Look at this image of a bookshelf. Measure the vertical distance between two adjacent shelves.

Return a JSON object with:
- shelves_visible: int — number of shelf levels visible
- shelf_spacing_px: int — vertical pixel distance between two adjacent shelf surfaces
- confidence: float 0-1

If you can identify the bookshelf brand/model, also include:
- brand: string — e.g., "IKEA Billy", "IKEA Kallax"

Return ONLY the JSON object.
""".strip()

    parsed = await _analyze_image_json(frame_bytes, prompt, model_id=model_id, client=client)
    if not parsed:
        return None

    spacing_px = _safe_float(parsed.get("shelf_spacing_px"))
    shelves_visible = int(_safe_float(parsed.get("shelves_visible"), 0))
    if spacing_px <= 10 or shelves_visible < 1:
        return None

    if shelf_brand:
        brand_key = _normalize_brand(shelf_brand)
    else:
        brand_key = _normalize_brand(parsed.get("brand"))
    known_spacing_cm = KNOWN_SHELVES[brand_key]

    pixels_per_cm = spacing_px / known_spacing_cm
    if pixels_per_cm <= 0:
        return None

    confidence = _clamp_confidence(parsed.get("confidence"), 0.65)
    if brand_key == "generic_standard" and not shelf_brand:
        confidence = min(confidence, 0.6)

    return ScaleCalibration(
        pixels_per_cm=round(pixels_per_cm, 3),
        method="shelf_spacing",
        confidence=round(confidence, 3),
        reference_description=f"Shelf spacing ({brand_key}, {known_spacing_cm} cm)",
    )


async def calibrate_from_door(
    frame_bytes: bytes,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> ScaleCalibration | None:
    """Detect an interior door frame and compute pixels-per-cm."""
    prompt = """
Look at this image. Find any interior door or door frame visible.

Return a JSON object with:
- found: true/false
- door_height_px: int — height of the door in pixels (from floor to top of frame)
- door_width_px: int — width of the door in pixels
- is_standard_size: true/false — whether it appears to be a standard interior door
- confidence: float 0-1

Return ONLY the JSON object.
""".strip()

    parsed = await _analyze_image_json(frame_bytes, prompt, model_id=model_id, client=client)
    if not parsed or not parsed.get("found"):
        return None

    door_height_px = _safe_float(parsed.get("door_height_px"))
    if door_height_px <= 20:
        return None

    pixels_per_cm = door_height_px / STANDARD_DIMENSIONS["interior_door_height"]
    confidence = _clamp_confidence(parsed.get("confidence"), 0.55)
    if parsed.get("is_standard_size") is False:
        confidence *= 0.7

    return ScaleCalibration(
        pixels_per_cm=round(pixels_per_cm, 3),
        method="door_frame",
        confidence=round(confidence, 3),
        reference_description="Standard interior door (203 cm)",
    )


async def _estimate_tallest_shelf_calibration(
    frames: list[bytes],
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> ScaleCalibration:
    prompt = """
Look at this image. Estimate the total height in pixels of the tallest bookshelf unit visible.

Return a JSON object with:
- found: true/false
- tallest_shelf_px: int — height in pixels from bottom to top of the bookcase
- confidence: float 0-1

Return ONLY the JSON object.
""".strip()

    best_px = 0.0
    for frame in _sample_evenly(frames, max_count=3):
        parsed = await _analyze_image_json(frame, prompt, model_id=model_id, client=client)
        if parsed and parsed.get("found"):
            px = _safe_float(parsed.get("tallest_shelf_px"))
            if px > best_px:
                best_px = px

    if best_px > 20:
        return ScaleCalibration(
            pixels_per_cm=round(best_px / 180.0, 3),
            method="estimated",
            confidence=0.3,
            reference_description="Estimated typical bookshelf height (180 cm)",
        )

    return ScaleCalibration(
        pixels_per_cm=10.0,
        method="estimated",
        confidence=0.2,
        reference_description="Default fallback scale (10 px/cm)",
    )


def _sample_evenly(frames: list[bytes], max_count: int = 5) -> list[bytes]:
    if not frames:
        return []
    if len(frames) <= max_count:
        return list(frames)
    step = (len(frames) - 1) / (max_count - 1)
    indices = [round(i * step) for i in range(max_count)]
    return [frames[idx] for idx in indices]


async def auto_calibrate(
    frames: list[bytes],
    shelf_brand: str | None = None,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> ScaleCalibration:
    """Try calibration strategies in reliability order and return the highest-confidence result."""
    if not frames:
        return ScaleCalibration(
            pixels_per_cm=10.0,
            method="estimated",
            confidence=0.2,
            reference_description="No frames available; default fallback scale",
        )

    candidates: list[ScaleCalibration] = []

    # 1. Credit card on the 3 most recent frames (newest first)
    for frame in reversed(frames[-3:]):
        cal = await calibrate_from_reference_object(
            frame, "credit_card", model_id=model_id, client=client
        )
        if cal is not None:
            candidates.append(cal)
            if cal.confidence >= 0.75:
                return cal

    # 2. Shelf spacing on evenly sampled bookshelf frames
    for frame in _sample_evenly(frames, max_count=3):
        cal = await calibrate_from_shelf_spacing(
            frame, shelf_brand=shelf_brand, model_id=model_id, client=client
        )
        if cal is not None:
            candidates.append(cal)

    # 3. Door frame across sampled frames
    for frame in _sample_evenly(frames, max_count=4):
        cal = await calibrate_from_door(frame, model_id=model_id, client=client)
        if cal is not None:
            candidates.append(cal)

    if candidates:
        return max(candidates, key=lambda c: c.confidence)

    # 4. Fallback estimate (~180 cm typical bookcase)
    return await _estimate_tallest_shelf_calibration(
        frames, model_id=model_id, client=client
    )


def measure_spines(
    detected_spines: list[Any],
    calibration: ScaleCalibration,
) -> list[SpineMeasurement]:
    """Convert pixel dimensions of detected spines/books into centimeters."""
    ppc = calibration.pixels_per_cm
    if ppc <= 0:
        ppc = 10.0

    measurements: list[SpineMeasurement] = []
    for idx, item in enumerate(detected_spines):
        if isinstance(item, dict):
            book_id = str(item.get("book_id") or f"book_{idx + 1:03d}")
            height_px = _safe_float(item.get("spine_height_px"))
            width_px = _safe_float(item.get("spine_width_px"))
            base_conf = _clamp_confidence(item.get("confidence"), 0.5)
        else:
            book_id = str(getattr(item, "book_id", None) or f"book_{idx + 1:03d}")
            height_px = _safe_float(getattr(item, "spine_height_px", 0))
            width_px = _safe_float(getattr(item, "spine_width_px", 0))
            base_conf = _clamp_confidence(getattr(item, "confidence", 0.5), 0.5)

        height_cm = round(height_px / ppc, 2)
        width_cm = round(width_px / ppc, 2)

        conf = min(base_conf, calibration.confidence) if calibration.confidence > 0 else base_conf
        in_height_range = 10.0 <= height_cm <= 50.0
        in_width_range = 0.3 <= width_cm <= 10.0
        if not (in_height_range and in_width_range):
            conf = min(conf, 0.35)

        measurements.append(
            SpineMeasurement(
                book_id=book_id,
                height_cm=height_cm,
                width_cm=width_cm,
                confidence=round(conf, 3),
            )
        )
    return measurements


def estimate_room_from_size_label(size_label: str) -> RoomEstimate:
    """Fallback room dimensions from a verbal room-size description."""
    normalized = re.sub(r"[^a-z0-9]+", "_", size_label.strip().lower()).strip("_")
    if "small" in normalized or "study" in normalized or "office" in normalized:
        width_m, depth_m, ceiling_m = ROOM_SIZE_PRESETS["small_study"]
    elif "large" in normalized or "living" in normalized or "great" in normalized:
        width_m, depth_m, ceiling_m = ROOM_SIZE_PRESETS["large_living_room"]
    else:
        width_m, depth_m, ceiling_m = ROOM_SIZE_PRESETS["medium_bedroom"]

    floor_area = round(width_m * depth_m, 2)
    wall_area = round(2 * (width_m + depth_m) * ceiling_m * 0.90, 2)
    return RoomEstimate(
        floor_area_m2=floor_area,
        wall_area_m2=wall_area,
        room_width_m=width_m,
        room_depth_m=depth_m,
        ceiling_height_m=ceiling_m,
        wall_count=4,
        calibration_method="user_estimate",
        confidence=0.5,
    )


async def estimate_room_surfaces(
    frames: list[bytes],
    calibration: ScaleCalibration,
    *,
    user_room_size: str | None = None,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> RoomEstimate:
    """Estimate rectangular room floor area and wall area from panoramic sweep frames."""
    if user_room_size:
        return estimate_room_from_size_label(user_room_size)

    if not frames or calibration.pixels_per_cm <= 0:
        return estimate_room_from_size_label("medium_bedroom")

    sampled = _sample_evenly(frames, max_count=5)
    anchor_note = (
        f"\nVisual scale anchor reference: {calibration.reference_description}."
        if calibration.reference_description
        else ""
    )
    prompt = f"""
Analyze the room visible in this image. Estimate the room's dimensions.{anchor_note}

Return a JSON object with:
- walls_visible: list of {{"wall_id": int, "estimated_width_px": int, "estimated_height_px": int}}
- floor_visible: true/false
- estimated_floor_width_px: int (if floor visible)
- estimated_floor_depth_px: int (if floor visible, depth = how far the floor extends)
- room_shape: "rectangular", "L-shaped", "irregular", or "unknown"
- door_count: int — number of doors visible
- window_count: int — number of windows visible
- ceiling_visible: true/false
- estimated_ceiling_height_px: int (if ceiling visible)
- notes: string — any observations about the room

Return ONLY the JSON object.
""".strip()

    observations = await asyncio.gather(
        *(
            _analyze_image_json(frame, prompt, model_id=model_id, client=client)
            for frame in sampled
        )
    )

    px_per_m = calibration.pixels_per_cm * 100.0
    wall_widths_px: list[float] = []
    wall_heights_px: list[float] = []
    floor_widths_px: list[float] = []
    floor_depths_px: list[float] = []
    ceiling_heights_px: list[float] = []
    valid_obs = 0

    for obs in observations:
        if not obs:
            continue
        valid_obs += 1
        walls = obs.get("walls_visible")
        if isinstance(walls, list):
            for w in walls:
                if not isinstance(w, dict):
                    continue
                ww = _safe_float(w.get("estimated_width_px"))
                wh = _safe_float(w.get("estimated_height_px"))
                if ww > 20:
                    wall_widths_px.append(ww)
                if wh > 20:
                    wall_heights_px.append(wh)

        if obs.get("floor_visible"):
            fw = _safe_float(obs.get("estimated_floor_width_px"))
            fd = _safe_float(obs.get("estimated_floor_depth_px"))
            if fw > 20:
                floor_widths_px.append(fw)
            if fd > 20:
                floor_depths_px.append(fd)

        if obs.get("ceiling_visible"):
            ch = _safe_float(obs.get("estimated_ceiling_height_px"))
            if ch > 20:
                ceiling_heights_px.append(ch)

    if valid_obs == 0 or (not wall_widths_px and not floor_widths_px):
        fallback = estimate_room_from_size_label("medium_bedroom")
        fallback.calibration_method = calibration.method
        fallback.confidence = 0.25
        return fallback

    width_candidates = sorted(wall_widths_px + floor_widths_px, reverse=True)
    room_width_m = width_candidates[0] / px_per_m if width_candidates else 4.0

    if floor_depths_px:
        room_depth_m = max(floor_depths_px) / px_per_m
    elif len(width_candidates) >= 2:
        room_depth_m = width_candidates[1] / px_per_m
    else:
        room_depth_m = room_width_m * 0.85

    height_candidates = ceiling_heights_px or wall_heights_px
    if height_candidates:
        ceiling_height_m = sum(height_candidates) / len(height_candidates) / px_per_m
    else:
        ceiling_height_m = STANDARD_DIMENSIONS["standard_ceiling_height"] / 100.0

    confidence = min(0.85, max(0.35, calibration.confidence * 0.85))
    if not (2.1 <= ceiling_height_m <= 4.0):
        ceiling_height_m = max(2.1, min(4.0, ceiling_height_m))
        confidence = min(confidence, 0.35)

    room_width_m = max(1.5, min(20.0, room_width_m))
    room_depth_m = max(1.5, min(20.0, room_depth_m))

    floor_area_m2 = room_width_m * room_depth_m
    if not (5.0 <= floor_area_m2 <= 200.0):
        floor_area_m2 = max(5.0, min(200.0, floor_area_m2))
        confidence = min(confidence, 0.3)

    wall_perimeter = 2.0 * (room_width_m + room_depth_m)
    wall_area_m2 = wall_perimeter * ceiling_height_m * 0.90  # ~10% doors/windows
    if not (10.0 <= wall_area_m2 <= 500.0):
        wall_area_m2 = max(10.0, min(500.0, wall_area_m2))
        confidence = min(confidence, 0.3)

    return RoomEstimate(
        floor_area_m2=round(floor_area_m2, 2),
        wall_area_m2=round(wall_area_m2, 2),
        room_width_m=round(room_width_m, 2),
        room_depth_m=round(room_depth_m, 2),
        ceiling_height_m=round(ceiling_height_m, 2),
        wall_count=4,
        calibration_method=calibration.method,
        confidence=round(confidence, 3),
    )


__all__ = [
    "KNOWN_SHELVES",
    "REFERENCE_OBJECTS",
    "RoomEstimate",
    "STANDARD_DIMENSIONS",
    "ScaleCalibration",
    "SpineMeasurement",
    "auto_calibrate",
    "calibrate_from_custom_object",
    "calibrate_from_door",
    "calibrate_from_reference_object",
    "calibrate_from_shelf_spacing",
    "estimate_room_from_size_label",
    "estimate_room_surfaces",
    "measure_spines",
]
