# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""FastAPI + WebSocket backend for the Library Contents Claim Agent."""

from __future__ import annotations

# TODO: Replace [AUTHOR_EMAIL] before submission
__author__ = "Prashant Sharma"
__author_email__ = "[AUTHOR_EMAIL]"
__submission__ = "cozmo-ai-library-claim-agent-dec-2026"

import asyncio
import base64
import contextlib
import inspect
import json
import logging
import os
import secrets
import sys
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


def _load_dotenv() -> None:
    env_path = APP_DIR / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _cors_origins() -> list[str]:
    raw = os.getenv("LIBRARY_CORS_ORIGINS", "")
    if raw.strip():
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return ["http://127.0.0.1:4177", "http://localhost:4177"]


_load_dotenv()

from agent import MODEL, build_initial_workflow_state, run_adk_claim_workflow  # noqa: E402
from api_keys import (  # noqa: E402
    get_rotating_client,
    has_configured_api_key,
)
from book_tracker import BookTracker  # noqa: E402
from claim_packet import generate_voice_summary  # noqa: E402
from frame_sampler import FrameSampler  # noqa: E402
from live_tools import (  # noqa: E402
    LIVE_MODEL_ID,
    TOOL_NAMES,
    build_live_config,
    camera_mode_instruction,
    scheduling_for,
    tool_headline,
)
from measurement import (  # noqa: E402
    ScaleCalibration,
    auto_calibrate,
    calibrate_from_custom_object,
    calibrate_from_door,
    calibrate_from_reference_object,
    calibrate_from_shelf_spacing,
    estimate_room_surfaces,
    measure_spines,
)
from non_book_detector import NonBookTracker, scan_frames_for_non_books  # noqa: E402
from ocr_pipeline import identify_book, identify_books_batch  # noqa: E402
from pricing import price_book, price_library  # noqa: E402
from spine_detection import detect_spines  # noqa: E402
from sweep_manager import SweepManager, SweepPhase, SweepStats, normalize_sweep_mode  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

GENAI_CLIENT = None

SESSION_TTL = 30 * 60
MAX_SESSIONS = 32
MAX_CAPTURED_FRAMES = 180
MAX_MESSAGE_BYTES = 800_000

FLASH_MODEL_CANDIDATES = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash",
]
LIVE_MODEL_CANDIDATES = [
    "gemini-3.8-live",
    "gemini-3.8-live-extended-thinking",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025",
]


class SessionResponse(BaseModel):
    session_id: str
    model: str
    live_model: str
    flash_model: str
    has_api_key: bool
    state: dict[str, Any]


class ProbeModelsRequest(BaseModel):
    api_key: str | None = None
    probe_flash: bool = True
    probe_live: bool = True


class ModelOverrideRequest(BaseModel):
    api_key: str | None = None
    live_model: str | None = None
    flash_model: str | None = None
    workflow_model: str | None = None


@dataclass
class IntakeSession:
    session_id: str
    detected_books: list[dict[str, Any]] = field(default_factory=list)
    non_book_items: list[dict[str, Any]] = field(default_factory=list)
    frames: list[bytes] = field(default_factory=list)
    prices: dict[str, Any] = field(default_factory=dict)
    room_measurements: dict[str, Any] = field(default_factory=dict)
    calibration: ScaleCalibration | None = None
    room_calibration: ScaleCalibration | None = None
    room_anchor_frames: list[bytes] = field(default_factory=list)
    shelf_brand: str | None = None
    sweep_active: bool = False
    sweep_mode: str = "bookshelf_sweep"
    book_tracker: BookTracker = field(default_factory=BookTracker)
    non_book_tracker: NonBookTracker = field(default_factory=NonBookTracker)
    frame_sampler: FrameSampler = field(default_factory=FrameSampler)
    sweep_manager: SweepManager | None = None
    frame_process_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    transcript: list[dict[str, str]] = field(default_factory=list)
    tool_activity: list[dict[str, Any]] = field(default_factory=list)
    last_workflow: dict[str, Any] | None = None
    last_frame: bytes | None = None
    last_frame_at: float = 0.0
    last_frame_id: str = ""
    camera_enabled: bool = False
    camera_mode_revision: int = 0
    packet_ready: bool = False
    api_key: str | None = None
    _session_client: Any = None
    live_model: str | None = field(default_factory=lambda: LIVE_MODEL_ID)
    flash_model: str = field(
        default_factory=lambda: os.getenv("LIBRARY_FLASH_MODEL", "gemini-3.8-flash")
    )
    workflow_model: str = field(default_factory=lambda: os.getenv("LIBRARY_WORKFLOW_MODEL", MODEL))
    model_probe_results: dict[str, Any] = field(default_factory=dict)
    discovered_flash_models: list[str] = field(default_factory=list)
    owner: str = ""
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    revision: int = 0
    deleted: bool = False
    workflow_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    live_socket: Any = None
    tasks: set[asyncio.Task[Any]] = field(default_factory=set)


sessions: dict[str, IntakeSession] = {}


def _has_api_key(session: IntakeSession | None = None) -> bool:
    if session is not None and session.api_key:
        return True
    return has_configured_api_key()


def _client(session: IntakeSession | None = None):
    if not _has_api_key(session):
        raise HTTPException(
            status_code=503,
            detail=(
                "Missing Gemini API key. Enter your API key in Setup & Models or add it to "
                f"{APP_DIR / '.env'}."
            ),
        )
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Missing google-genai package. Run pip install -r requirements.txt.",
        ) from exc

    if session is not None and session.api_key:
        if session._session_client is None:
            session._session_client = genai.Client(
                api_key=session.api_key,
                http_options=types.HttpOptions(timeout=25_000),
            )
        return session._session_client

    client, _ = get_rotating_client(timeout_ms=25_000)
    return client


def _pipeline_client(session: IntakeSession | None = None):
    """Use session's user-entered client if set, else None to rotate .env keys."""
    if session is not None and session.api_key:
        return _client(session)
    return None


async def _call_pipeline_fn(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Pass optional model_id/client only if the target callable accepts them."""
    sig = inspect.signature(fn)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters and v is not None}
    return await fn(*args, **filtered)


def _total_inventory_value(session: IntakeSession) -> float:
    total = 0.0
    for book in session.detected_books:
        val = book.get("replacement_value")
        if val is not None:
            total += float(val)
    for item in session.non_book_items:
        val = item.get("estimated_value")
        if val is not None:
            total += float(val)
    return round(total, 2)


def _sync_session_inventory(session: IntakeSession) -> None:
    if session.sweep_manager is not None:
        sm = session.sweep_manager
        session.sweep_mode = sm.sweep_mode
        if sm.calibration is not None:
            session.calibration = sm.calibration
        if sm.room_calibration is not None:
            session.room_calibration = sm.room_calibration
        if sm.room_measurements:
            session.room_measurements = sm.room_measurements
        if sm.pricing_result:
            session.prices = sm.pricing_result
        pkt = sm.get_claim_packet()
        if pkt is not None:
            session.packet_ready = True
            session.last_workflow = {**(session.last_workflow or {}), "claim_packet": pkt}
        session.frames = sm.sweep_frames or session.frame_sampler.stored_frames
    else:
        session.frames = session.frame_sampler.stored_frames
    session.detected_books = session.book_tracker.to_session_dicts()
    if session.non_book_tracker.get_items():
        session.non_book_items = session.non_book_tracker.to_session_dicts()


def _ensure_sweep_manager(
    session: IntakeSession,
    *,
    websocket: Any = None,
    send_fn: Any = None,
) -> SweepManager:
    if session.sweep_manager is None:
        def _sync_cb() -> None:
            _sync_session_inventory(session)
            session.revision += 1

        session.sweep_manager = SweepManager(
            book_tracker=session.book_tracker,
            non_book_tracker=session.non_book_tracker,
            websocket=websocket,
            send_fn=send_fn,
            on_state_sync=_sync_cb,
            flash_model_fn=lambda: session.flash_model,
            client_fn=lambda: _pipeline_client(session),
            shelf_brand_fn=lambda: session.shelf_brand,
            session_id=session.session_id,
            max_stored_frames=MAX_CAPTURED_FRAMES,
        )
        if session.calibration is not None:
            session.sweep_manager.calibration = session.calibration
        if session.room_calibration is not None:
            session.sweep_manager.room_calibration = session.room_calibration
        if session.room_anchor_frames:
            session.sweep_manager.room_anchor_frames = list(session.room_anchor_frames)
        session.sweep_manager.set_mode(session.sweep_mode)
    else:
        session.sweep_manager.attach_transport(websocket=websocket, send_fn=send_fn)
    return session.sweep_manager


def _sweep_stats_payload(session: IntakeSession) -> dict[str, Any]:
    if session.sweep_manager is not None:
        return session.sweep_manager.stats.to_dict()
    return SweepStats().to_dict()


def _apply_calibration_to_books(session: IntakeSession) -> tuple[int, float | None]:
    if session.calibration is None:
        return 0, None
    inventory = session.book_tracker.get_inventory()
    if not inventory:
        return 0, None
    measurements = measure_spines(inventory, session.calibration)
    for m in measurements:
        session.book_tracker.update_measurements(
            m.book_id, m.height_cm, m.width_cm, m.confidence
        )
    avg_h = round(sum(m.height_cm for m in measurements) / len(measurements), 2)
    return len(measurements), avg_h


def _calibration_payload(session: IntakeSession) -> dict[str, Any] | None:
    cal = session.calibration or session.room_calibration
    if cal is None:
        return None
    return {
        "method": cal.method,
        "pixels_per_cm": cal.pixels_per_cm,
        "confidence": cal.confidence,
        "reference_description": cal.reference_description,
    }


def _pricing_summary_payload(session: IntakeSession) -> dict[str, Any]:
    priced_books = [
        b for b in session.detected_books if b.get("replacement_value") is not None
    ]
    api_priced = sum(
        1
        for b in priced_books
        if (b.get("price_source") or "") in {"google_books", "open_library"}
    )
    estimated = sum(
        1 for b in priced_books if (b.get("price_source") or "") == "estimated"
    )
    books_total = round(
        sum(float(b.get("replacement_value") or 0.0) for b in priced_books), 2
    )
    most_expensive = None
    least_expensive = None
    if priced_books:
        max_book = max(priced_books, key=lambda b: float(b.get("replacement_value") or 0.0))
        min_book = min(priced_books, key=lambda b: float(b.get("replacement_value") or 0.0))
        most_expensive = {
            "title": max_book.get("title"),
            "price": max_book.get("replacement_value"),
            "source": max_book.get("price_source"),
        }
        least_expensive = {
            "title": min_book.get("title"),
            "price": min_book.get("replacement_value"),
            "source": min_book.get("price_source"),
        }
    return {
        "total_value": _total_inventory_value(session),
        "books_total_value": books_total,
        "currency": "USD",
        "books_priced": len(priced_books),
        "books_api_priced": api_priced,
        "books_estimated": estimated,
        "avg_price": round(books_total / len(priced_books), 2) if priced_books else 0.0,
        "most_expensive": most_expensive,
        "least_expensive": least_expensive,
    }


def _inventory_payload(session: IntakeSession) -> dict[str, Any]:
    _sync_session_inventory(session)
    total_value = _total_inventory_value(session)
    pricing_summary = _pricing_summary_payload(session)
    books_summary = [
        {
            "book_id": b.book_id,
            "title": b.title,
            "author": b.author,
            "times_seen": b.times_seen,
            "confidence": b.confidence,
            "spine_height_cm": b.spine_height_cm,
            "spine_width_cm": b.spine_width_cm,
            "measurement_confidence": b.measurement_confidence,
            "isbn": b.isbn,
            "replacement_value": b.replacement_value,
            "currency": b.currency,
            "price_source": b.price_source,
            "price_source_url": b.price_source_url,
            "price_confidence": b.price_confidence,
            "price_retrieved_at": b.price_retrieved_at,
        }
        for b in session.book_tracker.get_inventory()
    ]
    return {
        "type": "inventory_update",
        "book_count": session.book_tracker.get_count(),
        "non_book_count": len(session.non_book_items),
        "priced_count": pricing_summary["books_priced"],
        "frame_count": len(session.frames),
        "total_value": total_value,
        "pricing_summary": pricing_summary,
        "books": session.detected_books,
        "non_book_items": session.non_book_items,
        "room_measurements": session.room_measurements,
        "calibration": _calibration_payload(session),
        "sweep_active": session.sweep_active,
        "sweep_stats": _sweep_stats_payload(session),
        "packet_ready": session.packet_ready,
        "data": {
            "books": books_summary,
            "total_count": session.book_tracker.get_count(),
            "total_value": total_value,
            "pricing_summary": pricing_summary,
        },
    }


async def _calibrate_scale(
    session: IntakeSession,
    method: str = "credit_card",
    shelf_brand: str | None = None,
    custom_object_description: str | None = None,
    known_height_cm: float | None = None,
    known_width_cm: float | None = None,
    scope: str | None = None,
) -> dict[str, Any]:
    """Calibrate pixels-per-cm using a preset, shelf brand, or custom spoken object."""
    if shelf_brand:
        session.shelf_brand = shelf_brand

    candidate_frames: list[bytes] = []
    if session.last_frame is not None:
        candidate_frames.append(session.last_frame)
    for frame_buf in (
        (list(session.sweep_manager.room_frames[-4:]) if session.sweep_manager is not None else [])
        + (list(session.sweep_manager.sweep_frames[-4:]) if session.sweep_manager is not None else [])
        + list(session.frame_sampler.stored_frames[-4:])
    ):
        if frame_buf not in candidate_frames:
            candidate_frames.append(frame_buf)

    if not candidate_frames:
        return {
            "success": False,
            "message": "No camera frame available yet. Ask the user to turn on the camera and show the reference object.",
        }

    session_client = _pipeline_client(session)
    normalized_method = (method or "credit_card").strip().lower()
    has_custom = bool(
        (custom_object_description and custom_object_description.strip())
        and (known_height_cm or known_width_cm)
    )
    if normalized_method == "custom_object" and not has_custom:
        return {
            "success": False,
            "message": "Please mention both the object and at least one approximate size in cm.",
        }

    cal: ScaleCalibration | None = None
    matched_frame: bytes | None = None
    for frame in candidate_frames[:4]:
        if has_custom or normalized_method == "custom_object":
            cal = await _call_pipeline_fn(
                calibrate_from_custom_object,
                frame,
                object_description=custom_object_description or "",
                known_height_cm=known_height_cm,
                known_width_cm=known_width_cm,
                model_id=session.flash_model,
                client=session_client,
            )
        elif normalized_method == "shelf_brand" or shelf_brand:
            cal = await _call_pipeline_fn(
                calibrate_from_shelf_spacing,
                frame,
                shelf_brand=shelf_brand,
                model_id=session.flash_model,
                client=session_client,
            )
        elif normalized_method == "door_frame":
            cal = await _call_pipeline_fn(
                calibrate_from_door,
                frame,
                model_id=session.flash_model,
                client=session_client,
            )
        else:
            cal = await _call_pipeline_fn(
                calibrate_from_reference_object,
                frame,
                object_type=normalized_method,
                model_id=session.flash_model,
                client=session_client,
            )
        if cal is not None:
            matched_frame = frame
            break

    if cal is None:
        label = (custom_object_description or normalized_method).replace("_", " ")
        return {
            "success": False,
            "message": f"Could not detect {label} in recent camera frames. Please point the camera at it clearly.",
        }

    raw_scope = (scope or "").strip().lower()
    if raw_scope in {"room", "shelf"}:
        target_scope = raw_scope
    elif (has_custom or normalized_method == "door_frame") and session.calibration is not None:
        target_scope = "room"
    elif has_custom and any(
        kw in (custom_object_description or "").lower()
        for kw in ("wall", "door", "floor", "window", "bag", "chair", "table", "desk", "sofa")
    ):
        target_scope = "room"
    else:
        target_scope = "shelf"

    if target_scope == "room":
        session.room_calibration = cal
        if session.calibration is None:
            session.calibration = cal
        if matched_frame is not None and matched_frame not in session.room_anchor_frames:
            session.room_anchor_frames = (session.room_anchor_frames + [matched_frame])[-5:]
    else:
        session.calibration = cal

    session.room_measurements["calibration_method"] = cal.method
    spines_measured, _ = _apply_calibration_to_books(session)
    if session.sweep_manager is not None:
        session.sweep_manager.calibration = session.calibration
        session.sweep_manager.room_calibration = session.room_calibration
        session.sweep_manager.room_anchor_frames = list(session.room_anchor_frames)
    _sync_session_inventory(session)
    session.revision += 1

    return {
        "success": True,
        "scope": target_scope,
        "method": cal.method,
        "pixels_per_cm": cal.pixels_per_cm,
        "confidence": cal.confidence,
        "reference_description": cal.reference_description,
        "spines_measured": spines_measured,
    }


async def _measure_room(
    session: IntakeSession,
    user_room_size: str | None = None,
) -> dict[str, Any]:
    """Calibrate scale if needed, measure all tracked book spines in cm, and estimate room areas."""
    frames = list(session.frame_sampler.stored_frames)
    if session.sweep_manager is not None:
        if session.sweep_manager.room_frames:
            frames = list(session.sweep_manager.room_frames)
        elif session.sweep_manager.sweep_frames:
            frames = list(session.sweep_manager.sweep_frames)
    if session.last_frame is not None and (not frames or frames[-1] != session.last_frame):
        frames.append(session.last_frame)

    session_client = _pipeline_client(session)

    if session.calibration is None and session.room_calibration is None:
        session.calibration = await _call_pipeline_fn(
            auto_calibrate,
            frames,
            shelf_brand=session.shelf_brand,
            model_id=session.flash_model,
            client=session_client,
        )

    room_cal = session.room_calibration or session.calibration
    if session.calibration is None and room_cal is not None:
        session.calibration = room_cal

    spines_measured, avg_book_height_cm = _apply_calibration_to_books(session)

    anchor_list = session.room_anchor_frames[-3:]
    room_frames = anchor_list + [frame for frame in frames[-10:] if frame not in anchor_list]
    room_estimate = await _call_pipeline_fn(
        estimate_room_surfaces,
        room_frames,
        room_cal,
        user_room_size=user_room_size,
        model_id=session.flash_model,
        client=session_client,
    )

    session.room_measurements = {
        "floor_area_m2": room_estimate.floor_area_m2,
        "wall_area_m2": room_estimate.wall_area_m2,
        "room_width_m": room_estimate.room_width_m,
        "room_depth_m": room_estimate.room_depth_m,
        "ceiling_height_m": room_estimate.ceiling_height_m,
        "wall_count": room_estimate.wall_count,
        "calibration_method": room_estimate.calibration_method,
        "confidence": room_estimate.confidence,
    }
    if session.sweep_manager is not None:
        sm = session.sweep_manager
        sm.calibration = session.calibration
        sm.room_calibration = session.room_calibration
        sm.room_measurements = dict(session.room_measurements)
        sm.stats.room_floor_area_m2 = room_estimate.floor_area_m2
        sm.stats.room_wall_area_m2 = room_estimate.wall_area_m2
        sm.stats.room_ceiling_height_m = room_estimate.ceiling_height_m
        sm._room_post_done = True
        sm._room_dirty = False
    _sync_session_inventory(session)
    session.revision += 1

    return {
        "calibration_method": room_cal.method,
        "calibration_confidence": room_cal.confidence,
        "spines_measured": spines_measured,
        "avg_book_height_cm": avg_book_height_cm,
        "floor_area_m2": room_estimate.floor_area_m2,
        "wall_area_m2": room_estimate.wall_area_m2,
        "room_width_m": room_estimate.room_width_m,
        "room_depth_m": room_estimate.room_depth_m,
        "ceiling_height_m": room_estimate.ceiling_height_m,
        "confidence": room_estimate.confidence,
    }


async def _price_library(session: IntakeSession) -> dict[str, Any]:
    """Price all tracked books via Open Library + Google Books + deterministic fallback."""
    inventory = session.book_tracker.get_inventory()
    if not inventory:
        summary = _pricing_summary_payload(session)
        session.prices = {**summary, "prices": []}
        return {**summary, "prices": []}

    book_dicts = [
        {
            "book_id": b.book_id,
            "title": b.title,
            "author": b.author,
            "isbn": b.isbn,
            "spine_height_cm": b.spine_height_cm,
            "spine_width_cm": b.spine_width_cm,
        }
        for b in inventory
    ]
    pricing_result = await price_library(book_dicts)

    for entry in pricing_result.get("prices", []):
        book_id = entry.get("book_id")
        if book_id:
            session.book_tracker.update_price(
                book_id=str(book_id),
                price=float(entry.get("price") or 0.0),
                currency=str(entry.get("currency") or "USD"),
                source=str(entry.get("source") or "estimated"),
                source_url=str(entry.get("source_url") or ""),
                isbn=entry.get("isbn"),
                retrieved_at=str(entry.get("retrieved_at") or ""),
                confidence=float(entry.get("confidence") or 0.0),
            )

    _sync_session_inventory(session)
    session.revision += 1
    summary = _pricing_summary_payload(session)
    payload = {
        **summary,
        "prices": pricing_result.get("prices", []),
    }
    session.prices = payload
    return payload


async def _detect_books_in_frame(session: IntakeSession) -> dict[str, Any]:
    """Run spine detection + OCR on the latest camera frame and start sweep sampling."""
    if not session.frame_sampler.is_active:
        session.frame_sampler.start()
    session.sweep_active = True

    frame = session.last_frame
    if frame is None or (time.monotonic() - session.last_frame_at > 12.0):
        return {
            "books_found_this_frame": 0,
            "new_books": 0,
            "total_unique_books": session.book_tracker.get_count(),
            "new_titles": [],
            "message": "No fresh camera frame available yet. Keep aiming at the shelf.",
        }

    async with session.frame_process_lock:
        frame_index = session.frame_sampler._frame_count + 1
        session.frame_sampler._frame_count = frame_index
        if len(session.frame_sampler.stored_frames) >= session.frame_sampler.max_stored_frames:
            session.frame_sampler.stored_frames.pop(0)
        session.frame_sampler.stored_frames.append(frame)

        session_client = _pipeline_client(session)
        spines = await _call_pipeline_fn(
            detect_spines,
            frame,
            frame_index=frame_index,
            model_id=session.flash_model,
            client=session_client,
        )
        identifications = await _call_pipeline_fn(
            identify_books_batch,
            [spine.raw_text for spine in spines],
            model_id=session.flash_model,
            client=session_client,
        )

        new_books = 0
        new_titles: list[str] = []
        for spine, ident in zip(spines, identifications):
            tracked, is_new = session.book_tracker.add_detection(spine, ident)
            if is_new:
                new_books += 1
                new_titles.append(tracked.title)

        _apply_calibration_to_books(session)
        _sync_session_inventory(session)
        session.revision += 1

    return {
        "books_found_this_frame": len(spines),
        "new_books": new_books,
        "total_unique_books": session.book_tracker.get_count(),
        "new_titles": new_titles,
        "summary": session.book_tracker.get_summary(),
    }


def _available_models_payload(session: IntakeSession) -> dict[str, list[str]]:
    flash_list = list(FLASH_MODEL_CANDIDATES)
    for model_id in session.discovered_flash_models + [session.flash_model, session.workflow_model]:
        if model_id and model_id not in flash_list:
            flash_list.append(model_id)
    live_list = list(LIVE_MODEL_CANDIDATES)
    if session.live_model and session.live_model not in live_list:
        live_list.append(session.live_model)
    return {"flash_models": flash_list, "live_models": live_list}


def _ui_state(session: IntakeSession) -> dict[str, Any]:
    workflow = session.last_workflow or build_initial_workflow_state(
        session_id=session.session_id,
        detected_books=session.detected_books,
        non_book_items=session.non_book_items,
        room_measurements=session.room_measurements,
        started_at_monotonic=session.created_at,
    )
    return {
        "session_id": session.session_id,
        "revision": session.revision,
        "model": session.workflow_model,
        "workflow_model": session.workflow_model,
        "flash_model": session.flash_model,
        "live_model": session.live_model or LIVE_MODEL_ID,
        "has_api_key": _has_api_key(session),
        "has_custom_api_key": bool(session.api_key),
        "available_models": _available_models_payload(session),
        "model_probe_results": session.model_probe_results,
        "sweep_active": session.sweep_active,
        "sweep_mode": session.sweep_mode,
        "camera_enabled": session.camera_enabled,
        "book_count": len(session.detected_books),
        "non_book_count": len(session.non_book_items),
        "priced_count": sum(
            1 for book in session.detected_books if book.get("replacement_value") is not None
        ),
        "frame_count": len(session.frames),
        "total_value": _total_inventory_value(session),
        "pricing_summary": _pricing_summary_payload(session),
        "books": session.detected_books,
        "non_book_items": session.non_book_items,
        "room_measurements": session.room_measurements,
        "calibration": _calibration_payload(session),
        "sweep_stats": _sweep_stats_payload(session),
        "packet_ready": session.packet_ready,
        "transcript": session.transcript,
        "tool_activity": session.tool_activity[-12:],
        "claim_packet": workflow.get("claim_packet"),
    }


def append_turn(
    session: IntakeSession, speaker: str, text: str, turn_id: str | None = None
) -> str:
    text = text.strip()[:8000]
    turn_id = turn_id or uuid.uuid4().hex
    if any(t.get("id") == turn_id for t in session.transcript):
        return turn_id
    if len(session.transcript) >= 300:
        raise ValueError("Session conversation limit reached. Download the packet and start a new sweep.")
    session.transcript.append({"id": turn_id, "speaker": speaker, "text": text})
    if speaker == "Policyholder":
        session.revision += 1
    session.updated_at = time.monotonic()
    return turn_id


def set_camera_mode(session: IntakeSession, enabled: bool) -> bool:
    changed = session.camera_enabled != enabled
    if changed:
        session.camera_enabled = enabled
        session.sweep_active = enabled
        session.camera_mode_revision += 1
    if not enabled:
        session.frame_sampler.stop()
        session.last_frame = None
        session.last_frame_id = ""
        session.last_frame_at = 0.0
    return changed


async def discard_session(session: IntakeSession) -> None:
    session.deleted = True
    sessions.pop(session.session_id, None)
    if session.sweep_manager is not None:
        with contextlib.suppress(Exception):
            await session.sweep_manager.cancel()
    if session.live_socket:
        with contextlib.suppress(Exception):
            await session.live_socket.close(code=1000)
    for task in list(session.tasks):
        task.cancel()
    if session.tasks:
        await asyncio.gather(*list(session.tasks), return_exceptions=True)
    session.frames.clear()
    session.last_frame = None


async def cleanup_sessions() -> None:
    for session in list(sessions.values()):
        if time.monotonic() - session.updated_at > SESSION_TTL:
            await discard_session(session)


def owned_session(session_id: str, owner: str | None) -> IntakeSession:
    session = sessions.get(session_id)
    if (
        not session
        or session.deleted
        or not owner
        or not secrets.compare_digest(session.owner, owner)
    ):
        raise HTTPException(404, "Session not found or expired. Start a new sweep.")
    if time.monotonic() - session.updated_at > SESSION_TTL:
        raise HTTPException(410, "Session expired. Start a new sweep.")
    session.updated_at = time.monotonic()
    return session


@asynccontextmanager
async def lifespan(_app: FastAPI):
    async def sweep():
        while True:
            await asyncio.sleep(60)
            await cleanup_sessions()

    cleanup_task = asyncio.create_task(sweep())
    try:
        yield
    finally:
        cleanup_task.cancel()
        await asyncio.gather(cleanup_task, return_exceptions=True)
        for session in list(sessions.values()):
            await discard_session(session)


app = FastAPI(title="Library Contents Claim Agent API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


def allowed_origin(origin: str | None, host: str, scheme: str = "http") -> bool:
    if not origin:
        return False
    return origin in set(_cors_origins()) | {f"{scheme}://{host}"}


@app.middleware("http")
async def request_guard(request: Request, call_next):
    origin = request.headers.get("origin")
    host = request.headers.get("host", "")
    if origin and not allowed_origin(origin, host, request.url.scheme):
        return Response("Origin not allowed", status_code=403)
    try:
        length = int(request.headers.get("content-length", 0) or 0)
    except ValueError:
        return Response("Invalid Content-Length", status_code=400)
    if request.url.path.startswith("/api") and length > 16000:
        return Response("Request too large", status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "model": MODEL,
        "live_model": LIVE_MODEL_ID,
        "flash_model": os.getenv("LIBRARY_FLASH_MODEL", "gemini-3.8-flash"),
        "has_api_key": _has_api_key(),
        "tools": TOOL_NAMES,
        "flash_candidates": FLASH_MODEL_CANDIDATES,
        "live_candidates": LIVE_MODEL_CANDIDATES,
    }


@app.post("/api/sessions", response_model=SessionResponse)
async def create_session(request: Request, response: Response) -> SessionResponse:
    await cleanup_sessions()
    owner = request.cookies.get("library_owner") or secrets.token_urlsafe(32)
    if len(sessions) >= MAX_SESSIONS or sum(s.owner == owner for s in sessions.values()) >= 4:
        raise HTTPException(429, "Too many active sessions. Reset an existing session first.")
    session = IntakeSession(session_id=uuid.uuid4().hex, owner=owner)
    append_turn(
        session,
        "Agent",
        "Hi! I'll help inventory and value your library. Tap Talk and Camera to begin panning across your bookshelves.",
    )
    sessions[session.session_id] = session
    session.last_workflow = build_initial_workflow_state(
        session_id=session.session_id,
        started_at_monotonic=session.created_at,
    )
    response.set_cookie(
        "library_owner",
        owner,
        httponly=True,
        samesite="lax",
        max_age=SESSION_TTL,
        secure=request.url.scheme == "https",
    )
    return SessionResponse(
        session_id=session.session_id,
        model=session.workflow_model,
        live_model=session.live_model or LIVE_MODEL_ID,
        flash_model=session.flash_model,
        has_api_key=_has_api_key(session),
        state=_ui_state(session),
    )


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str, request: Request) -> dict[str, Any]:
    session = owned_session(session_id, request.cookies.get("library_owner"))
    return {
        "session_id": session.session_id,
        "state": _ui_state(session),
        "has_api_key": _has_api_key(session),
    }


async def _probe_flash_model(client: Any, model_id: str) -> dict[str, Any]:
    started = time.monotonic()
    try:
        async with asyncio.timeout(6.0):
            await client.aio.models.generate_content(
                model=model_id,
                contents="Reply with OK.",
            )
        return {
            "model": model_id,
            "ok": True,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "error": None,
        }
    except Exception as exc:
        return {
            "model": model_id,
            "ok": False,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }


async def _probe_live_model(client: Any, model_id: str) -> dict[str, Any]:
    from google.genai import types

    started = time.monotonic()
    try:
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            http_options=types.HttpOptions(
                api_version="v1beta",
                base_url="https://generativelanguage.googleapis.com",
            ),
        )
        async with asyncio.timeout(5.0):
            async with client.aio.live.connect(model=model_id, config=config):
                pass
        return {
            "model": model_id,
            "ok": True,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "error": None,
        }
    except Exception as exc:
        return {
            "model": model_id,
            "ok": False,
            "latency_ms": int((time.monotonic() - started) * 1000),
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }


def _discover_gemini_models(client: Any) -> list[str]:
    try:
        discovered: list[str] = []
        for item in client.models.list():
            name = str(getattr(item, "name", "") or "").removeprefix("models/")
            actions = getattr(item, "supported_actions", None) or []
            if name.startswith("gemini-") and "generateContent" in actions:
                discovered.append(name)
        return discovered
    except Exception:
        logger.debug("Model discovery skipped or failed", exc_info=True)
        return []


@app.post("/api/sessions/{session_id}/probe")
async def probe_session_models(
    session_id: str,
    body: ProbeModelsRequest,
    request: Request,
) -> dict[str, Any]:
    session = owned_session(session_id, request.cookies.get("library_owner"))
    if body.api_key is not None and body.api_key.strip():
        session.api_key = body.api_key.strip()
        session._session_client = None

    if not _has_api_key(session):
        raise HTTPException(400, "Enter a Gemini API key first before testing models.")

    client = _client(session)
    flash_tasks = (
        [_probe_flash_model(client, m) for m in FLASH_MODEL_CANDIDATES]
        if body.probe_flash
        else []
    )
    live_tasks = (
        [_probe_live_model(client, m) for m in LIVE_MODEL_CANDIDATES]
        if body.probe_live
        else []
    )
    discovered_task = asyncio.to_thread(_discover_gemini_models, client)

    all_flash, all_live, discovered = await asyncio.gather(
        asyncio.gather(*flash_tasks) if flash_tasks else asyncio.sleep(0, result=[]),
        asyncio.gather(*live_tasks) if live_tasks else asyncio.sleep(0, result=[]),
        discovered_task,
    )
    if discovered:
        session.discovered_flash_models = discovered

    working_flash = [r["model"] for r in all_flash if r.get("ok")]
    working_live = [r["model"] for r in all_live if r.get("ok")]

    if working_flash:
        session.flash_model = working_flash[0]
        session.workflow_model = working_flash[0]
    if working_live:
        session.live_model = working_live[0]

    session.model_probe_results = {
        "tested_at": time.time(),
        "flash": all_flash,
        "live": all_live,
        "working_flash": working_flash,
        "working_live": working_live,
    }
    session.revision += 1

    return {
        "session_id": session.session_id,
        "has_api_key": _has_api_key(session),
        "selected": {
            "live_model": session.live_model or LIVE_MODEL_ID,
            "flash_model": session.flash_model,
            "workflow_model": session.workflow_model,
        },
        "probe": session.model_probe_results,
        "available_models": _available_models_payload(session),
        "state": _ui_state(session),
    }


@app.post("/api/sessions/{session_id}/models")
async def override_session_models(
    session_id: str,
    body: ModelOverrideRequest,
    request: Request,
) -> dict[str, Any]:
    session = owned_session(session_id, request.cookies.get("library_owner"))
    reconnect_needed = False

    if body.api_key is not None:
        trimmed_key = body.api_key.strip()
        if trimmed_key and trimmed_key != session.api_key:
            session.api_key = trimmed_key
            session._session_client = None
            reconnect_needed = True

    if body.live_model is not None and body.live_model.strip():
        next_live = body.live_model.strip()
        if next_live != session.live_model:
            session.live_model = next_live
            reconnect_needed = True

    if body.flash_model is not None and body.flash_model.strip():
        session.flash_model = body.flash_model.strip()

    if body.workflow_model is not None and body.workflow_model.strip():
        session.workflow_model = body.workflow_model.strip()

    session.revision += 1

    if reconnect_needed and session.live_socket is not None:
        with contextlib.suppress(Exception):
            await session.live_socket.close(code=1000)

    return {
        "session_id": session.session_id,
        "has_api_key": _has_api_key(session),
        "reconnect_needed": reconnect_needed,
        "selected": {
            "live_model": session.live_model or LIVE_MODEL_ID,
            "flash_model": session.flash_model,
            "workflow_model": session.workflow_model,
        },
        "available_models": _available_models_payload(session),
        "state": _ui_state(session),
    }


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, request: Request) -> dict[str, bool]:
    session = owned_session(session_id, request.cookies.get("library_owner"))
    await discard_session(session)
    return {"deleted": True}


def _stub_claim_packet_response(session: IntakeSession) -> Response:
    workflow = build_initial_workflow_state(
        session_id=session.session_id,
        detected_books=session.detected_books,
        non_book_items=session.non_book_items,
        room_measurements=session.room_measurements,
        started_at_monotonic=session.created_at,
    )
    packet = workflow["claim_packet"]
    packet["stub"] = True
    return Response(
        content=json.dumps(packet, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="claim_packet.json"'},
    )


def _claim_packet_download_response(session: IntakeSession) -> Response:
    if session.sweep_manager is not None:
        packet = session.sweep_manager.get_claim_packet()
        if packet:
            cid = str(packet.get("claim_id") or session.session_id)[:8]
            return Response(
                content=json.dumps(packet, indent=2),
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="claim_packet_{cid}.json"'
                },
            )
    return _stub_claim_packet_response(session)


@app.get("/api/sessions/{session_id}/packet")
def download_session_packet(session_id: str, request: Request) -> Response:
    session = owned_session(session_id, request.cookies.get("library_owner"))
    return _claim_packet_download_response(session)


@app.get("/api/claim-packet/{session_id}")
def download_claim_packet(session_id: str, request: Request) -> Response:
    session = owned_session(session_id, request.cookies.get("library_owner"))
    return _claim_packet_download_response(session)


async def _generate_claim_packet_for_session(
    session: IntakeSession,
    *,
    run_adk: bool = False,
) -> dict[str, Any]:
    """Ensure non-book scan, validation, ADK assessment, and ClaimPacket assembly."""
    sm = _ensure_sweep_manager(session)
    frames = sm.sweep_frames or session.frames or session.frame_sampler.stored_frames
    if frames and sm.non_book_frames_scanned == 0:
        session_client = _pipeline_client(session)
        nb_res = await _call_pipeline_fn(
            scan_frames_for_non_books,
            frames,
            session.non_book_tracker,
            model_id=session.flash_model,
            client=session_client,
        )
        sm.non_book_frames_scanned = int(nb_res.get("frames_scanned", 0))

    transcript_text = "\n".join(
        f"{t.get('speaker')}: {t.get('text')}" for t in session.transcript[-30:]
    )
    packet = await run_adk_claim_workflow(
        session.book_tracker,
        session.non_book_tracker,
        session.room_measurements,
        sm.stats,
        session_id=session.session_id,
        model_id=session.workflow_model or session.flash_model,
        live_model=session.live_model,
        non_book_frames_scanned=sm.non_book_frames_scanned,
        transcript_text=transcript_text,
        run_llm=run_adk and _has_api_key(session) and bool(transcript_text),
    )
    voice_summary = generate_voice_summary(packet)
    sm._claim_packet = packet
    sm._voice_summary = voice_summary
    session.packet_ready = True
    session.last_workflow = {**(session.last_workflow or {}), "claim_packet": packet}
    _sync_session_inventory(session)
    session.revision += 1
    return {
        "status": "complete",
        "claim_id": packet["claim_id"],
        "total_books": packet["summary"]["total_books"],
        "total_non_book_items": packet["summary"]["total_non_book_items"],
        "total_value": packet["summary"]["total_claim_value_usd"],
        "validation": packet["validation"],
        "voice_summary": voice_summary,
        "packet": packet,
        "download_url": f"/api/claim-packet/{session.session_id}",
    }


async def _start_sweep_session(
    session: IntakeSession,
    *,
    mode: str | None = None,
    websocket: Any = None,
    send_fn: Any = None,
) -> dict[str, Any]:
    """Start live sweep sampling and stats tracking on a session."""
    sm = _ensure_sweep_manager(session, websocket=websocket, send_fn=send_fn)
    if mode is not None:
        normalized = sm.set_mode(mode)
        session.sweep_mode = normalized
    session.sweep_active = True
    session.frame_sampler.start()
    stats = await sm.start_sweep()
    session.revision += 1
    return stats


async def _stop_sweep_session(
    session: IntakeSession,
    *,
    websocket: Any = None,
    send_fn: Any = None,
) -> dict[str, Any]:
    """Stop sweep capture, drain frame jobs, and run post-sweep measurement and pricing."""
    sm = _ensure_sweep_manager(session, websocket=websocket, send_fn=send_fn)
    session.frame_sampler.stop()
    stats = await sm.stop_sweep()
    _sync_session_inventory(session)
    session.sweep_active = False
    session.revision += 1
    return stats


@app.websocket("/ws/live")
async def live_voice(websocket: WebSocket) -> None:
    host = websocket.headers.get("host", "")
    origin = websocket.headers.get("origin")
    scheme = "https" if websocket.url.scheme == "wss" else "http"
    if origin and not allowed_origin(origin, host, scheme):
        await websocket.close(code=1008)
        return
    try:
        session = owned_session(
            websocket.query_params.get("session_id", ""),
            websocket.cookies.get("library_owner"),
        )
    except HTTPException:
        await websocket.close(code=1008)
        return
    await _serve_live_websocket(websocket, session, ephemeral=False)


@app.websocket("/ws")
async def live_ws_alias(websocket: WebSocket) -> None:
    """Convenience WebSocket alias supporting direct `/ws` connections or `?session_id=`."""
    host = websocket.headers.get("host", "")
    origin = websocket.headers.get("origin")
    scheme = "https" if websocket.url.scheme == "wss" else "http"
    if origin and not allowed_origin(origin, host, scheme):
        await websocket.close(code=1008)
        return

    sid = websocket.query_params.get("session_id", "")
    owner = websocket.cookies.get("library_owner")
    ephemeral = False
    if sid:
        try:
            session = owned_session(sid, owner)
        except HTTPException:
            await websocket.close(code=1008)
            return
    else:
        session = IntakeSession(session_id=uuid.uuid4().hex, owner=owner or uuid.uuid4().hex)
        sessions[session.session_id] = session
        session.last_workflow = build_initial_workflow_state(
            session_id=session.session_id,
            detected_books=[],
            non_book_items=[],
            room_measurements={},
            started_at_monotonic=session.created_at,
        )
        ephemeral = True

    await _serve_live_websocket(websocket, session, ephemeral=ephemeral)


async def _serve_live_websocket(
    websocket: WebSocket,
    session: IntakeSession,
    *,
    ephemeral: bool = False,
) -> None:
    if session.live_socket is not None:
        await websocket.close(code=1008)
        return

    active_live_model = session.live_model or LIVE_MODEL_ID
    session.live_socket = websocket
    session.live_model = active_live_model
    await websocket.accept()

    from google.genai import types

    send_lock = asyncio.Lock()
    tasks: set[asyncio.Task[Any]] = set()
    tool_tasks: dict[str, asyncio.Task[Any]] = {}
    pending = {
        "Policyholder": {"id": uuid.uuid4().hex, "text": ""},
        "Agent": {"id": uuid.uuid4().hex, "text": ""},
    }

    async def send(payload: dict[str, Any]) -> None:
        if session.deleted:
            return
        async with send_lock:
            await websocket.send_json({**payload, "session_id": session.session_id})

    sweep_manager = _ensure_sweep_manager(session, websocket=websocket, send_fn=send)

    def track(task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        tasks.add(task)
        session.tasks.add(task)

        def finished(done: asyncio.Task[Any]) -> None:
            tasks.discard(done)
            session.tasks.discard(done)
            if not done.cancelled():
                error = done.exception()
                if error and not isinstance(error, WebSocketDisconnect):
                    logger.error("Background task failed: %s", type(error).__name__)

        task.add_done_callback(finished)
        return task

    async def finalize(speaker: str) -> None:
        turn = pending[speaker]
        if not turn["text"].strip():
            return
        append_turn(session, speaker, turn["text"], turn["id"])
        await send(
            {
                "type": "transcript",
                "speaker": speaker,
                "text": turn["text"],
                "id": turn["id"],
                "final": True,
            }
        )
        pending[speaker] = {"id": uuid.uuid4().hex, "text": ""}

    async def publish_tool(entry: dict[str, Any]) -> None:
        session.tool_activity = [
            item for item in session.tool_activity if item["id"] != entry["id"]
        ] + [dict(entry)]
        session.tool_activity = session.tool_activity[-30:]
        await send({"type": "tool", **entry})

    async def execute_tool(fc: Any, live_session: Any) -> None:
        started = time.monotonic()
        name = str(fc.name or "")
        args = dict(fc.args or {})
        call_id = str(fc.id or uuid.uuid4().hex)
        entry: dict[str, Any] = {
            "id": call_id,
            "name": name,
            "args": args,
            "phase": "running",
            "headline": tool_headline(name, args, None),
            "model": active_live_model,
        }
        await publish_tool(entry)
        urgent = False
        try:
            if name == "set_sweep_task":
                requested_task = normalize_sweep_mode(str(args.get("task") or "bookshelf_sweep"))
                session.sweep_mode = requested_task
                sweep_manager.set_mode(requested_task)
                session.revision += 1
                if args.get("start_sweep") and not sweep_manager.is_sweeping:
                    await _start_sweep_session(session, mode=requested_task, websocket=websocket, send_fn=send)
                await send({"type": "sweep_mode", "mode": requested_task})
                await send({"type": "state", "state": _ui_state(session)})
                if requested_task == "room_measurement":
                    result = {
                        "sweep_mode": requested_task,
                        "calibrated": session.room_calibration is not None,
                        "next_step": "Ask user to show a door frame or describe a wall anchor object with dimensions to calibrate room scale first, then pan the walls.",
                    }
                else:
                    result = {
                        "sweep_mode": requested_task,
                        "calibrated": session.calibration is not None,
                        "next_step": "Ask user to calibrate shelf scale first (card, ruler, dollar bill, or shelf brand), then pan slowly across the books.",
                    }
            elif name == "detect_books_in_frame":
                if session.sweep_mode == "room_measurement":
                    result = {
                        "skipped": True,
                        "sweep_mode": session.sweep_mode,
                        "message": "Active mode is room_measurement — spine detection is paused. Call set_sweep_task(task='bookshelf_sweep') if the user wants to scan books.",
                    }
                else:
                    if not sweep_manager.is_sweeping:
                        await _start_sweep_session(session, websocket=websocket, send_fn=send)
                    if sweep_manager.stats.frames_processed > 0 and session.book_tracker.get_count() > 0:
                        inventory = session.book_tracker.get_inventory()
                        result = {
                            "books_detected_so_far": sweep_manager.stats.books_detected,
                            "unique_books": len(inventory),
                            "total_unique_books": len(inventory),
                            "latest_books": [b.title for b in inventory[-5:]],
                            "summary": session.book_tracker.get_summary(),
                        }
                    else:
                        result = await _detect_books_in_frame(session)
            elif name == "calibrate_scale":
                raw_h = args.get("known_height_cm")
                raw_w = args.get("known_width_cm")
                result = await _calibrate_scale(
                    session,
                    method=str(args.get("method") or "credit_card"),
                    shelf_brand=args.get("shelf_brand"),
                    custom_object_description=args.get("custom_object_description"),
                    known_height_cm=float(raw_h) if raw_h is not None else None,
                    known_width_cm=float(raw_w) if raw_w is not None else None,
                    scope=args.get("scope"),
                )
                active_cal = session.calibration or session.room_calibration
                if result.get("success") and active_cal is not None:
                    if session.calibration is not None:
                        sweep_manager.calibration = session.calibration
                    if session.room_calibration is not None:
                        sweep_manager.room_calibration = session.room_calibration
                    if session.room_anchor_frames:
                        sweep_manager.room_anchor_frames = list(session.room_anchor_frames)
                    sweep_manager.stats.calibration_method = active_cal.method
                    sweep_manager.stats.calibration_confidence = active_cal.confidence
                    await send(
                        {
                            "type": "measurement_update",
                            "data": {
                                "calibration": _calibration_payload(session),
                                "room": session.room_measurements or None,
                                "books_measured": result.get("spines_measured", 0),
                            },
                        }
                    )
            elif name == "price_library":
                if sweep_manager.is_sweeping:
                    result = {
                        "deferred": True,
                        "status": "deferred_until_sweep_stops",
                        "book_count_so_far": session.book_tracker.get_count(),
                        "message": "Bookshelf sweep is still active. Finish sweeping and tap Stop Sweep first so the unique book list is consolidated and counted before pricing.",
                    }
                else:
                    result = await _price_library(session)
                    sweep_manager.pricing_result = result
                    sweep_manager.stats.books_priced = int(result.get("books_priced", 0))
                    sweep_manager.stats.books_api_priced = int(result.get("books_api_priced", 0))
                    sweep_manager.stats.books_estimated = int(result.get("books_estimated", 0))
                    sweep_manager.stats.total_value = float(result.get("books_total_value", result.get("total_value", 0.0)))
                    await send(
                        {
                            "type": "pricing_update",
                            "data": {
                                "total_value": result.get("total_value", 0.0),
                                "books_total_value": result.get("books_total_value", 0.0),
                                "currency": result.get("currency", "USD"),
                                "books_priced": result.get("books_priced", 0),
                                "books_api_priced": result.get("books_api_priced", 0),
                                "books_estimated": result.get("books_estimated", 0),
                                "avg_price": result.get("avg_price", 0.0),
                                "most_expensive": result.get("most_expensive"),
                                "least_expensive": result.get("least_expensive"),
                                "prices": result.get("prices", []),
                            },
                        }
                    )
            elif name == "measure_room":
                result = await _measure_room(
                    session,
                    user_room_size=args.get("user_room_size"),
                )
                if session.calibration is not None:
                    sweep_manager.calibration = session.calibration
                    sweep_manager.room_measurements = dict(session.room_measurements)
                    sweep_manager.stats.calibration_method = session.calibration.method
                    sweep_manager.stats.calibration_confidence = session.calibration.confidence
                    sweep_manager.stats.room_floor_area_m2 = result.get("floor_area_m2")
                    sweep_manager.stats.room_wall_area_m2 = result.get("wall_area_m2")
                    sweep_manager.stats.room_ceiling_height_m = result.get("ceiling_height_m")
                    await send(
                        {
                            "type": "measurement_update",
                            "data": {
                                "calibration": _calibration_payload(session),
                                "room": {
                                    "floor_area_m2": result.get("floor_area_m2"),
                                    "wall_area_m2": result.get("wall_area_m2"),
                                    "ceiling_height_m": result.get("ceiling_height_m"),
                                },
                                "books_measured": result.get("spines_measured", 0),
                            },
                        }
                    )
            elif name == "log_non_book_item":
                category = str(args.get("category") or "decorative").strip()
                description = str(args.get("description") or "").strip()
                location = str(args.get("location") or args.get("location_description") or "").strip()
                sub_type = str(args.get("sub_type") or "default").strip()
                raw_val = args.get("estimated_value")
                estimated_value = float(raw_val) if raw_val is not None else None
                tracked_item, added = session.non_book_tracker.add_verbal_item(
                    description=description or "Unspecified item",
                    category=category,
                    sub_type=sub_type,
                    estimated_value=estimated_value,
                    location_description=location,
                )
                _sync_session_inventory(session)
                session.revision += 1
                await send(_inventory_payload(session))
                result = {
                    "logged": added,
                    "item": tracked_item.to_dict(),
                    "non_book_count": len(session.non_book_items),
                }
            elif name == "generate_claim_packet":
                session.frame_sampler.stop()
                session.sweep_active = False
                existing_packet = sweep_manager.get_claim_packet()
                if existing_packet:
                    voice_summary = sweep_manager.get_voice_summary() or generate_voice_summary(existing_packet)
                    session.packet_ready = True
                    session.last_workflow = {**(session.last_workflow or {}), "claim_packet": existing_packet}
                    session.revision += 1
                    await send(
                        {
                            "type": "claim_packet_ready",
                            "data": {
                                "packet": existing_packet,
                                "download_url": f"/api/claim-packet/{session.session_id}",
                                "voice_summary": voice_summary,
                            },
                        }
                    )
                    result = {
                        "status": "complete",
                        "claim_id": existing_packet["claim_id"],
                        "total_books": existing_packet["summary"]["total_books"],
                        "total_non_book_items": existing_packet["summary"]["total_non_book_items"],
                        "total_value": existing_packet["summary"]["total_claim_value_usd"],
                        "validation": existing_packet["validation"],
                        "voice_summary": voice_summary,
                    }
                else:
                    gen = await _generate_claim_packet_for_session(session)
                    await send(
                        {
                            "type": "claim_packet_ready",
                            "data": {
                                "packet": gen["packet"],
                                "download_url": gen["download_url"],
                                "voice_summary": gen["voice_summary"],
                            },
                        }
                    )
                    result = {
                        "status": gen["status"],
                        "claim_id": gen["claim_id"],
                        "total_books": gen["total_books"],
                        "total_non_book_items": gen["total_non_book_items"],
                        "total_value": gen["total_value"],
                        "validation": gen["validation"],
                        "voice_summary": gen["voice_summary"],
                    }
            else:
                result = {"error": f"Unknown tool: {name}"}
        except asyncio.CancelledError:
            entry.update(phase="cancelled", headline="Cancelled")
            with contextlib.suppress(Exception):
                await publish_tool(entry)
            raise
        except Exception:
            logger.exception("Tool %s failed", name)
            result = {"error": f"{name} failed. Continue the conversation and retry if needed."}

        scheduling = scheduling_for(urgent=urgent)
        entry.update(
            phase="error" if "error" in result else "done",
            headline=result.get("error") or tool_headline(name, args, result),
            duration_ms=int((time.monotonic() - started) * 1000),
            result=result,
            scheduling=scheduling.value if scheduling else None,
        )
        await publish_tool(entry)
        await send(_inventory_payload(session))
        await send({"type": "state", "state": _ui_state(session)})
        await live_session.send_tool_response(
            function_responses=[
                types.FunctionResponse(
                    id=call_id,
                    name=name,
                    response=result,
                    scheduling=scheduling,
                )
            ]
        )

    async def launch_tool(fc: Any, live_session: Any) -> None:
        if str(fc.id) in tool_tasks:
            return
        if len(tool_tasks) >= 4:
            await live_session.send_tool_response(
                function_responses=[
                    types.FunctionResponse(
                        id=fc.id,
                        name=fc.name,
                        response={"error": "Background pipeline is busy. Wait for current tools to finish."},
                    )
                ]
            )
            return
        task = track(asyncio.create_task(execute_tool(fc, live_session)))
        tool_tasks[str(fc.id)] = task
        task.add_done_callback(lambda _done, key=str(fc.id): tool_tasks.pop(key, None))

    try:
        if not _has_api_key(session):
            await send({"type": "error", "message": "A Gemini API key is required. Open Setup & Models to enter one."})
            return

        has_user_turn = any(
            turn["speaker"] == "Policyholder" for turn in session.transcript
        )
        history = (
            [
                types.Content(
                    role="user" if turn["speaker"] == "Policyholder" else "model",
                    parts=[types.Part(text=turn["text"])],
                )
                for turn in session.transcript
                if turn["speaker"] in {"Policyholder", "Agent"}
            ]
            if has_user_turn
            else []
        )
        config = build_live_config(
            camera_enabled=session.camera_enabled,
            seed_history=bool(history),
        )

        candidate_models = [active_live_model] + [
            m for m in LIVE_MODEL_CANDIDATES if m != active_live_model
        ]
        live_ctx = None
        live_session = None
        last_connect_exc: Exception | None = None
        client_inst = _client(session)

        for candidate in candidate_models:
            try:
                ctx = client_inst.aio.live.connect(model=candidate, config=config)
                live_session = await ctx.__aenter__()
                live_ctx = ctx
                active_live_model = candidate
                session.live_model = candidate
                break
            except Exception as exc:
                last_connect_exc = exc
                logger.warning(
                    "Live connect failed for model %s (%s: %s)",
                    candidate,
                    type(exc).__name__,
                    str(exc)[:160],
                )

        if live_session is None or live_ctx is None:
            raise last_connect_exc or RuntimeError("Unable to connect to any Gemini Live model.")

        try:
            if history:
                await live_session.send_client_content(turns=history, turn_complete=True)
            await send(
                {
                    "type": "session",
                    "model": active_live_model,
                    "flash_model": session.flash_model,
                    "workflow_model": session.workflow_model,
                    "tools": TOOL_NAMES,
                }
            )
            await send({"type": "state", "state": _ui_state(session)})
            await send(_inventory_payload(session))
            await send({"type": "ready"})

            async def client_to_gemini() -> None:
                windows = {
                    "text": deque(),
                    "audio": deque(),
                    "video": deque(),
                    "video_frame": deque(),
                    "camera_state": deque(),
                    "control": deque(),
                }
                while True:
                    raw = await websocket.receive_text()
                    if len(raw) > MAX_MESSAGE_BYTES:
                        await send({"type": "error", "message": "Input exceeded size limit."})
                        continue
                    try:
                        message = json.loads(raw)
                        if not isinstance(message, dict):
                            raise ValueError("Expected a JSON object")
                        kind = message.get("type")
                        if kind == "close":
                            await finalize("Policyholder")
                            await finalize("Agent")
                            return
                        if kind not in windows:
                            raise ValueError("Unknown input type")
                        now = time.monotonic()
                        window = windows[kind]
                        period, limit = (
                            (60, 40)
                            if kind in {"text", "control"}
                            else (1, 100 if kind == "audio" else 5)
                        )
                        while window and now - window[0] >= period:
                            window.popleft()
                        if len(window) >= limit:
                            raise ValueError("Input rate limit reached; pause briefly and retry")
                        window.append(now)
                        session.updated_at = now

                        if kind == "control":
                            action = str(message.get("action") or "").strip().lower()
                            if action == "set_mode":
                                mode_val = normalize_sweep_mode(message.get("mode"))
                                session.sweep_mode = mode_val
                                sweep_manager.set_mode(mode_val)
                                session.revision += 1
                                await send({"type": "sweep_mode", "mode": mode_val})
                                await send({"type": "state", "state": _ui_state(session)})
                                await live_session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[
                                            types.Part(
                                                text=(
                                                    f"APP TASK MODE SELECTED: {mode_val}. "
                                                    "Guide calibration first for this plane, then sweep."
                                                )
                                            )
                                        ],
                                    ),
                                    turn_complete=False,
                                )
                            elif action == "start_sweep":
                                req_mode = message.get("mode")
                                await _start_sweep_session(
                                    session,
                                    mode=str(req_mode) if req_mode else None,
                                    websocket=websocket,
                                    send_fn=send,
                                )
                                await send(_inventory_payload(session))
                                await send({"type": "state", "state": _ui_state(session)})
                            elif action == "stop_sweep":
                                async def _finish_stop_sweep() -> None:
                                    await _stop_sweep_session(session, websocket=websocket, send_fn=send)
                                    await send(_inventory_payload(session))
                                    await send({"type": "state", "state": _ui_state(session)})

                                track(asyncio.create_task(_finish_stop_sweep()))
                            elif action == "download_packet":
                                pkt = sweep_manager.get_claim_packet()
                                if pkt is None:
                                    gen = await _generate_claim_packet_for_session(session)
                                    pkt = gen["packet"]
                                await send(
                                    {
                                        "type": "claim_packet_ready",
                                        "data": {
                                            "packet": pkt,
                                            "download_url": f"/api/claim-packet/{session.session_id}",
                                            "voice_summary": sweep_manager.get_voice_summary(),
                                        },
                                    }
                                )
                            else:
                                raise ValueError(f"Unknown control action: {action}")
                        elif kind == "camera_state":
                            enabled = message.get("enabled")
                            if not isinstance(enabled, bool):
                                raise ValueError("Camera state must be true or false")
                            if set_camera_mode(session, enabled):
                                await send(_inventory_payload(session))
                                await live_session.send_client_content(
                                    turns=types.Content(
                                        role="user",
                                        parts=[types.Part(text=camera_mode_instruction(enabled))],
                                    ),
                                    turn_complete=False,
                                )
                        elif kind == "text":
                            text = message.get("text", "")
                            if not isinstance(text, str) or not text.strip() or len(text) > 8000:
                                raise ValueError("Text must contain 1–8000 characters")
                            turn_id = message.get("id") or uuid.uuid4().hex
                            if not isinstance(turn_id, str) or len(turn_id) > 100:
                                raise ValueError("Invalid turn identifier")
                            if any(t.get("id") == turn_id for t in session.transcript):
                                continue
                            append_turn(session, "Policyholder", text, turn_id)
                            await send(
                                {
                                    "type": "transcript",
                                    "speaker": "Policyholder",
                                    "text": text,
                                    "id": turn_id,
                                    "final": True,
                                }
                            )
                            await live_session.send_client_content(
                                turns=types.Content(
                                    role="user", parts=[types.Part(text=text)]
                                ),
                                turn_complete=True,
                            )
                        else:
                            encoded = message.get("data")
                            if not isinstance(encoded, str):
                                raise ValueError("Missing media data")
                            data = base64.b64decode(encoded, validate=True)
                            is_video = kind in {"video", "video_frame"}
                            if not data or len(data) > (512_000 if is_video else 128_000):
                                raise ValueError("Invalid media size")
                            if is_video:
                                if not data.startswith(b"\xff\xd8\xff"):
                                    raise ValueError("Camera frames must be JPEG images")
                                if set_camera_mode(session, True):
                                    await send(_inventory_payload(session))
                                    await live_session.send_client_content(
                                        turns=types.Content(
                                            role="user",
                                            parts=[types.Part(text=camera_mode_instruction(True))],
                                        ),
                                        turn_complete=False,
                                    )
                                session.last_frame = data
                                session.last_frame_at = now
                                session.last_frame_id = uuid.uuid4().hex
                                await live_session.send_realtime_input(
                                    video=types.Blob(data=data, mime_type="image/jpeg")
                                )
                                if (
                                    (sweep_manager.is_sweeping or session.frame_sampler.is_active)
                                    and session.frame_sampler.should_capture()
                                ):
                                    frame_task = await sweep_manager.process_frame(data)
                                    track(frame_task)
                            else:
                                if len(data) % 2:
                                    raise ValueError("Audio must be PCM16")
                                await live_session.send_realtime_input(
                                    audio=types.Blob(
                                        data=data, mime_type="audio/pcm;rate=16000"
                                    )
                                )
                    except (ValueError, TypeError) as exc:
                        await send({"type": "error", "message": str(exc)})

            async def gemini_to_client() -> None:
                while True:
                    async for response in live_session.receive():
                        if response.tool_call and response.tool_call.function_calls:
                            await finalize("Policyholder")
                            for fc in response.tool_call.function_calls:
                                await launch_tool(fc, live_session)
                        if response.tool_call_cancellation:
                            for call_id in response.tool_call_cancellation.ids or []:
                                task = tool_tasks.get(str(call_id))
                                if task:
                                    task.cancel()
                        content = response.server_content
                        if not content:
                            continue
                        if content.interrupted:
                            await send({"type": "interrupted"})
                            await finalize("Agent")
                        for speaker, chunk in (
                            ("Policyholder", content.input_transcription),
                            ("Agent", content.output_transcription),
                        ):
                            if speaker == "Agent" and content.interrupted:
                                continue
                            if chunk and chunk.text:
                                if speaker == "Agent":
                                    await finalize("Policyholder")
                                if (
                                    chunk.text != pending[speaker]["text"]
                                    or speaker == "Policyholder"
                                ):
                                    pending[speaker]["text"] += chunk.text
                                await send(
                                    {
                                        "type": "transcript",
                                        "speaker": speaker,
                                        **pending[speaker],
                                        "final": False,
                                    }
                                )
                            if chunk and getattr(chunk, "finished", False):
                                await finalize(speaker)
                        if content.model_turn and not content.interrupted:
                            for part in content.model_turn.parts or []:
                                if part.inline_data and isinstance(part.inline_data.data, bytes):
                                    mime = part.inline_data.mime_type or ""
                                    if mime.startswith("audio/pcm"):
                                        await finalize("Policyholder")
                                        await send(
                                            {
                                                "type": "audio",
                                                "data": base64.b64encode(
                                                    part.inline_data.data
                                                ).decode("ascii"),
                                                "mime_type": mime,
                                            }
                                        )
                        if getattr(content, "turn_complete", False):
                            await finalize("Policyholder")
                            await finalize("Agent")
                            await send({"type": "turn_complete"})

            pair = [
                track(asyncio.create_task(client_to_gemini())),
                track(asyncio.create_task(gemini_to_client())),
            ]
            done, _ = await asyncio.wait(
                pair, timeout=20 * 60, return_when=asyncio.FIRST_COMPLETED
            )
            if not done:
                await send(
                    {
                        "type": "error",
                        "message": "The live connection reached 20 minutes. Reconnect to continue.",
                    }
                )
            for task in done:
                task.result()
        finally:
            for task in pair:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pair, return_exceptions=True)
            with contextlib.suppress(Exception):
                await live_ctx.__aexit__(None, None, None)
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Gemini Live session failed")
        with contextlib.suppress(Exception):
            await send(
                {
                    "type": "error",
                    "message": "Live connection ended. Reconnect to continue your sweep.",
                }
            )
    finally:
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*list(tasks), return_exceptions=True)
        await sweep_manager.cancel()
        for item in session.tool_activity:
            if item["phase"] == "running":
                item.update(phase="cancelled", headline="Connection ended")
        session.live_socket = None
        set_camera_mode(session, False)
        session.updated_at = time.monotonic()
        with contextlib.suppress(Exception):
            await websocket.close()
        if ephemeral:
            await discard_session(session)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/index.html")
def index_alias() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/app.js")
def javascript() -> FileResponse:
    return FileResponse(STATIC_DIR / "app.js", media_type="text/javascript")


@app.get("/styles.css")
def styles() -> FileResponse:
    return FileResponse(STATIC_DIR / "styles.css", media_type="text/css")


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
