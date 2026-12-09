# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Orchestrates the full live bookshelf sweep lifecycle and background processing."""

from __future__ import annotations

# TODO: Replace [AUTHOR_EMAIL] before submission
__author__ = "Prashant Sharma"
__author_email__ = "[AUTHOR_EMAIL]"
__submission__ = "cozmo-ai-library-claim-agent-dec-2026"

import asyncio
import contextlib
import inspect
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

from book_tracker import BookTracker
from measurement import ScaleCalibration, auto_calibrate, estimate_room_surfaces, measure_spines
from non_book_detector import NonBookTracker, scan_frames_for_non_books
from ocr_pipeline import identify_books_batch, reconcile_book_list
from pricing import price_library
from spine_detection import detect_spines

logger = logging.getLogger(__name__)


class SweepPhase(Enum):
    """Lifecycle phases for a live library inventory sweep."""

    IDLE = "idle"
    GREETING = "greeting"
    CALIBRATING = "calibrating"
    SWEEPING = "sweeping"
    PROCESSING = "processing"
    COMPLETE = "complete"
    ERROR = "error"


VALID_SWEEP_MODES = ("bookshelf_sweep", "room_measurement")


def normalize_sweep_mode(mode: str | None) -> str:
    cleaned = (mode or "").strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned in {"room", "room_measurement", "room_measurements", "room_dimensions", "measure_room"}:
        return "room_measurement"
    if cleaned in {"bookshelf", "bookshelf_sweep", "shelf", "books", "book_sweep"}:
        return "bookshelf_sweep"
    return "bookshelf_sweep"


@dataclass
class SweepStats:
    """Real-time statistics updated throughout the live sweep."""

    phase: SweepPhase = SweepPhase.IDLE
    sweep_mode: str = "bookshelf_sweep"
    frames_captured: int = 0
    frames_processed: int = 0
    books_detected: int = 0
    unique_books: int = 0
    books_priced: int = 0
    books_api_priced: int = 0
    books_estimated: int = 0
    total_value: float = 0.0
    sweep_start_time: float | None = None
    sweep_end_time: float | None = None
    calibration_method: str | None = None
    calibration_confidence: float = 0.0
    room_floor_area_m2: float | None = None
    room_wall_area_m2: float | None = None
    room_ceiling_height_m: float | None = None
    errors: list[str] = field(default_factory=list)

    @property
    def elapsed_seconds(self) -> float:
        if not self.sweep_start_time:
            return 0.0
        end = self.sweep_end_time or time.time()
        return max(0.0, end - self.sweep_start_time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "sweep_mode": self.sweep_mode,
            "frames_captured": self.frames_captured,
            "frames_processed": self.frames_processed,
            "books_detected": self.books_detected,
            "unique_books": self.unique_books,
            "books_priced": self.books_priced,
            "books_api_priced": self.books_api_priced,
            "books_estimated": self.books_estimated,
            "total_value": round(self.total_value, 2),
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "calibration_method": self.calibration_method,
            "calibration_confidence": round(self.calibration_confidence, 2),
            "room_floor_area_m2": self.room_floor_area_m2,
            "room_wall_area_m2": self.room_wall_area_m2,
            "room_ceiling_height_m": self.room_ceiling_height_m,
        }


async def _call_with_optional_model(
    fn: Any,
    *args: Any,
    model_id: str | None = None,
    client: Any = None,
    **kwargs: Any,
) -> Any:
    """Invoke pipeline functions while passing model_id/client only if accepted."""
    side_effect = getattr(fn, "side_effect", None)
    sig_target = side_effect if callable(side_effect) else fn
    sig = inspect.signature(sig_target)
    accepts_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    extra: dict[str, Any] = {}
    if model_id is not None and (accepts_varkw or "model_id" in sig.parameters):
        extra["model_id"] = model_id
    if client is not None and (accepts_varkw or "client" in sig.parameters):
        extra["client"] = client
    return await fn(*args, **kwargs, **extra)


class SweepManager:
    """Manages a live camera sweep session across detection, measurement, and pricing."""

    def __init__(
        self,
        book_tracker: BookTracker,
        websocket: Any = None,
        *,
        non_book_tracker: NonBookTracker | None = None,
        send_fn: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        on_state_sync: Callable[[], None] | None = None,
        flash_model_fn: Callable[[], str] | None = None,
        client_fn: Callable[[], Any] | None = None,
        shelf_brand_fn: Callable[[], str | None] | None = None,
        session_id: str | None = None,
        max_stored_frames: int = 180,
    ):
        self.book_tracker = book_tracker
        self.non_book_tracker = non_book_tracker or NonBookTracker()
        self.websocket = websocket
        self._send_fn = send_fn
        self._on_state_sync = on_state_sync
        self._flash_model_fn = flash_model_fn
        self._client_fn = client_fn
        self._shelf_brand_fn = shelf_brand_fn
        self._session_id = session_id
        self.max_stored_frames = max_stored_frames

        self.stats = SweepStats()
        self.sweep_mode: str = "bookshelf_sweep"
        self.calibration: ScaleCalibration | None = None
        self.room_calibration: ScaleCalibration | None = None
        self.room_anchor_frames: list[bytes] = []
        self.room_measurements: dict[str, Any] = {}
        self.pricing_result: dict[str, Any] = {}
        self.sweep_frames: list[bytes] = []
        self.shelf_frames: list[bytes] = []
        self.room_frames: list[bytes] = []
        self.calibration_frames: list[bytes] = []
        self.non_book_frames_scanned: int = 0
        self._claim_packet: dict[str, Any] | None = None
        self._voice_summary: str | None = None

        self._processing_tasks: set[asyncio.Task[Any]] = set()
        self._stats_task: asyncio.Task[Any] | None = None
        self._frame_semaphore = asyncio.Semaphore(3)
        self._sweep_active = False
        self._stopping = False
        self._frame_counter = 0
        self._shelf_dirty = False
        self._room_dirty = False
        self._shelf_post_done = False
        self._room_post_done = False

    @property
    def is_sweeping(self) -> bool:
        return self._sweep_active and self.stats.phase == SweepPhase.SWEEPING

    def attach_transport(
        self,
        *,
        websocket: Any = None,
        send_fn: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        if websocket is not None:
            self.websocket = websocket
        if send_fn is not None:
            self._send_fn = send_fn

    def _active_model(self) -> str | None:
        return self._flash_model_fn() if self._flash_model_fn else None

    def _active_client(self) -> Any:
        if not self._client_fn:
            return None
        try:
            return self._client_fn()
        except Exception:
            return None

    async def _emit(self, payload: dict[str, Any]) -> None:
        try:
            if self._send_fn is not None:
                await self._send_fn(payload)
            elif self.websocket is not None:
                await self.websocket.send_json(payload)
        except Exception:
            logger.debug("SweepManager WebSocket emit skipped (%s)", payload.get("type"))

    def _sync(self) -> None:
        if self._on_state_sync is not None:
            self._on_state_sync()

    def set_mode(self, mode: str) -> str:
        normalized = normalize_sweep_mode(mode)
        self.sweep_mode = normalized
        self.stats.sweep_mode = normalized
        self._sync()
        return normalized

    async def start_sweep(self, mode: str | None = None) -> dict[str, Any]:
        """Transition into SWEEPING and start periodic stats broadcasts."""
        if mode is not None:
            self.set_mode(mode)
        if self._sweep_active and self.stats.phase == SweepPhase.SWEEPING:
            return self.stats.to_dict()

        self.stats.phase = SweepPhase.SWEEPING
        self.stats.sweep_start_time = time.time()
        self.stats.sweep_end_time = None
        self._sweep_active = True
        self._stopping = False

        if self._stats_task is None or self._stats_task.done():
            self._stats_task = asyncio.create_task(self._broadcast_stats_loop())

        await self._send_stats()
        return self.stats.to_dict()

    async def stop_sweep(self) -> dict[str, Any]:
        """Stop capturing frames, drain in-flight detection, and run measurement + pricing."""
        if self._stopping:
            return self.stats.to_dict()

        self._stopping = True
        self._sweep_active = False
        self.stats.sweep_end_time = time.time()

        if self._stats_task and not self._stats_task.done():
            self._stats_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stats_task
        self._stats_task = None

        self.stats.phase = SweepPhase.PROCESSING
        await self._send_stats()

        pending = list(self._processing_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

        await self._run_post_sweep()

        if self.stats.phase != SweepPhase.ERROR:
            self.stats.phase = SweepPhase.COMPLETE
        self._stopping = False
        self._sync()
        await self._send_stats()
        await self._send_sweep_complete()
        return self.stats.to_dict()

    async def cancel(self) -> None:
        """Cancel background stats and frame tasks cleanly on teardown."""
        self._sweep_active = False
        if self._stats_task and not self._stats_task.done():
            self._stats_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stats_task
        self._stats_task = None
        for task in list(self._processing_tasks):
            if not task.done():
                task.cancel()
        if self._processing_tasks:
            await asyncio.gather(*self._processing_tasks, return_exceptions=True)

    async def process_frame(self, frame_bytes: bytes) -> asyncio.Task[None]:
        """Queue a single captured camera frame for mode-specific background processing."""
        self.stats.frames_captured += 1
        self._frame_counter += 1
        frame_index = self._frame_counter
        mode = self.sweep_mode
        if mode == "room_measurement":
            self._room_dirty = True
            if len(self.room_frames) >= self.max_stored_frames:
                self.room_frames.pop(0)
            self.room_frames.append(frame_bytes)
        else:
            self._shelf_dirty = True
            if len(self.shelf_frames) >= self.max_stored_frames:
                self.shelf_frames.pop(0)
            self.shelf_frames.append(frame_bytes)
            if len(self.sweep_frames) >= self.max_stored_frames:
                self.sweep_frames.pop(0)
            self.sweep_frames.append(frame_bytes)

        task = asyncio.create_task(self._process_single_frame(frame_bytes, frame_index, mode=mode))
        self._processing_tasks.add(task)
        task.add_done_callback(self._processing_tasks.discard)
        return task

    async def _process_single_frame(
        self, frame_bytes: bytes, frame_index: int, *, mode: str = "bookshelf_sweep"
    ) -> None:
        if mode == "room_measurement":
            self.stats.frames_processed += 1
            self._sync()
            return

        async with self._frame_semaphore:
            try:
                model_id = self._active_model()
                client = self._active_client()

                spines = await _call_with_optional_model(
                    detect_spines,
                    frame_bytes,
                    frame_index=frame_index,
                    model_id=model_id,
                    client=client,
                )
                if not spines:
                    self.stats.frames_processed += 1
                    return

                self.stats.books_detected += len(spines)

                identifications = await _call_with_optional_model(
                    identify_books_batch,
                    [spine.raw_text for spine in spines],
                    model_id=model_id,
                    client=client,
                )

                prev_count = self.book_tracker.get_count()
                new_titles: list[str] = []
                for spine, ident in zip(spines, identifications):
                    if ident and ident.title:
                        tracked, is_new = self.book_tracker.add_detection(spine, ident)
                        if is_new:
                            new_titles.append(tracked.title)

                if self.calibration is not None:
                    self._measure_inventory_with_calibration(self.calibration)

                new_count = self.book_tracker.get_count()
                self.stats.unique_books = new_count
                self.stats.frames_processed += 1
                self._sync()

                if new_count > prev_count:
                    await self._send_inventory_update(new_titles=new_titles)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Frame processing error on frame %d", frame_index)
                self.stats.frames_processed += 1
                self.stats.errors.append(str(exc))

    def _measure_inventory_with_calibration(self, calibration: ScaleCalibration) -> int:
        inventory = self.book_tracker.get_inventory()
        if not inventory:
            return 0
        measurements = measure_spines(inventory, calibration)
        for m in measurements:
            self.book_tracker.update_measurements(
                m.book_id, m.height_cm, m.width_cm, m.confidence
            )
        return len(measurements)

    async def _run_post_sweep(self) -> None:
        """Run scale calibration, spine cm measurement, room estimation, and library pricing."""
        model_id = self._active_model()
        client = self._active_client()
        shelf_brand = self._shelf_brand_fn() if self._shelf_brand_fn else None

        try:
            has_shelf_frames = bool(self.shelf_frames or self.sweep_frames)
            has_books = bool(self.book_tracker.get_inventory())
            run_shelf_calc = self._shelf_dirty or (
                not self._shelf_post_done and (has_shelf_frames or has_books)
            )
            run_room_calc = self._room_dirty or (
                not self._room_post_done
                and not self.room_measurements
                and (bool(self.room_frames or self.room_anchor_frames) or has_shelf_frames)
            )

            shelf_recent = (self.shelf_frames or self.sweep_frames)[-10:]
            books_measured = 0
            if run_shelf_calc:
                # Consolidate & deduplicate collected candidate books BEFORE counting and pricing
                raw_inventory = self.book_tracker.get_inventory()
                if len(raw_inventory) >= 2:
                    try:
                        groups = await _call_with_optional_model(
                            reconcile_book_list,
                            raw_inventory,
                            model_id=model_id,
                            client=client,
                        )
                        if groups:
                            merged_away = self.book_tracker.apply_reconciliation(groups)
                            if merged_away > 0:
                                self.stats.unique_books = self.book_tracker.get_count()
                                self._sync()
                                await self._send_inventory_update()
                    except Exception as exc:
                        logger.warning("Book list reconciliation error skipped: %s", exc)

                if self.calibration is None and shelf_recent:
                    self.calibration = await _call_with_optional_model(
                        auto_calibrate,
                        shelf_recent,
                        shelf_brand=shelf_brand,
                        model_id=model_id,
                        client=client,
                    )

                if self.calibration is not None:
                    self.stats.calibration_method = self.calibration.method
                    self.stats.calibration_confidence = self.calibration.confidence
                    books_measured = self._measure_inventory_with_calibration(self.calibration)
            elif self.calibration is not None and has_books:
                books_measured = sum(
                    1 for b in self.book_tracker.get_inventory() if b.spine_height_cm is not None
                )

            room_recent = (self.room_frames or self.shelf_frames or self.sweep_frames)[-10:]
            if run_room_calc:
                if self.room_calibration is None and self.room_frames:
                    self.room_calibration = await _call_with_optional_model(
                        auto_calibrate,
                        self.room_frames[-10:],
                        shelf_brand=None,
                        model_id=model_id,
                        client=client,
                    )

                room_cal = self.room_calibration or self.calibration
                if room_cal is not None:
                    anchor_list = self.room_anchor_frames[-3:]
                    room_frames = anchor_list + [
                        frame for frame in room_recent if frame not in anchor_list
                    ]
                    room_est = await _call_with_optional_model(
                        estimate_room_surfaces,
                        room_frames[-10:],
                        room_cal,
                        model_id=model_id,
                        client=client,
                    )
                    self.room_measurements = {
                        "floor_area_m2": room_est.floor_area_m2,
                        "wall_area_m2": room_est.wall_area_m2,
                        "room_width_m": room_est.room_width_m,
                        "room_depth_m": room_est.room_depth_m,
                        "ceiling_height_m": room_est.ceiling_height_m,
                        "wall_count": room_est.wall_count,
                        "calibration_method": room_est.calibration_method,
                        "confidence": room_est.confidence,
                    }
                    self.stats.room_floor_area_m2 = room_est.floor_area_m2
                    self.stats.room_wall_area_m2 = room_est.wall_area_m2
                    self.stats.room_ceiling_height_m = room_est.ceiling_height_m
                    reported_cal = self.calibration or room_cal

                    await self._emit(
                        {
                            "type": "measurement_update",
                            "data": {
                                "calibration": {
                                    "method": reported_cal.method,
                                    "pixels_per_cm": reported_cal.pixels_per_cm,
                                    "confidence": reported_cal.confidence,
                                    "reference_description": reported_cal.reference_description,
                                },
                                "room": self.room_measurements,
                                "books_measured": books_measured,
                            },
                        }
                    )
                self._room_dirty = False
                self._room_post_done = True

            inventory = self.book_tracker.get_inventory()
            self.stats.unique_books = len(inventory)

            if run_shelf_calc:
                books_for_pricing = [
                    {
                        "book_id": book.book_id,
                        "title": book.title,
                        "author": book.author,
                        "isbn": book.isbn,
                        "spine_height_cm": book.spine_height_cm,
                        "spine_width_cm": book.spine_width_cm,
                    }
                    for book in inventory
                ]

                if books_for_pricing:
                    pricing_result = await price_library(books_for_pricing)
                    self.pricing_result = pricing_result
                    self.stats.books_priced = int(pricing_result.get("books_priced", 0))
                    self.stats.books_api_priced = int(pricing_result.get("books_api_priced", 0))
                    self.stats.books_estimated = int(pricing_result.get("books_estimated", 0))
                    self.stats.total_value = float(pricing_result.get("total_value", 0.0))

                    for price_info in pricing_result.get("prices", []):
                        target_id = price_info.get("book_id")
                        if target_id:
                            self.book_tracker.update_price(
                                book_id=str(target_id),
                                price=float(price_info.get("price") or 0.0),
                                currency=str(price_info.get("currency") or "USD"),
                                source=str(price_info.get("source") or "estimated"),
                                source_url=str(price_info.get("source_url") or ""),
                                isbn=price_info.get("isbn"),
                                retrieved_at=str(price_info.get("retrieved_at") or ""),
                                confidence=float(price_info.get("confidence") or 0.0),
                            )

                    await self._send_pricing_update(pricing_result)

                # Scan sampled shelf frames ONLY (never room-measurement wall frames)
                shelf_scan_frames = self.shelf_frames or self.sweep_frames
                if shelf_scan_frames:
                    try:
                        nb_res = await _call_with_optional_model(
                            scan_frames_for_non_books,
                            shelf_scan_frames,
                            self.non_book_tracker,
                            model_id=model_id,
                            client=client,
                        )
                        self.non_book_frames_scanned = int(nb_res.get("frames_scanned", 0))
                        logger.info("Non-book post-sweep scan: %s", nb_res)
                    except Exception as exc:
                        logger.warning("Non-book post-sweep scan skipped due to error: %s", exc)
                        self.stats.errors.append(f"Non-book scan: {exc}")

                self._shelf_dirty = False
                self._shelf_post_done = True

            # Validate & assemble claim packet
            from claim_packet import generate_claim_packet, generate_voice_summary, validate_inventory

            issues = validate_inventory(
                self.book_tracker,
                self.non_book_tracker,
                self.room_measurements,
                self.stats,
            )
            self._claim_packet = generate_claim_packet(
                book_tracker=self.book_tracker,
                non_book_tracker=self.non_book_tracker,
                room_measurements=self.room_measurements,
                sweep_stats=self.stats,
                validation_issues=issues,
                session_id=self._session_id,
                flash_model=model_id,
                non_book_frames_scanned=self.non_book_frames_scanned,
            )
            self._voice_summary = generate_voice_summary(self._claim_packet)
            self._sync()
            await self._emit(
                {
                    "type": "claim_packet_ready",
                    "data": {
                        "packet": self._claim_packet,
                        "download_url": (
                            f"/api/claim-packet/{self._session_id}"
                            if self._session_id
                            else ""
                        ),
                        "voice_summary": self._voice_summary,
                    },
                }
            )
        except Exception as exc:
            logger.exception("Post-sweep processing error")
            self.stats.errors.append(f"Post-sweep: {exc}")

    async def _send_stats(self) -> None:
        await self._emit({"type": "sweep_stats", "data": self.stats.to_dict()})

    async def _send_inventory_update(self, *, new_titles: list[str] | None = None) -> None:
        inventory = self.book_tracker.get_inventory()
        books_dicts = self.book_tracker.to_session_dicts()
        await self._emit(
            {
                "type": "inventory_update",
                "book_count": len(inventory),
                "total_value": round(self.stats.total_value, 2),
                "books": books_dicts,
                "new_titles": new_titles or [],
                "sweep_active": self._sweep_active,
                "data": {
                    "books": [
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
                        for b in inventory
                    ],
                    "total_unique": len(inventory),
                    "total_count": len(inventory),
                    "total_value": round(self.stats.total_value, 2),
                    "new_titles": new_titles or [],
                },
            }
        )

    async def _send_pricing_update(self, pricing_result: dict[str, Any]) -> None:
        await self._emit({"type": "pricing_update", "data": pricing_result})

    def get_claim_packet(self) -> dict[str, Any] | None:
        return self._claim_packet

    def get_voice_summary(self) -> str | None:
        return self._voice_summary

    async def _send_sweep_complete(self) -> None:
        inventory = self.book_tracker.get_inventory()
        priced = [b for b in inventory if b.replacement_value is not None]
        most_expensive = None
        if priced:
            top = max(priced, key=lambda b: float(b.replacement_value or 0.0))
            most_expensive = {
                "title": top.title,
                "price": top.replacement_value,
                "source": top.price_source,
            }
        packet = self._claim_packet or {}
        packet_summary = packet.get("summary") or {}
        packet_validation = packet.get("validation") or {}
        total_claim_val = float(
            packet_summary.get("total_claim_value_usd", self.stats.total_value)
        )
        await self._emit(
            {
                "type": "sweep_complete",
                "data": {
                    "claim_id": packet.get("claim_id"),
                    "total_books": packet_summary.get("total_books", len(inventory)),
                    "books_priced": self.stats.books_priced,
                    "books_api_priced": self.stats.books_api_priced,
                    "books_estimated": self.stats.books_estimated,
                    "total_book_value_usd": packet_summary.get(
                        "total_book_value_usd", round(self.stats.total_value, 2)
                    ),
                    "total_non_book_items": packet_summary.get(
                        "total_non_book_items", len(self.non_book_tracker.get_items())
                    ),
                    "total_non_book_value_usd": packet_summary.get(
                        "total_non_book_value_usd",
                        self.non_book_tracker.get_total_value(),
                    ),
                    "total_value": round(total_claim_val, 2),
                    "floor_area_m2": packet_summary.get(
                        "floor_area_m2", self.stats.room_floor_area_m2
                    ),
                    "wall_area_m2": packet_summary.get(
                        "wall_area_m2", self.stats.room_wall_area_m2
                    ),
                    "elapsed_seconds": round(self.stats.elapsed_seconds, 1),
                    "most_expensive": most_expensive,
                    "voice_summary": self._voice_summary,
                    "validation_errors": packet_validation.get("errors", 0),
                    "validation_warnings": packet_validation.get("warnings", 0),
                    "packet_ready": self._claim_packet is not None,
                    "download_url": (
                        f"/api/claim-packet/{self._session_id}"
                        if self._session_id
                        else ""
                    ),
                    "stats": self.stats.to_dict(),
                },
            }
        )

    async def _broadcast_stats_loop(self) -> None:
        try:
            while self._sweep_active:
                await asyncio.sleep(2.0)
                if self._sweep_active:
                    await self._send_stats()
        except asyncio.CancelledError:
            pass


__all__ = [
    "SweepManager",
    "SweepPhase",
    "SweepStats",
    "VALID_SWEEP_MODES",
    "normalize_sweep_mode",
]
