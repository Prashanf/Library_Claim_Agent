# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""ADK SequentialAgent workflow for Library Contents Claim inventory and validation."""

from __future__ import annotations

import inspect
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncGenerator, Callable

from google.adk.agents import BaseAgent, LlmAgent, SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types as genai_types
from pydantic import BaseModel, ConfigDict
from typing_extensions import override

try:
    from .schemas import (
        BookItem,
        ClaimPacket,
        ExtractedInventory,
        InventoryValidationResult,
        MeasurementValidationResult,
        NonBookItem,
        PriceValidationResult,
        RoomMeasurement,
    )
except ImportError:
    from schemas import (
        BookItem,
        ClaimPacket,
        ExtractedInventory,
        InventoryValidationResult,
        MeasurementValidationResult,
        NonBookItem,
        PriceValidationResult,
        RoomMeasurement,
    )


MODEL = "gemini-3.8-flash"
APP_NAME = "library_claim_agent"

FLOOR_AREA_MIN_M2 = 5.0
FLOOR_AREA_MAX_M2 = 200.0
WALL_AREA_MIN_M2 = 10.0
WALL_AREA_MAX_M2 = 500.0


async def _await_if_needed(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return value
    return value


def _content(text: str) -> genai_types.Content:
    return genai_types.Content(role="model", parts=[genai_types.Part(text=text)])


def _state_event(author: str, text: str, updates: dict[str, Any]) -> Event:
    return Event(
        author=author,
        content=_content(text),
        actions=EventActions(state_delta=updates),
    )


class FunctionNode(BaseAgent):
    """Deterministic workflow node that reads and writes ADK session state."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    handler: Callable[[InvocationContext], dict[str, Any]]
    output_key: str
    summary: str

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        result = self.handler(ctx)
        ctx.session.state[self.output_key] = result
        yield _state_event(self.name, self.summary, {self.output_key: result})


class FinalPacketNode(FunctionNode):
    """Function node that assembles and serializes the final ClaimPacket JSON."""

    @override
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        result = self.handler(ctx)
        packet_json = json.dumps(result, indent=2)
        updates = {
            self.output_key: result,
            "claim_packet_json": packet_json,
        }
        ctx.session.state.update(updates)
        yield _state_event(self.name, packet_json, updates)


def _merge_extracted_and_session(state: dict[str, Any]) -> dict[str, Any]:
    """Combine LLM-extracted inventory with pre-detected session books, items, and room data."""
    raw = _plain(state.get("extracted_inventory")) or {}
    if not isinstance(raw, dict):
        raw = {}

    session_books = list(state.get("session_books") or [])
    extracted_books = list(raw.get("books") or [])
    books_by_key: dict[str, dict[str, Any]] = {}

    for book in session_books + extracted_books:
        if not isinstance(book, dict):
            continue
        title = str(book.get("title") or "").strip()
        key = title.casefold() if title else f"__untitled_{len(books_by_key)}"
        existing = books_by_key.get(key)
        if existing is None:
            books_by_key[key] = dict(book)
        else:
            for field_name, field_val in book.items():
                if existing.get(field_name) is None and field_val is not None:
                    existing[field_name] = field_val

    session_non_books = list(state.get("session_non_book_items") or [])
    extracted_non_books = list(raw.get("non_book_items") or [])
    non_books_by_key: dict[str, dict[str, Any]] = {}
    for item in session_non_books + extracted_non_books:
        if not isinstance(item, dict):
            continue
        cat = str(item.get("category") or "other").strip()
        desc = str(item.get("description") or "").strip()
        key = f"{cat.casefold()}::{desc.casefold()}"
        if key not in non_books_by_key:
            non_books_by_key[key] = dict(item)

    room_data = dict(state.get("session_room_measurements") or {})
    extracted_room = raw.get("room") if isinstance(raw.get("room"), dict) else {}
    for k, v in extracted_room.items():
        if room_data.get(k) is None and v is not None:
            room_data[k] = v

    return {
        "policyholder_id": raw.get("policyholder_id") or state.get("policyholder_id"),
        "books": list(books_by_key.values()),
        "non_book_items": list(non_books_by_key.values()),
        "room": room_data,
    }


def validate_inventory_data(inventory: dict[str, Any]) -> dict[str, Any]:
    """Check that all detected books have titles and record missing-ISBN warnings."""
    books = inventory.get("books") or []
    flagged_missing_titles: list[int] = []
    flagged_missing_isbns: list[str] = []
    warnings: list[str] = []
    valid_books = 0

    for idx, book in enumerate(books):
        title = str((book or {}).get("title") or "").strip()
        if not title:
            flagged_missing_titles.append(idx)
            warnings.append(f"Book at index {idx} is missing a title.")
            continue
        valid_books += 1
        if not str((book or {}).get("isbn") or "").strip():
            flagged_missing_isbns.append(title)

    if flagged_missing_isbns:
        warnings.append(f"{len(flagged_missing_isbns)} book(s) missing ISBN.")

    result = InventoryValidationResult(
        valid=len(flagged_missing_titles) == 0,
        total_books=len(books),
        valid_books=valid_books,
        flagged_missing_titles=flagged_missing_titles,
        flagged_missing_isbns=flagged_missing_isbns,
        warnings=warnings,
    )
    return result.model_dump()


def validate_prices_data(inventory: dict[str, Any]) -> dict[str, Any]:
    """Ensure every priced book includes a retrievable price_source_url."""
    books = inventory.get("books") or []
    non_book_items = inventory.get("non_book_items") or []
    priced_books = 0
    unpriced_books = 0
    flagged_missing_sources: list[str] = []
    warnings: list[str] = []
    total_books_value = 0.0
    total_non_book_value = 0.0

    for idx, book in enumerate(books):
        title = str((book or {}).get("title") or f"Book #{idx + 1}").strip()
        value = (book or {}).get("replacement_value")
        if value is not None:
            priced_books += 1
            total_books_value += float(value)
            source_url = str((book or {}).get("price_source_url") or "").strip()
            if not source_url:
                flagged_missing_sources.append(title)
                warnings.append(f"Book '{title}' has replacement_value without price_source_url.")
        else:
            unpriced_books += 1

    for item in non_book_items:
        est = (item or {}).get("estimated_value")
        if est is not None:
            total_non_book_value += float(est)

    total_value = round(total_books_value + total_non_book_value, 2)
    result = PriceValidationResult(
        valid=len(flagged_missing_sources) == 0,
        priced_books=priced_books,
        unpriced_books=unpriced_books,
        flagged_missing_sources=flagged_missing_sources,
        total_books_value=round(total_books_value, 2),
        total_non_book_value=round(total_non_book_value, 2),
        total_replacement_value=total_value,
        warnings=warnings,
    )
    return result.model_dump()


def validate_measurements_data(room: dict[str, Any] | None) -> dict[str, Any]:
    """Sanity-check floor area (5-200 m2) and wall area (10-500 m2), flagging outliers."""
    room = room or {}
    floor_area = room.get("floor_area_m2")
    wall_area = room.get("wall_area_m2")
    outliers: list[str] = []
    warnings: list[str] = []

    if floor_area is None:
        warnings.append("Floor area has not been measured yet.")
    else:
        floor_val = float(floor_area)
        if not (FLOOR_AREA_MIN_M2 <= floor_val <= FLOOR_AREA_MAX_M2):
            outliers.append(
                f"floor_area_m2={floor_val} is outside expected range ({FLOOR_AREA_MIN_M2}-{FLOOR_AREA_MAX_M2} m2)"
            )

    if wall_area is None:
        warnings.append("Wall area has not been measured yet.")
    else:
        wall_val = float(wall_area)
        if not (WALL_AREA_MIN_M2 <= wall_val <= WALL_AREA_MAX_M2):
            outliers.append(
                f"wall_area_m2={wall_val} is outside expected range ({WALL_AREA_MIN_M2}-{WALL_AREA_MAX_M2} m2)"
            )

    result = MeasurementValidationResult(
        valid=len(outliers) == 0,
        floor_area_m2=floor_area,
        wall_area_m2=wall_area,
        outliers=outliers,
        warnings=warnings + outliers,
    )
    return result.model_dump()


def assemble_claim_packet(
    *,
    session_id: str,
    inventory: dict[str, Any],
    price_validation: dict[str, Any],
    started_at_monotonic: float | None = None,
) -> dict[str, Any]:
    """Build and validate a ClaimPacket dict ready for JSON serialization."""
    books = [
        BookItem.model_validate(b)
        for b in (inventory.get("books") or [])
        if str((b or {}).get("title") or "").strip()
    ]
    non_book_items = [
        NonBookItem.model_validate(item)
        for item in (inventory.get("non_book_items") or [])
        if str((item or {}).get("description") or "").strip()
    ]
    room = RoomMeasurement.model_validate(inventory.get("room") or {})
    elapsed = (
        round(max(0.0, time.monotonic() - started_at_monotonic), 2)
        if started_at_monotonic is not None
        else 0.0
    )
    packet = ClaimPacket(
        policyholder_id=inventory.get("policyholder_id"),
        session_id=session_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        books=books,
        non_book_items=non_book_items,
        room=room,
        total_replacement_value=float(price_validation.get("total_replacement_value", 0.0)),
        processing_time_seconds=elapsed,
    )
    return packet.model_dump()


def _validate_inventory_handler(ctx: InvocationContext) -> dict[str, Any]:
    merged = _merge_extracted_and_session(ctx.session.state)
    ctx.session.state["merged_inventory"] = merged
    return validate_inventory_data(merged)


def _price_validation_handler(ctx: InvocationContext) -> dict[str, Any]:
    merged = ctx.session.state.get("merged_inventory") or _merge_extracted_and_session(ctx.session.state)
    return validate_prices_data(merged)


def _measurement_validation_handler(ctx: InvocationContext) -> dict[str, Any]:
    merged = ctx.session.state.get("merged_inventory") or _merge_extracted_and_session(ctx.session.state)
    return validate_measurements_data(merged.get("room"))


def _final_packet_handler(ctx: InvocationContext) -> dict[str, Any]:
    merged = ctx.session.state.get("merged_inventory") or _merge_extracted_and_session(ctx.session.state)
    price_validation = ctx.session.state.get("price_validation") or validate_prices_data(merged)
    return assemble_claim_packet(
        session_id=str(ctx.session.state.get("claim_session_id") or ctx.session.id),
        inventory=merged,
        price_validation=price_validation,
        started_at_monotonic=ctx.session.state.get("started_at_monotonic"),
    )


def create_inventory_agent(model_id: str = MODEL) -> LlmAgent:
    return LlmAgent(
        name="InventoryAgent",
        model=model_id,
        description="Extracts structured book and non-book item data from the transcript and detected items.",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        instruction=(
            "Extract structured book and item data from the transcript and detected items. "
            "Preserve all detected titles, authors, ISBNs, dimensions, prices, source URLs, "
            "and non-book items accurately without inventing prices or URLs."
        ),
        output_schema=ExtractedInventory,
        output_key="extracted_inventory",
    )


def create_workflow(model_id: str = MODEL) -> SequentialAgent:
    return SequentialAgent(
        name="library_claim_agent",
        description="Sequential validation and packet assembly workflow for home library insurance claims.",
        sub_agents=[
            create_inventory_agent(model_id=model_id),
            FunctionNode(
                name="ValidateInventory",
                description="Checks that all detected books have titles and flags missing titles or ISBNs.",
                handler=_validate_inventory_handler,
                output_key="inventory_validation",
                summary="Validated book inventory titles and metadata.",
            ),
            FunctionNode(
                name="PriceValidation",
                description="Checks that every priced book has a retrievable source URL and totals replacement values.",
                handler=_price_validation_handler,
                output_key="price_validation",
                summary="Validated book price source URLs and totals.",
            ),
            FunctionNode(
                name="MeasurementValidation",
                description="Sanity-checks room floor area (5-200 m2) and wall area (10-500 m2).",
                handler=_measurement_validation_handler,
                output_key="measurement_validation",
                summary="Validated room surface measurements.",
            ),
            FinalPacketNode(
                name="FinalClaimPacket",
                description="Assembles ClaimPacket from validated data and serializes it to JSON.",
                handler=_final_packet_handler,
                output_key="claim_packet",
                summary="Assembled final ClaimPacket JSON.",
            ),
        ],
    )


root_agent = create_workflow()


def build_initial_workflow_state(
    *,
    session_id: str = "",
    detected_books: list[dict[str, Any]] | None = None,
    non_book_items: list[dict[str, Any]] | None = None,
    room_measurements: dict[str, Any] | None = None,
    started_at_monotonic: float | None = None,
) -> dict[str, Any]:
    """Compute deterministic validation and ClaimPacket state without calling an LLM."""
    inventory = {
        "policyholder_id": None,
        "books": list(detected_books or []),
        "non_book_items": list(non_book_items or []),
        "room": dict(room_measurements or {}),
    }
    inv_validation = validate_inventory_data(inventory)
    price_validation = validate_prices_data(inventory)
    meas_validation = validate_measurements_data(inventory["room"])
    packet = assemble_claim_packet(
        session_id=session_id or uuid.uuid4().hex,
        inventory=inventory,
        price_validation=price_validation,
        started_at_monotonic=started_at_monotonic,
    )
    return {
        "inventory_validation": inv_validation,
        "price_validation": price_validation,
        "measurement_validation": meas_validation,
        "claim_packet": packet,
        "claim_packet_json": json.dumps(packet, indent=2),
    }


async def run_claim_workflow(
    transcript_text: str,
    *,
    session_id: str | None = None,
    user_id: str = "live-ui",
    model_id: str | None = None,
    detected_books: list[dict[str, Any]] | None = None,
    non_book_items: list[dict[str, Any]] | None = None,
    room_measurements: dict[str, Any] | None = None,
    started_at_monotonic: float | None = None,
) -> dict[str, Any]:
    """Run the ADK library claim sequential workflow for the current session snapshot."""
    claim_sid = session_id or uuid.uuid4().hex
    transcript = str(transcript_text or "").strip()
    if not transcript:
        return build_initial_workflow_state(
            session_id=claim_sid,
            detected_books=detected_books,
            non_book_items=non_book_items,
            room_measurements=room_measurements,
            started_at_monotonic=started_at_monotonic,
        )

    adk_session_id = f"library-{claim_sid}"
    session_service = InMemorySessionService()
    await _await_if_needed(
        session_service.create_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=adk_session_id,
            state={
                "claim_session_id": claim_sid,
                "session_books": detected_books or [],
                "session_non_book_items": non_book_items or [],
                "session_room_measurements": room_measurements or {},
                "started_at_monotonic": started_at_monotonic,
            },
        )
    )
    active_agent = create_workflow(model_id=model_id) if model_id and model_id != MODEL else root_agent
    runner = Runner(
        app_name=APP_NAME,
        agent=active_agent,
        session_service=session_service,
    )
    context_payload = {
        "detected_books": detected_books or [],
        "non_book_items": non_book_items or [],
        "room_measurements": room_measurements or {},
    }
    message = genai_types.Content(
        role="user",
        parts=[
            genai_types.Part(
                text=(
                    "Use this conversation transcript and pre-detected session inventory "
                    "to extract structured book and non-book items.\n\n"
                    f"Session snapshot:\n{json.dumps(context_payload, indent=2)}\n\n"
                    f"Transcript:\n{transcript}"
                )
            )
        ],
    )

    event_count = 0
    async for _event in runner.run_async(
        user_id=user_id,
        session_id=adk_session_id,
        new_message=message,
    ):
        event_count += 1
    if event_count == 0:
        raise RuntimeError("ADK workflow completed without emitting any events.")

    session = await _await_if_needed(
        session_service.get_session(
            app_name=APP_NAME,
            user_id=user_id,
            session_id=adk_session_id,
        )
    )
    state = session.state
    packet = ClaimPacket.model_validate(_plain(state.get("claim_packet")))
    return {
        "inventory_validation": state.get("inventory_validation", {}),
        "price_validation": state.get("price_validation", {}),
        "measurement_validation": state.get("measurement_validation", {}),
        "claim_packet": packet.model_dump(),
        "claim_packet_json": state.get("claim_packet_json") or json.dumps(packet.model_dump(), indent=2),
    }


__all__ = [
    "APP_NAME",
    "MODEL",
    "assemble_claim_packet",
    "build_initial_workflow_state",
    "create_workflow",
    "root_agent",
    "run_adk_claim_workflow",
    "run_claim_workflow",
    "validate_inventory_data",
    "validate_measurements_data",
    "validate_prices_data",
]


async def run_adk_claim_workflow(
    book_tracker: Any,
    non_book_tracker: Any,
    room_measurements: dict[str, Any] | None,
    sweep_stats: Any,
    *,
    session_id: str | None = None,
    model_id: str | None = None,
    live_model: str | None = None,
    non_book_frames_scanned: int | None = None,
    transcript_text: str = "",
    run_llm: bool = False,
) -> dict[str, Any]:
    """Run ADK validation workflow (optional quality check) and assemble final ClaimPacket."""
    from claim_packet import generate_claim_packet, validate_inventory

    room_dict = dict(room_measurements or {})
    issues = validate_inventory(book_tracker, non_book_tracker, room_dict, sweep_stats)
    error_messages = [i.message for i in issues if i.severity in ("error", "warning")]
    has_errors = any(i.severity == "error" for i in issues)

    assessment: dict[str, Any] = {
        "approved": not has_errors,
        "quality_score": 0.4 if has_errors else (0.75 if error_messages else 0.95),
        "issues": error_messages,
        "mode": "deterministic",
    }

    if run_llm:
        try:
            detected_books = book_tracker.to_session_dicts()
            non_book_items = non_book_tracker.to_session_dicts()
            summary_prompt = json.dumps(
                {
                    "total_books": len(detected_books),
                    "books_sample": detected_books[:20],
                    "non_book_items": non_book_items[:20],
                    "room": room_dict,
                    "stats": sweep_stats.to_dict(),
                },
                indent=2,
            )
            wf_result = await run_claim_workflow(
                transcript_text or f"Verify finalized library sweep summary:\n{summary_prompt}",
                session_id=session_id,
                model_id=model_id,
                detected_books=detected_books,
                non_book_items=non_book_items,
                room_measurements=room_dict,
            )
            inv_v = wf_result.get("inventory_validation") or {}
            price_v = wf_result.get("price_validation") or {}
            meas_v = wf_result.get("measurement_validation") or {}
            adk_warnings = (
                list(inv_v.get("warnings") or [])
                + list(price_v.get("warnings") or [])
                + list(meas_v.get("warnings") or [])
            )
            adk_valid = bool(
                inv_v.get("valid", True)
                and price_v.get("valid", True)
                and meas_v.get("valid", True)
            )
            assessment = {
                "approved": (not has_errors) and adk_valid,
                "quality_score": 0.85 if (not has_errors and adk_valid) else 0.6,
                "issues": list(dict.fromkeys(error_messages + adk_warnings)),
                "mode": "adk_sequential",
            }
        except Exception as exc:
            assessment["adk_fallback_reason"] = str(exc)

    packet = generate_claim_packet(
        book_tracker=book_tracker,
        non_book_tracker=non_book_tracker,
        room_measurements=room_dict,
        sweep_stats=sweep_stats,
        validation_issues=issues,
        session_id=session_id,
        live_model=live_model,
        flash_model=model_id,
        non_book_frames_scanned=non_book_frames_scanned,
    )
    packet["metadata"]["workflow_assessment"] = assessment
    return packet
