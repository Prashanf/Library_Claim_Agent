# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Gemini 3.8 Live configuration and non-blocking tool contracts for Library Contents Claim Agent."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from google.genai import types

LIVE_MODEL_ID = os.getenv("LIBRARY_GEMINI_LIVE_MODEL", "gemini-3.8-live")
VOICE_NAME = os.getenv("LIBRARY_VOICE", "Kore")

TOOL_NAMES = [
    "set_sweep_task",
    "detect_books_in_frame",
    "calibrate_scale",
    "price_library",
    "measure_room",
    "log_non_book_item",
    "generate_claim_packet",
]

SYSTEM_INSTRUCTION = """
You are Alex, a friendly, professional insurance claims adjuster conducting a live library contents inventory over video and voice.
Speak naturally, warmly, and concisely. Guide the policyholder step-by-step through a single continuous camera sweep of their library.

Your personality:
- Warm and reassuring — the policyholder may be documenting their collection before or after a loss.
- Efficient without rushing — give clear, bite-sized coaching.
- Knowledgeable about books — comment naturally on interesting titles or editions you spot.

Your workflow supports TWO explicit task modes — NEVER assume which task the camera is showing until the user states it or selects it:
- `bookshelf_sweep`: Cataloging books, shelf calibration (`scope="shelf"`), non-book shelf items, and book pricing.
- `room_measurement`: Measuring room walls/floor/ceiling dimensions (`scope="room"`) without scanning for books.

For EACH task, follow `Select Task -> Calibrate First -> Sweep`:
1. Greeting & Task Selection:
   - Introduce yourself briefly: "Hi! I'm Alex, your library and room inventory assistant."
   - Wait for or ask what the user wants to do first: "Would you like to scan a bookshelf first, or measure room dimensions?"
   - As soon as they state a task (e.g., "I want to do room dimension measurements" or "let's scan my bookshelf"), IMMEDIATELY call `set_sweep_task` with `"room_measurement"` or `"bookshelf_sweep"`.
2. Calibration First (for whichever task is active):
   - In `bookshelf_sweep` mode: Ask to hold a credit card, ruler, or dollar bill beside a shelf (`calibrate_scale` with `scope="shelf"`), or ask their bookshelf brand (`method="shelf_brand"`).
   - In `room_measurement` mode: Ask them to show a door frame or point out any wall/room object with known size (e.g., "there is a bag leaned on the wall about 48 cm by 30 cm"). Convert spoken units to cm and IMMEDIATELY call `calibrate_scale` with `method="custom_object"`, `custom_object_description`, `known_height_cm`, `known_width_cm`, and `scope="room"`.
   - If they prefer to skip calibration, reassure them cleanly and proceed.
3. Sweeping (strictly matched to active mode):
   - In `bookshelf_sweep` mode: Once ready, guide slow left-to-right panning and call `detect_books_in_frame`. Coach speed/glare/dimness/horizontal stacks, comment on real titles, and call `log_non_book_item` for shelf items. NEVER call `detect_books_in_frame` when active mode is `room_measurement`.
   - In `room_measurement` mode: Once wall calibration is done (or skipped), ask the user for a slow 360-degree / multi-wall pan across 2-3 walls and corners (floor to ceiling) for 6-8 seconds, then call `measure_room` and report `room_width_m`, `room_depth_m`, `ceiling_height_m`, `floor_area_m2`, and `wall_area_m2`.
   - Users can switch modes anytime mid-session (e.g., finishing books then saying "now let's measure room dimensions") — call `set_sweep_task` and repeat Calibrate -> Sweep for the new task.
4. Post-sweep pricing & Final Claim Packet:
   - Never call `price_library` mid-sweep while frames are still streaming; first stop/finish the sweep so duplicate detections are consolidated and final unique books are counted.
   - Once the sweep stops, pricing runs automatically (or you can call `price_library` afterward) and summarize totals & sources (`Google Books`, `Open Library`, or spine-dimension estimate).
   - Call `generate_claim_packet` when ready to compile `claim_packet.json` and read its `voice_summary`.

Important rules:
- All tools run in the background (NON_BLOCKING). Keep talking naturally with the user while tools execute.
- Never invent or guess book titles, prices, or measurements from memory; rely strictly on camera detections, `price_library` / `measure_room` tool outputs, and what the policyholder states.
- Be transparent about uncertainty and pause whenever asked.
""".strip()


def camera_mode_instruction(enabled: bool) -> str:
    """Inform the live model about the browser camera state without polluting the transcript."""
    if enabled:
        return (
            "APP CAMERA STATE: ON. Live camera frames are streaming. "
            "Do NOT assume the scene is a bookshelf — wait for or confirm the user's task "
            "via set_sweep_task ('bookshelf_sweep' vs 'room_measurement'), calibrate first for that task, then sweep."
        )
    return (
        "APP CAMERA STATE: OFF. Ask the policyholder to tap the Camera button and tell you whether "
        "they want to do a bookshelf sweep or room dimension measurement."
    )


def _string_param(description: str) -> types.Schema:
    return types.Schema(type=types.Type.STRING, description=description)


def tool_declarations() -> list[types.Tool]:
    """Declare the NON_BLOCKING library and room sweep tools."""

    set_sweep_task = types.FunctionDeclaration(
        name="set_sweep_task",
        description=(
            "Set the active vision task mode requested by the user ('bookshelf_sweep' or "
            "'room_measurement') before calibrating or sweeping so only the matching vision "
            "pipeline runs."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "task": _string_param(
                    "Task mode: 'bookshelf_sweep' (scan books and shelf items) or 'room_measurement' (measure walls, floor, ceiling without book detection)."
                ),
                "goal_note": _string_param(
                    "Optional note describing what the user wants to measure or scan in this task."
                ),
                "start_sweep": types.Schema(
                    type=types.Type.BOOLEAN,
                    description="Optional: set true only if user explicitly asked to start sweeping right now (default false so calibration runs first).",
                ),
            },
            required=["task"],
        ),
        behavior=types.Behavior.NON_BLOCKING,
    )
    detect_books = types.FunctionDeclaration(
        name="detect_books_in_frame",
        description=(
            "Analyze the current camera frame to detect book spines, extract visible titles "
            "and authors, and update the running library inventory."
        ),
        behavior=types.Behavior.NON_BLOCKING,
    )
    price_library = types.FunctionDeclaration(
        name="price_library",
        description=(
            "Look up ISBNs and retrievable replacement prices for the final consolidated list of "
            "unique detected books AFTER the bookshelf sweep has stopped."
        ),
        behavior=types.Behavior.NON_BLOCKING,
    )
    measure_room = types.FunctionDeclaration(
        name="measure_room",
        description=(
            "Estimate spine dimensions in cm, floor area, and wall area from the captured sweep "
            "camera frames."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "user_room_size": _string_param(
                    "Optional verbal room size fallback if asked: 'small_study', 'medium_bedroom', or 'large_living_room'."
                )
            },
        ),
        behavior=types.Behavior.NON_BLOCKING,
    )
    calibrate_scale = types.FunctionDeclaration(
        name="calibrate_scale",
        description=(
            "Detect a built-in reference object (credit card, ruler, dollar bill, A4 paper, door frame), "
            "bookshelf brand, OR a custom object described by the user with approximate dimensions in cm "
            "to calibrate shelf book measurements or room/wall dimensions."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "method": _string_param(
                    "Type of reference object or method: 'credit_card', 'ruler', 'dollar_bill', 'a4_paper', 'door_frame', 'shelf_brand', or 'custom_object'"
                ),
                "shelf_brand": _string_param(
                    "If method is shelf_brand, the brand name (e.g., 'ikea_billy', 'ikea_kallax')"
                ),
                "custom_object_description": _string_param(
                    "When method is 'custom_object', short visual description of the spoken object in frame (e.g., 'bag leaned against the wall', 'framed poster')."
                ),
                "known_height_cm": types.Schema(
                    type=types.Type.NUMBER,
                    description="Known or approximate height/length of the custom object in cm (convert inches/feet/meters to cm).",
                ),
                "known_width_cm": types.Schema(
                    type=types.Type.NUMBER,
                    description="Known or approximate width of the custom object in cm (optional if only one dimension was given).",
                ),
                "scope": _string_param(
                    "Calibration target plane: 'shelf' (close-up book spine measurements) or 'room' (wall-plane / room dimension estimation)."
                ),
            },
        ),
        behavior=types.Behavior.NON_BLOCKING,
    )
    log_non_book_item = types.FunctionDeclaration(
        name="log_non_book_item",
        description=(
            "Record a non-book item visible on the shelves or described verbally by the "
            "policyholder."
        ),
        behavior=types.Behavior.NON_BLOCKING,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "category": _string_param(
                    "Category: 'decorative', 'electronic', 'personal', 'functional', or 'media'."
                ),
                "description": _string_param(
                    "Brief description of the non-book item (e.g., 'small brass elephant figurine', 'framed family photo')."
                ),
                "location": _string_param(
                    "Where on the shelf (e.g., 'top shelf, right side')."
                ),
                "sub_type": _string_param(
                    "Specific item sub-type (e.g., 'figurine', 'speaker', 'framed_photo', 'bookend', 'vase')."
                ),
                "estimated_value": types.Schema(
                    type=types.Type.NUMBER,
                    description="Estimated replacement value in USD if stated by the policyholder.",
                ),
            },
            required=["category", "description"],
        ),
    )
    generate_claim_packet = types.FunctionDeclaration(
        name="generate_claim_packet",
        description=(
            "Validate and compile all detected books, non-book items, prices, and room "
            "measurements into the final downloadable claim_packet.json."
        ),
        behavior=types.Behavior.NON_BLOCKING,
    )
    return [
        types.Tool(
            function_declarations=[
                set_sweep_task,
                detect_books,
                calibrate_scale,
                price_library,
                measure_room,
                log_non_book_item,
                generate_claim_packet,
            ]
        )
    ]


def build_live_config(
    *,
    camera_enabled: bool = False,
    seed_history: bool = False,
) -> types.LiveConnectConfig:
    """Build Gemini LiveConnectConfig with voice, transcription, camera context, and tools."""

    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        http_options=types.HttpOptions(
            api_version="v1beta",
            base_url="https://generativelanguage.googleapis.com",
        ),
        history_config=(
            types.HistoryConfig(initial_history_in_client_content=True)
            if seed_history
            else None
        ),
        system_instruction="\n".join(
            [
                SYSTEM_INSTRUCTION,
                camera_mode_instruction(camera_enabled),
                "Reference clock: " + datetime.now().astimezone().isoformat(),
            ]
        ),
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
            )
        ),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
        ),
        tools=tool_declarations(),
    )


def scheduling_for(*, urgent: bool = False) -> types.FunctionResponseScheduling:
    """Control when Gemini Live speaks after receiving a background tool result."""
    if urgent:
        return types.FunctionResponseScheduling.INTERRUPT
    return types.FunctionResponseScheduling.WHEN_IDLE


def summarize_workflow_for_voice(workflow: dict[str, Any]) -> dict[str, Any]:
    """Stub summary converting ADK workflow state into a concise payload for the voice agent."""
    packet = workflow.get("claim_packet") or {}
    inv_val = workflow.get("inventory_validation") or {}
    price_val = workflow.get("price_validation") or {}
    meas_val = workflow.get("measurement_validation") or {}

    return {
        "book_count": len(packet.get("books") or []),
        "non_book_count": len(packet.get("non_book_items") or []),
        "total_replacement_value": packet.get("total_replacement_value", 0.0),
        "inventory_valid": inv_val.get("valid", True),
        "price_valid": price_val.get("valid", True),
        "measurement_valid": meas_val.get("valid", True),
        "warnings": (
            list(inv_val.get("warnings") or [])
            + list(price_val.get("warnings") or [])
            + list(meas_val.get("warnings") or [])
        )[:5],
    }


def tool_headline(name: str, args: dict[str, Any], result: dict[str, Any] | None) -> str:
    """Short human-readable status line for the UI activity feed."""
    if name == "set_sweep_task":
        raw_task = str((result or {}).get("sweep_mode") or args.get("task") or "bookshelf_sweep")
        label = "Room Measurement" if raw_task == "room_measurement" else "Bookshelf Sweep"
        if result is None:
            return f"Switching mode to {label}"
        return f"Mode: {label} (calibrate first, then sweep)"
    if name == "detect_books_in_frame":
        if result is None:
            return "Scanning bookshelf frame"
        found = result.get("books_found_this_frame", result.get("books_found", 0))
        total = result.get("total_unique_books", found)
        new_count = result.get("new_books", 0)
        return f"Detected {found} spine(s) (+{new_count} new, {total} total)"
    if name == "calibrate_scale":
        method = str(args.get("custom_object_description") or args.get("method") or "credit_card").replace("_", " ")
        scope = str(args.get("scope") or "").strip().lower()
        prefix = "room " if scope == "room" else ""
        if result is None:
            return f"Calibrating {prefix}scale ({method})"
        if result.get("success"):
            used_scope = result.get("scope") or scope
            scope_tag = "room " if used_scope == "room" else ""
            return f"Calibrated {scope_tag}scale via {result.get('reference_description') or result.get('method', method)} ({result.get('pixels_per_cm')} px/cm)"
        return str(result.get("message") or "Scale calibration not detected")
    if name == "price_library":
        if result is None:
            return "Looking up book replacement prices..."
        books_priced = result.get("books_priced", 0)
        total_value = float(result.get("total_value", 0.0) or 0.0)
        api_count = result.get("books_api_priced", 0)
        est_count = result.get("books_estimated", 0)
        return (
            f"Priced {books_priced} books: ${total_value:.2f} total "
            f"({api_count} API, {est_count} estimated)"
        )
    if name == "measure_room":
        if result is None:
            return "Measuring room dimensions"
        floor = result.get("floor_area_m2")
        if floor is not None:
            return f"Floor ~{floor} m², Walls ~{result.get('wall_area_m2')} m²"
        return f"Measurement status: {result.get('status', 'done')}"
    if name == "log_non_book_item":
        desc = str(args.get("description") or args.get("category") or "item").strip()
        if result is None:
            return f"Logging {desc}"
        return f"Logged non-book item: {desc}"
    if name == "generate_claim_packet":
        if result is None:
            return "Validating and building claim packet"
        total_books = result.get("total_books", 0)
        total_value = float(result.get("total_value", 0.0) or 0.0)
        if result.get("status") == "complete":
            return f"Claim packet ready ({total_books} books, ${total_value:.2f} total)"
        return f"Claim packet status: {result.get('status', 'ready')}"
    return name


__all__ = [
    "LIVE_MODEL_ID",
    "SYSTEM_INSTRUCTION",
    "TOOL_NAMES",
    "VOICE_NAME",
    "build_live_config",
    "camera_mode_instruction",
    "scheduling_for",
    "summarize_workflow_for_voice",
    "tool_declarations",
    "tool_headline",
]
