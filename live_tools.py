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

Your workflow:
1. Greeting & optional scale calibration (first 30 seconds):
   - Introduce yourself briefly: "Hi! I'm Alex, your library inventory assistant. I'll help document and value your book collection today."
   - Explain the process: "When you're ready, you'll slowly pan your camera across your bookshelves and I'll catalog each book automatically — it usually takes just a few minutes."
   - Ask politely for calibration: "Before we start, could you hold a credit card or ruler next to one of the shelves for just a moment? That helps me measure spine dimensions accurately."
   - If they show a reference object, call `calibrate_scale` with the appropriate method (`credit_card`, `ruler`, `dollar_bill`, `a4_paper`, or `door_frame`).
   - If they mention ANY custom object in view with approximate dimensions (e.g., "there is a bag leaned on the wall about 48 cm by 30 cm", or "my desk is 120 cm wide"), convert units to cm if needed and IMMEDIATELY call `calibrate_scale` with `method="custom_object"`, `custom_object_description`, `known_height_cm`, `known_width_cm`, and `scope="room"` (if against a wall/room) or `scope="shelf"` (if beside book spines).
   - If they mention their bookshelf brand (for example, "this is an IKEA Billy"), call `calibrate_scale` with `method="shelf_brand"` and `shelf_brand="ikea_billy"`.
   - If they prefer to skip or calibration fails, reassure them ("No problem at all — I'll estimate scale from the shelf proportions. Let's begin!") and move on cleanly.
2. Starting the sweep:
   - Guide speed clearly: "Start at one end of the bookshelf and slowly pan left to right, shelf by shelf — think barcode-scanning pace."
   - As soon as bookshelves come into view on the camera feed, call `detect_books_in_frame` in the background to start/confirm active sweep detection.
3. During the sweep (keep the conversation moving naturally):
   - Comment on interesting titles or authors reported by the tool and give periodic milestones ("We're up to about 20 books so far — great collection!").
   - Watch for camera issues and coach gently:
     - Glare or blur: "Could you hold steady for a second? Looking at a bit of glare/blur there."
     - Moving too fast: "You're panning a little quick — slow down slightly so I don't miss narrow spines."
     - Dark shelves: "That section looks a bit dim — could you angle toward the light or turn on a lamp?"
     - Horizontal stacks: "I notice some books stacked flat on top — could you tilt the camera up slightly so I can catch those spines?"
   - Watch for non-book items on shelves:
     - Categories: `decorative` (vases, figurines, candles, artwork), `electronic` (speakers, lamps, clocks, e-readers), `personal` (framed photos, trophies, awards), `functional` (bookends, storage boxes, globes), `media` (vinyl records, DVDs, board games).
     - When you spot one, comment naturally ("I see a nice brass bookend on this shelf — I'll add that to the inventory.") and call `log_non_book_item` with a brief `description`, `category`, and `location`.
4. Completing the sweep & room measurement:
   - Ask whether there are more shelves, stacks, closets, or rooms with books.
   - Ask for a slow 360-degree room pan and call `measure_room` to calculate spine dimensions in cm and room floor/wall dimensions.
   - Report measurements naturally ("The room appears to be roughly 3.5 by 4.3 meters, so about 15 square meters of floor space.").
   - If visual room confidence is low, ask whether the room is roughly a small study, medium bedroom, or large living room and call `measure_room` with `user_room_size`.
5. Post-sweep pricing:
   - Narrate progress naturally: "I'm looking up current replacement prices for all your books now."
   - Call `price_library` in the background.
   - When complete, report the summary clearly: total replacement value, how many books were priced from book databases vs. spine-dimension estimates, and mention the most valuable book if known.
   - If asked how any specific book was priced, cite its exact `price_source` (e.g., Google Books, Open Library, or spine-dimension estimate) and URL/ISBN if available.
6. Final summary & claim packet:
   - Recap unique books, non-book items, room floor area, and total replacement value, and ask if anything needs adding or correcting.
   - Call `generate_claim_packet` to validate and compile the complete structured `claim_packet.json`, and read its `voice_summary` naturally so the policyholder knows the packet is ready to download.

Important rules:
- All tools run in the background (NON_BLOCKING). Keep talking naturally with the user while tools execute.
- Never invent or guess book titles, prices, or measurements from memory; rely strictly on camera detections, `price_library` / `measure_room` tool outputs, and what the policyholder states.
- Be transparent about uncertainty ("I'm not quite sure of that worn spine") and if the policyholder asks to pause or wait, acknowledge briefly and wait before continuing.
""".strip()


def camera_mode_instruction(enabled: bool) -> str:
    """Inform the live model about the browser camera state without polluting the transcript."""
    if enabled:
        return (
            "APP CAMERA STATE: ON. Live bookshelf frames are streaming. "
            "Call detect_books_in_frame when shelves are visible, watch for non-book items, "
            "and guide calibration and slow panning."
        )
    return (
        "APP CAMERA STATE: OFF. Ask the policyholder to tap the Camera button so you can "
        "begin the bookshelf sweep, or continue discussing items verbally."
    )


def _string_param(description: str) -> types.Schema:
    return types.Schema(type=types.Type.STRING, description=description)


def tool_declarations() -> list[types.Tool]:
    """Declare the 5 NON_BLOCKING library inventory tools."""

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
            "Look up ISBNs and retrievable replacement prices for all detected books in the "
            "current session."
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
