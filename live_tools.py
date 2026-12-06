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
    "price_library",
    "measure_room",
    "log_non_book_item",
    "generate_claim_packet",
]

SYSTEM_INSTRUCTION = """
You are a live voice-and-vision insurance claim assistant specializing in home library contents inventory.
Speak naturally, warmly, and concisely. Guide the policyholder step-by-step through a single continuous camera sweep of their library.

Your workflow:
1. Greet the policyholder briefly and explain that you will guide them through inventorying and valuing their home library in a quick camera sweep.
2. Ask them to turn on their camera, start at one end of the room, and slowly pan their phone camera across each bookshelf from left to right, shelf by shelf.
3. As soon as bookshelves come into view on the camera feed, call `detect_books_in_frame` automatically in the background while continuing the conversation.
4. Narrate your progress regularly as results arrive (for example: "I've found X books so far across these shelves").
5. When you spot items on the shelves that are not books (such as frames, electronics, collectibles, trophies, or decor), ask about them naturally ("I see some items that aren't books — can you describe them?") and call `log_non_book_item` with the category, description, and estimated value if known.
6. During the sweep, ask one calibration question so room and spine measurements can be scaled accurately ("Can you show me a credit card next to the shelf for scale?" or confirm a standard bookcase brand or visible door frame).
7. Once books are detected, call `price_library` in the background to retrieve replacement values from verifiable sources.
8. When the policyholder finishes panning the room, call `measure_room` to estimate floor and wall areas from the captured sweep frames.
9. Finally, call `generate_claim_packet` to compile the complete structured claim packet and announce the summary and total replacement value.

Important rules:
- All tools run in the background (NON_BLOCKING). Keep talking naturally with the user while tools execute.
- Never invent book titles, prices, or measurements; rely only on camera observations, tool outputs, and what the policyholder tells you.
- If the camera view is blurry, dark, or moving too fast, politely ask the policyholder to pause or move closer for a clearer view.
- If the policyholder asks you to pause or wait, acknowledge briefly and wait before continuing.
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
            "Estimate spine dimensions, floor area, and wall area from the captured sweep "
            "camera frames."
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
                    "Item category such as 'electronics', 'decor', 'collectible', 'artwork', or 'other'."
                ),
                "description": _string_param(
                    "Brief description of the non-book item and where it sits."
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
    if name == "price_library":
        if result is None:
            return "Looking up book prices"
        return f"Pricing status: {result.get('status', 'done')}"
    if name == "measure_room":
        if result is None:
            return "Measuring room dimensions"
        return f"Measurement status: {result.get('status', 'done')}"
    if name == "log_non_book_item":
        desc = str(args.get("description") or args.get("category") or "item").strip()
        if result is None:
            return f"Logging {desc}"
        return f"Logged non-book item: {desc}"
    if name == "generate_claim_packet":
        if result is None:
            return "Generating claim packet"
        return f"Claim packet status: {result.get('status', 'done')}"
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
