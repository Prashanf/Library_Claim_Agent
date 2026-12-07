# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Claim packet validation, assembly, and natural-language voice summary generation."""

from __future__ import annotations

# TODO: Replace [AUTHOR_EMAIL] before submission
__author__ = "Prashant Sharma"
__author_email__ = "[AUTHOR_EMAIL]"
__submission__ = "cozmo-ai-library-claim-agent-dec-2026"

import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from book_tracker import BookTracker
from non_book_detector import NonBookTracker
from sweep_manager import SweepStats

logger = logging.getLogger(__name__)


@dataclass
class ValidationIssue:
    """Single validation diagnostic surfaced in claim_packet.json."""

    field: str
    severity: str  # "error", "warning", "info"
    message: str
    book_title: str | None = None


def validate_inventory(
    book_tracker: BookTracker,
    non_book_tracker: NonBookTracker,
    room_measurements: dict[str, Any] | None,
    sweep_stats: SweepStats,
) -> list[ValidationIssue]:
    """Run non-gatekeeping validation checks across books, non-books, room, and sweep."""
    issues: list[ValidationIssue] = []
    room_measurements = room_measurements or {}

    # 1. Book inventory checks
    inventory = book_tracker.get_inventory()
    if len(inventory) == 0:
        issues.append(ValidationIssue("books", "error", "No books detected in sweep"))

    seen_prices_by_title: dict[str, list[float]] = {}
    total_book_value = 0.0

    for book in inventory:
        title = (book.title or "").strip()
        if not title:
            issues.append(
                ValidationIssue("books", "error", "Book missing title", book_title="unknown")
            )

        val = float(book.replacement_value or 0.0)
        if not book.replacement_value or val <= 0:
            issues.append(
                ValidationIssue(
                    "books",
                    "warning",
                    "No price found — using estimate",
                    book_title=book.title,
                )
            )
        else:
            total_book_value += val
            key = title.casefold()
            if key:
                seen_prices_by_title.setdefault(key, []).append(val)

        if not book.price_source_url:
            issues.append(
                ValidationIssue(
                    "books",
                    "warning",
                    "Missing price source URL",
                    book_title=book.title,
                )
            )

        if not book.price_retrieved_at:
            issues.append(
                ValidationIssue(
                    "books",
                    "warning",
                    "Missing price retrieved timestamp",
                    book_title=book.title,
                )
            )

        if book.spine_height_cm is not None and (
            book.spine_height_cm < 10 or book.spine_height_cm > 50
        ):
            issues.append(
                ValidationIssue(
                    "books",
                    "warning",
                    f"Unusual height: {book.spine_height_cm:.1f} cm",
                    book_title=book.title,
                )
            )

        if book.spine_width_cm is not None and (
            book.spine_width_cm < 0.3 or book.spine_width_cm > 10
        ):
            issues.append(
                ValidationIssue(
                    "books",
                    "warning",
                    f"Unusual width: {book.spine_width_cm:.1f} cm",
                    book_title=book.title,
                )
            )

    for title_key, prices in seen_prices_by_title.items():
        if len(prices) > 1:
            low, high = min(prices), max(prices)
            if low > 0 and (high - low) / low > 0.5:
                issues.append(
                    ValidationIssue(
                        "books",
                        "warning",
                        f"Duplicate title prices diverge >50% (${low:.2f} vs ${high:.2f})",
                        book_title=title_key,
                    )
                )

    if len(inventory) > 0 and (total_book_value <= 0 or total_book_value > 100_000):
        issues.append(
            ValidationIssue(
                "books",
                "warning",
                f"Total book library value (${total_book_value:.2f}) looks outside typical range",
            )
        )

    # 2. Non-book item checks
    non_books = non_book_tracker.get_items()
    for item in non_books:
        if not item.description or not item.description.strip():
            issues.append(
                ValidationIssue(
                    "non_book_items", "error", "Non-book item missing description"
                )
            )
        if not item.category or not item.category.strip():
            item.category = "decorative"
            issues.append(
                ValidationIssue(
                    "non_book_items",
                    "warning",
                    f"Non-book item missing category; defaulted to 'decorative': {item.description}",
                )
            )
        if item.estimated_value <= 0:
            issues.append(
                ValidationIssue(
                    "non_book_items",
                    "warning",
                    f"Non-book item has no value: {item.description}",
                )
            )

    # 3. Room measurement checks
    floor = float(room_measurements.get("floor_area_m2") or 0.0)
    walls = float(room_measurements.get("wall_area_m2") or 0.0)
    ceiling = float(room_measurements.get("ceiling_height_m") or 0.0)

    if floor <= 0 and walls <= 0:
        issues.append(
            ValidationIssue(
                "room",
                "warning",
                "Room measurements missing — estimation may have failed",
            )
        )
    else:
        if floor < 3 or floor > 200:
            issues.append(
                ValidationIssue("room", "warning", f"Unusual floor area: {floor:.1f} m²")
            )
        if walls < 5 or walls > 500:
            issues.append(
                ValidationIssue("room", "warning", f"Unusual wall area: {walls:.1f} m²")
            )
        if ceiling > 0 and (ceiling < 2.0 or ceiling > 5.0):
            issues.append(
                ValidationIssue(
                    "room", "warning", f"Unusual ceiling height: {ceiling:.1f} m"
                )
            )

    # 4. Session checks
    if sweep_stats.elapsed_seconds > 600:
        issues.append(
            ValidationIssue(
                "session",
                "info",
                f"Sweep took {sweep_stats.elapsed_seconds:.0f}s — longer than typical",
            )
        )
    if sweep_stats.frames_processed < 10:
        issues.append(
            ValidationIssue(
                "session",
                "warning",
                f"Only {sweep_stats.frames_processed} frames processed — sweep may have been too short",
            )
        )
    if not sweep_stats.calibration_method or sweep_stats.calibration_method == "estimated":
        issues.append(
            ValidationIssue(
                "session",
                "info",
                "No physical calibration — measurements are estimated",
            )
        )

    return issues


def generate_claim_packet(
    book_tracker: BookTracker,
    non_book_tracker: NonBookTracker,
    room_measurements: dict[str, Any] | None,
    sweep_stats: SweepStats,
    validation_issues: list[ValidationIssue] | None = None,
    *,
    session_id: str | None = None,
    live_model: str | None = None,
    flash_model: str | None = None,
    non_book_frames_scanned: int | None = None,
) -> dict[str, Any]:
    """Assemble and return the full claim_packet.json dictionary."""
    room_measurements = room_measurements or {}
    inventory = book_tracker.get_inventory()
    non_books = non_book_tracker.get_items()
    generated_now = datetime.now(timezone.utc).isoformat()

    books_list: list[dict[str, Any]] = []
    total_book_value = 0.0
    price_confidences: list[float] = []
    detection_confidences: list[float] = []
    api_priced = 0
    est_priced = 0

    for book in inventory:
        value = float(book.replacement_value or 0.0)
        total_book_value += value

        if book.price_confidence:
            price_confidences.append(float(book.price_confidence))
        if book.confidence:
            detection_confidences.append(float(book.confidence))

        source = book.price_source or "estimated"
        if source == "estimated":
            est_priced += 1
        else:
            api_priced += 1

        books_list.append(
            {
                "title": book.title,
                "author": book.author,
                "isbn": book.isbn,
                "spine_height_cm": book.spine_height_cm,
                "spine_width_cm": book.spine_width_cm,
                "measurement_confidence": book.measurement_confidence,
                "replacement_value": round(value, 2),
                "currency": book.currency or "USD",
                "price_source": source,
                "price_source_url": book.price_source_url or "",
                "price_retrieved_at": book.price_retrieved_at or generated_now,
                "price_confidence": round(float(book.price_confidence or 0.0), 2),
            }
        )

    non_books_list: list[dict[str, Any]] = []
    total_non_book_value = 0.0
    for item in non_books:
        est_val = float(item.estimated_value or 0.0)
        total_non_book_value += est_val
        non_books_list.append(
            {
                "description": item.description,
                "category": item.category or "decorative",
                "sub_type": item.sub_type or "default",
                "estimated_value": round(est_val, 2),
                "currency": "USD",
                "location_description": item.location_description or "",
                "confidence": round(float(item.confidence or 0.0), 2),
            }
        )

    floor = float(room_measurements.get("floor_area_m2") or 0.0)
    walls = float(room_measurements.get("wall_area_m2") or 0.0)
    ceiling = float(room_measurements.get("ceiling_height_m") or 2.5)
    est_method = (
        room_measurements.get("estimation_method")
        or room_measurements.get("calibration_method")
        or "visual"
    )
    room_conf = float(room_measurements.get("confidence") or 0.5)

    room_section = {
        "floor_area_m2": round(floor, 1),
        "wall_area_m2": round(walls, 1),
        "ceiling_height_m": round(ceiling, 1),
        "room_width_m": room_measurements.get("room_width_m"),
        "room_depth_m": room_measurements.get("room_depth_m"),
        "wall_count": room_measurements.get("wall_count"),
        "estimation_method": est_method,
        "confidence": round(room_conf, 2),
    }

    avg_price_conf = (
        sum(price_confidences) / len(price_confidences) if price_confidences else 0.5
    )
    cal_conf = float(sweep_stats.calibration_confidence or 0.3)
    avg_det_conf = (
        sum(detection_confidences) / len(detection_confidences)
        if detection_confidences
        else 0.7
    )
    overall_confidence = (
        0.40 * avg_price_conf
        + 0.30 * cal_conf
        + 0.20 * avg_det_conf
        + 0.10 * room_conf
    )

    if validation_issues is None:
        validation_issues = validate_inventory(
            book_tracker, non_book_tracker, room_measurements, sweep_stats
        )

    error_count = sum(1 for i in validation_issues if i.severity == "error")
    warning_count = sum(1 for i in validation_issues if i.severity == "warning")
    info_count = sum(1 for i in validation_issues if i.severity == "info")

    validation_section = {
        "errors": error_count,
        "warnings": warning_count,
        "info": info_count,
        "issues": [
            {
                "field": issue.field,
                "severity": issue.severity,
                "message": issue.message,
                "book_title": issue.book_title,
            }
            for issue in validation_issues
        ],
    }

    total_claim_value = round(total_book_value + total_non_book_value, 2)
    unique_count = sweep_stats.unique_books or len(books_list)

    packet: dict[str, Any] = {
        "claim_id": str(uuid.uuid4()),
        "generated_at": generated_now,
        "schema_version": "1.0",
        "summary": {
            "total_books": len(books_list),
            "total_book_value_usd": round(total_book_value, 2),
            "total_non_book_items": len(non_books_list),
            "total_non_book_value_usd": round(total_non_book_value, 2),
            "total_claim_value_usd": total_claim_value,
            "floor_area_m2": round(floor, 1),
            "wall_area_m2": round(walls, 1),
            "ceiling_height_m": round(ceiling, 1),
            "sweep_duration_seconds": round(sweep_stats.elapsed_seconds, 1),
            "frames_captured": sweep_stats.frames_captured,
            "frames_processed": sweep_stats.frames_processed,
            "calibration_method": sweep_stats.calibration_method,
            "calibration_confidence": round(cal_conf, 2),
            "overall_confidence": round(overall_confidence, 2),
        },
        "books": books_list,
        "non_book_items": non_books_list,
        "room": room_section,
        "validation": validation_section,
        "metadata": {
            "agent_version": "1.0.0",
            "live_model": live_model or os.getenv("LIBRARY_GEMINI_LIVE_MODEL", "gemini-3.8-live"),
            "flash_model": flash_model or os.getenv("LIBRARY_FLASH_MODEL", "gemini-3.8-flash"),
            "detection_model": flash_model or os.getenv("LIBRARY_FLASH_MODEL", "gemini-3.8-flash"),
            "pricing_sources": ["open_library", "google_books", "estimated"],
            "calibration_references_available": [
                "credit_card",
                "shelf_spacing",
                "door_frame",
            ],
            "processing_stats": {
                "total_spines_detected": sweep_stats.books_detected,
                "unique_books_after_dedup": unique_count,
                "books_priced_via_api": api_priced,
                "books_priced_via_estimate": est_priced,
                "non_book_frames_scanned": (
                    non_book_frames_scanned
                    if non_book_frames_scanned is not None
                    else len(non_books_list)
                ),
            },
        },
    }
    if session_id:
        packet["session_id"] = session_id
    return packet


def generate_voice_summary(packet: dict[str, Any]) -> str:
    """Build a natural-language summary from the finalized claim packet for Alex to read aloud."""
    summary = packet["summary"]
    books = packet.get("books") or []
    validation = packet["validation"]

    most_expensive = (
        max(books, key=lambda b: float(b.get("replacement_value") or 0.0))
        if books
        else None
    )

    parts = [
        "Here's your library inventory summary.",
        (
            f"I found {summary['total_books']} books with a total replacement value of "
            f"${summary['total_book_value_usd']:.2f}."
        ),
    ]

    if summary["total_non_book_items"] > 0:
        parts.append(
            f"I also spotted {summary['total_non_book_items']} non-book items worth about "
            f"${summary['total_non_book_value_usd']:.2f}."
        )

    if summary["floor_area_m2"] > 0:
        parts.append(f"The room is approximately {summary['floor_area_m2']:.0f} square meters.")

    proc_stats = packet["metadata"]["processing_stats"]
    api_count = int(proc_stats.get("books_priced_via_api") or 0)
    est_count = int(proc_stats.get("books_priced_via_estimate") or 0)
    if api_count > 0:
        parts.append(
            f"{api_count} book prices came from online databases, and {est_count} were estimated based on size."
        )

    if most_expensive and float(most_expensive.get("replacement_value") or 0.0) > 0:
        parts.append(
            f"The most valuable book is '{most_expensive['title']}' at "
            f"${float(most_expensive['replacement_value']):.2f}."
        )

    issue_count = int(validation.get("warnings") or 0) + int(validation.get("errors") or 0)
    if issue_count > 0:
        parts.append(
            f"I've flagged {issue_count} items for manual review where I wasn't fully confident."
        )

    parts.append("Your claim packet is ready to download.")
    parts.append(f"The total claim value is ${summary['total_claim_value_usd']:.2f}.")
    return " ".join(parts)


__all__ = [
    "ValidationIssue",
    "generate_claim_packet",
    "generate_voice_summary",
    "validate_inventory",
]
