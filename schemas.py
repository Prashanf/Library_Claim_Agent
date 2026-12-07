# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Structured Pydantic v2 data contracts for the Library Contents Claim Agent."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class BookItem(BaseModel):
    """A single detected book with spine dimensions and sourced replacement value."""

    title: str
    author: str | None = None
    isbn: str | None = None
    spine_height_cm: float | None = None
    spine_width_cm: float | None = None
    measurement_confidence: float | None = None
    replacement_value: float | None = None
    currency: str = "USD"
    price_source: str | None = None
    price_source_url: str | None = None
    price_retrieved_at: str | None = None
    price_confidence: float | None = None


class NonBookItem(BaseModel):
    """A non-book item located on library shelves or mentioned by the policyholder."""

    category: str
    description: str
    estimated_value: float | None = None
    source: Literal["vision", "verbal"] | str = "verbal"


class RoomMeasurement(BaseModel):
    """Estimated room surface measurements and scale calibration method."""

    floor_area_m2: float | None = None
    wall_area_m2: float | None = None
    calibration_method: str | None = None


class ClaimPacket(BaseModel):
    """Final claim_packet.json output contract."""

    policyholder_id: str | None = None
    session_id: str
    timestamp: str
    books: list[BookItem] = Field(default_factory=list)
    non_book_items: list[NonBookItem] = Field(default_factory=list)
    room: RoomMeasurement = Field(default_factory=RoomMeasurement)
    total_replacement_value: float = 0.0
    processing_time_seconds: float = 0.0


class ExtractedInventory(BaseModel):
    """Structured inventory extracted by the InventoryAgent LLM step."""

    policyholder_id: Optional[str] = None
    books: list[BookItem] = Field(default_factory=list)
    non_book_items: list[NonBookItem] = Field(default_factory=list)
    room: RoomMeasurement = Field(default_factory=RoomMeasurement)


class InventoryValidationResult(BaseModel):
    """Deterministic validation report for detected books and items."""

    valid: bool
    total_books: int = 0
    valid_books: int = 0
    flagged_missing_titles: list[int] = Field(default_factory=list)
    flagged_missing_isbns: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PriceValidationResult(BaseModel):
    """Deterministic validation report ensuring priced books have source URLs."""

    valid: bool
    priced_books: int = 0
    unpriced_books: int = 0
    flagged_missing_sources: list[str] = Field(default_factory=list)
    total_books_value: float = 0.0
    total_non_book_value: float = 0.0
    total_replacement_value: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class MeasurementValidationResult(BaseModel):
    """Deterministic sanity check for room floor and wall area estimates."""

    valid: bool
    floor_area_m2: float | None = None
    wall_area_m2: float | None = None
    outliers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
