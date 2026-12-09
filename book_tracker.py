# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Deduplicated running inventory of books detected across camera frames."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

try:
    from rapidfuzz import fuzz as _rapidfuzz_fuzz
except ImportError:
    _rapidfuzz_fuzz = None

from ocr_pipeline import BookIdentification
from spine_detection import DetectedSpine

logger = logging.getLogger(__name__)


def _normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


_NON_TRACKABLE_TITLES = {
    "unreadable spine",
    "unreadable",
    "unknown",
    "unknown title",
    "illegible",
    "none",
    "null",
    "n/a",
}


def _is_trackable_title(title: str | None) -> bool:
    norm = _normalize_text(title)
    if not norm or norm in _NON_TRACKABLE_TITLES:
        return False
    compact = re.sub(r"[\s\W_]+", "", norm, flags=re.UNICODE)
    alpha_count = sum(1 for ch in norm if ch.isalpha())
    if alpha_count == 0 and len(compact) <= 2:
        return False
    return alpha_count >= 2 or len(compact) >= 3


def _author_tokens(author: str | None) -> set[str]:
    if not author:
        return set()
    return {
        tok
        for tok in re.findall(r"[^\W\d_]{4,}", author.lower(), flags=re.UNICODE)
        if tok not in {"and", "with", "prof", "edition"}
    }


def _title_content_words(title: str | None) -> list[str]:
    norm = _normalize_text(title)
    return [
        tok
        for tok in re.findall(r"[^\W_]{2,}", norm, flags=re.UNICODE)
        if tok not in {"the", "and", "for", "of", "in", "on", "to", "a", "an", "by"}
    ]


def _is_title_subset(a: str, b: str) -> bool:
    words_a = set(_title_content_words(a))
    words_b = set(_title_content_words(b))
    if not words_a or not words_b:
        return False
    shorter, longer = (words_a, words_b) if len(words_a) <= len(words_b) else (words_b, words_a)
    return len(shorter) >= 2 and shorter.issubset(longer)


@dataclass
class TrackedBook:
    """A unique book tracked across one or more camera frames."""

    book_id: str
    title: str
    author: str | None = None
    raw_texts: list[str] = field(default_factory=list)
    spine_height_px: int = 0
    spine_width_px: int = 0
    spine_height_cm: float | None = None
    spine_width_cm: float | None = None
    measurement_confidence: float | None = None
    isbn: str | None = None
    replacement_value: float | None = None
    currency: str = "USD"
    price_source: str | None = None
    price_source_url: str | None = None
    price_retrieved_at: str | None = None
    price_confidence: float | None = None
    frame_indices: list[int] = field(default_factory=list)
    confidence: float = 0.0
    times_seen: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "title": self.title,
            "author": self.author,
            "raw_texts": list(self.raw_texts),
            "spine_height_px": self.spine_height_px,
            "spine_width_px": self.spine_width_px,
            "spine_height_cm": self.spine_height_cm,
            "spine_width_cm": self.spine_width_cm,
            "measurement_confidence": self.measurement_confidence,
            "isbn": self.isbn,
            "replacement_value": self.replacement_value,
            "currency": self.currency,
            "price_source": self.price_source,
            "price_source_url": self.price_source_url,
            "price_retrieved_at": self.price_retrieved_at,
            "price_confidence": self.price_confidence,
            "frame_indices": list(self.frame_indices),
            "confidence": self.confidence,
            "times_seen": self.times_seen,
        }


class BookTracker:
    """Maintains a deduplicated running inventory of unique books across frames."""

    def __init__(self, similarity_threshold: float = 0.65):
        self.books: list[TrackedBook] = []
        self.similarity_threshold = similarity_threshold
        self._next_id = 1

    def _similarity(self, a: str, b: str) -> float:
        """Compare two normalized strings and return similarity ratio in [0.0, 1.0]."""
        norm_a = _normalize_text(a)
        norm_b = _normalize_text(b)
        if not norm_a or not norm_b:
            return 0.0
        if norm_a == norm_b:
            return 1.0
        if _rapidfuzz_fuzz is not None:
            return _rapidfuzz_fuzz.ratio(norm_a, norm_b) / 100.0
        return SequenceMatcher(None, norm_a, norm_b).ratio()

    def _find_match(self, title: str, author: str | None) -> TrackedBook | None:
        """Find the best matching tracked book using title similarity and author tiebreaker."""
        if not _is_trackable_title(title):
            return None

        best_book: TrackedBook | None = None
        best_score: tuple[float, float] = (-1.0, -1.0)
        new_author_tokens = _author_tokens(author)

        norm_query = _normalize_text(title)
        for candidate in self.books:
            title_sim = self._similarity(title, candidate.title)
            author_sim = 0.0
            shared_author = False
            both_have_authors = bool(author and candidate.author)
            if both_have_authors:
                author_sim = self._similarity(author, candidate.author)
                cand_tokens = _author_tokens(candidate.author)
                shared_author = bool(new_author_tokens and cand_tokens and (new_author_tokens & cand_tokens))
                if shared_author:
                    author_sim = max(author_sim, 0.72)
                near_exact_long_title = len(norm_query) >= 12 and title_sim >= 0.90
                # Different known authors shouldn't merge on short/ambiguous titles,
                # unless the long full title itself is near-identical (handles co-author splits & author OCR typos).
                if author_sim < 0.55 and not shared_author and not near_exact_long_title:
                    continue

            subset_with_author = (
                both_have_authors
                and (author_sim >= 0.65 or shared_author)
                and _is_title_subset(title, candidate.title)
            )
            # Handle frames where one pass only read the author's name as the title.
            author_only_match = (
                both_have_authors
                and author_sim >= 0.85
                and (
                    self._similarity(title, author) >= 0.85
                    or self._similarity(candidate.title, candidate.author) >= 0.85
                )
            )
            if title_sim < self.similarity_threshold and not author_only_match and not subset_with_author:
                continue

            effective_title_score = title_sim
            if author_only_match:
                effective_title_score = max(effective_title_score, 0.85)
            if subset_with_author:
                effective_title_score = max(effective_title_score, 0.78)
            score = (effective_title_score, author_sim)
            if score > best_score:
                best_score = score
                best_book = candidate

        return best_book

    def add_detection(
        self, spine: DetectedSpine, identification: BookIdentification
    ) -> tuple[TrackedBook, bool]:
        """Add a detected spine + identification to the tracker, deduplicating against existing books."""
        title = identification.title.strip() or spine.raw_text.strip() or "Unreadable Spine"
        if not _is_trackable_title(title):
            logger.debug("Skipping non-trackable spine detection (%r)", title)
            return TrackedBook(
                book_id="",
                title=title,
                author=identification.author,
                confidence=identification.confidence,
            ), False
        existing = self._find_match(title, identification.author)

        if existing is not None:
            existing.times_seen += 1
            if spine.frame_index not in existing.frame_indices:
                existing.frame_indices.append(spine.frame_index)
            if spine.raw_text and spine.raw_text not in existing.raw_texts:
                existing.raw_texts.append(spine.raw_text)

            existing_is_author_only = bool(
                existing.author and self._similarity(existing.title, existing.author) >= 0.85
            )
            new_is_author_only = bool(
                identification.author and self._similarity(title, identification.author) >= 0.85
            )
            if (existing_is_author_only and not new_is_author_only) or (
                identification.confidence > existing.confidence and not new_is_author_only
            ):
                existing.title = title
                if identification.author:
                    existing.author = identification.author
                existing.confidence = identification.confidence
                if spine.spine_height_px > 0:
                    existing.spine_height_px = spine.spine_height_px
                if spine.spine_width_px > 0:
                    existing.spine_width_px = spine.spine_width_px
            else:
                if existing.author is None and identification.author:
                    existing.author = identification.author
                if existing.spine_height_px == 0 and spine.spine_height_px > 0:
                    existing.spine_height_px = spine.spine_height_px
                if existing.spine_width_px == 0 and spine.spine_width_px > 0:
                    existing.spine_width_px = spine.spine_width_px

            logger.info(
                "Matched duplicate book %s (%r, times_seen=%d)",
                existing.book_id,
                existing.title,
                existing.times_seen,
            )
            return existing, False

        book = TrackedBook(
            book_id=f"book_{self._next_id:03d}",
            title=title,
            author=identification.author,
            raw_texts=[spine.raw_text] if spine.raw_text else [],
            spine_height_px=spine.spine_height_px,
            spine_width_px=spine.spine_width_px,
            frame_indices=[spine.frame_index],
            confidence=identification.confidence,
            times_seen=1,
        )
        self._next_id += 1
        self.books.append(book)
        logger.info("Tracked new book %s (%r by %s)", book.book_id, book.title, book.author)
        return book, True

    def update_measurements(
        self,
        book_id: str,
        height_cm: float,
        width_cm: float,
        confidence: float,
    ) -> bool:
        """Find the tracked book by ID and set its real-world cm measurements."""
        for book in self.books:
            if book.book_id == book_id:
                book.spine_height_cm = height_cm
                book.spine_width_cm = width_cm
                book.measurement_confidence = confidence
                return True
        return False

    def update_price(
        self,
        book_id: str,
        price: float,
        currency: str,
        source: str,
        source_url: str,
        isbn: str | None,
        retrieved_at: str,
        confidence: float,
    ) -> bool:
        """Find the tracked book by ID and store sourced replacement pricing fields."""
        for book in self.books:
            if book.book_id == book_id:
                book.replacement_value = price
                book.currency = currency
                book.price_source = source
                book.price_source_url = source_url or None
                if isbn:
                    book.isbn = isbn
                book.price_retrieved_at = retrieved_at
                book.price_confidence = confidence
                return True
        return False

    def apply_reconciliation(self, groups: list[dict[str, Any]]) -> int:
        """
        Consolidate duplicate candidate books into canonical entries after sweep completion.

        Preserves every ungrouped book so nothing is ever lost, sums times_seen, unions
        frame_indices and raw_texts, and renumbers book_001..book_NNN cleanly.
        """
        current = self.get_inventory()
        before_count = len(current)
        if before_count <= 1 or not groups:
            return 0

        used_indices: set[int] = set()
        merged_books: list[TrackedBook] = []

        for group in groups:
            if not isinstance(group, dict):
                continue
            raw_indices = group.get("source_indices")
            if not isinstance(raw_indices, list):
                continue
            valid_indices: list[int] = []
            for raw_idx in raw_indices:
                try:
                    idx = int(raw_idx)
                except (TypeError, ValueError):
                    continue
                if 0 <= idx < before_count and idx not in used_indices:
                    used_indices.add(idx)
                    valid_indices.append(idx)
            if not valid_indices:
                continue

            members = [current[i] for i in valid_indices]
            best = max(members, key=lambda b: (b.confidence, b.times_seen, len(b.title or "")))
            canon_title = str(group.get("canonical_title") or "").strip() or best.title
            if not _is_trackable_title(canon_title):
                canon_title = best.title

            raw_author = group.get("canonical_author")
            canon_author: str | None = (
                str(raw_author).strip() if isinstance(raw_author, str) and raw_author.strip() else None
            )
            if canon_author in {"null", "None", "N/A", "unknown"}:
                canon_author = None
            if canon_author is None:
                canon_author = next((m.author for m in [best, *members] if m.author), None)

            raw_texts: list[str] = []
            frame_indices: list[int] = []
            for member in members:
                for rt in member.raw_texts:
                    if rt and rt not in raw_texts:
                        raw_texts.append(rt)
                for fi in member.frame_indices:
                    if fi not in frame_indices:
                        frame_indices.append(fi)
            frame_indices.sort()

            max_h_px = max((m.spine_height_px for m in members), default=0)
            max_w_px = max((m.spine_width_px for m in members), default=0)
            conf_raw = group.get("confidence")
            try:
                conf = max(0.0, min(1.0, float(conf_raw))) if conf_raw is not None else best.confidence
            except (TypeError, ValueError):
                conf = best.confidence
            conf = max(conf, max(m.confidence for m in members))

            merged_books.append(
                TrackedBook(
                    book_id="",
                    title=canon_title,
                    author=canon_author,
                    raw_texts=raw_texts,
                    spine_height_px=max_h_px,
                    spine_width_px=max_w_px,
                    spine_height_cm=next((m.spine_height_cm for m in members if m.spine_height_cm), None),
                    spine_width_cm=next((m.spine_width_cm for m in members if m.spine_width_cm), None),
                    measurement_confidence=next((m.measurement_confidence for m in members if m.measurement_confidence), None),
                    isbn=next((m.isbn for m in members if m.isbn), None),
                    replacement_value=best.replacement_value,
                    currency=best.currency,
                    price_source=best.price_source,
                    price_source_url=best.price_source_url,
                    price_retrieved_at=best.price_retrieved_at,
                    price_confidence=best.price_confidence,
                    frame_indices=frame_indices,
                    confidence=round(conf, 3),
                    times_seen=sum(max(1, m.times_seen) for m in members),
                )
            )

        for idx, book in enumerate(current):
            if idx not in used_indices:
                merged_books.append(book)

        for seq, book in enumerate(merged_books, start=1):
            book.book_id = f"book_{seq:03d}"

        self.books = merged_books
        self._next_id = len(merged_books) + 1
        merged_away = before_count - len(merged_books)
        if merged_away > 0:
            logger.info(
                "Consolidated inventory from %d candidate(s) down to %d unique book(s)",
                before_count,
                len(merged_books),
            )
        return merged_away

    def get_inventory(self) -> list[TrackedBook]:
        """Return all tracked books sorted by book_id."""
        return sorted(self.books, key=lambda b: b.book_id)

    def get_count(self) -> int:
        """Return the number of unique books tracked."""
        return len(self.books)

    def to_session_dicts(self) -> list[dict[str, Any]]:
        """Serialize tracked books for session state and WebSocket payloads."""
        return [book.to_dict() for book in self.get_inventory()]

    def get_summary(self) -> str:
        """Return a human-readable summary suitable for the voice agent."""
        inventory = self.get_inventory()
        total_detections = sum(book.times_seen for book in inventory)
        if not inventory:
            return "No books detected yet."
        sample_titles = ", ".join(book.title for book in inventory[:5])
        ellipsis = "..." if len(inventory) > 5 else ""
        return (
            f"Found {len(inventory)} unique book(s) across {total_detections} detection(s). "
            f"Top titles: {sample_titles}{ellipsis}"
        )


__all__ = ["BookTracker", "TrackedBook"]
