# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Book title and author disambiguation from raw spine OCR text."""

from __future__ import annotations

import asyncio
import json
import logging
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

OCR_BATCH_PROMPT = """
Given this JSON list of raw texts read from book spines, identify each book:

{items_json}

Return a JSON array with one object per input item in the same order:
- index: integer matching the input item's index
- title: the most likely book title (properly capitalized)
- author: the author's name if identifiable (properly formatted, e.g., "J.K. Rowling"), or null
- confidence: your confidence from 0.0 to 1.0

Rules:
- Separate title from author name and exclude publisher names from the title
- Fix obvious OCR errors and use the canonical title when recognized
- If text is too garbled, return your best guess with low confidence

Return ONLY the JSON array, no other text.
""".strip()

OCR_IDENTIFICATION_PROMPT = """
Given this text read from a book spine, identify the book:

Spine text: "{raw_text}"

Return a JSON object with:
- title: the most likely book title (properly capitalized)
- author: the author's name if visible (properly formatted, e.g., "J.K. Rowling" not "JKROWLING"), or null if not identifiable
- confidence: your confidence from 0.0 to 1.0

Rules:
- Separate the title from the author name — spine text often runs them together
- Fix obvious OCR errors (e.g., "HARRY P0TTER" -> "Harry Potter")
- Properly capitalize the title (title case)
- If the text includes a publisher name, exclude it from the title
- If you recognize the book, use the canonical title
- If the text is too garbled to identify, return your best guess with low confidence

Return ONLY the JSON object, no other text.
""".strip()

_title_cache: dict[str, BookIdentification] = {}
_CLIENT: genai.Client | None = None


def _get_client() -> genai.Client:
    client, _ = get_rotating_client(timeout_ms=20_000)
    return client


def _candidate_models(primary_override: str | None = None) -> list[str]:
    primary = primary_override or os.getenv("LIBRARY_FLASH_MODEL", FLASH_MODEL_ID)
    models = [primary]
    for fallback in FALLBACK_FLASH_MODELS:
        if fallback not in models:
            models.append(fallback)
    return models


async def _generate_json(
    prompt: str,
    client: genai.Client | None,
    model_id: str | None = None,
) -> str:
    models_to_try = (
        [model_id or os.getenv("LIBRARY_FLASH_MODEL", FLASH_MODEL_ID)]
        if client is not None and model_id is None
        else _candidate_models(model_id)
    )
    contents = [types.Part(text=prompt)]
    config = types.GenerateContentConfig(response_mime_type="application/json")
    raw_text, _ = await generate_with_fallback(
        models_to_try,
        contents,
        config,
        explicit_client=client,
        timeout_ms=20_000,
        request_timeout_s=23.0,
        op_name="OCR",
    )
    return raw_text


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _normalize_for_cache(text: str) -> str:
    """Normalize text for cache lookup — lowercase, strip whitespace, remove punctuation."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _safe_confidence(value: Any, default: float = 0.0) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def clear_title_cache() -> None:
    """Clear the in-memory OCR identification cache."""
    _title_cache.clear()


@dataclass
class BookIdentification:
    """Cleaned book title and author identified from raw spine text."""

    title: str
    author: str | None = None
    raw_text: str = ""
    confidence: float = 0.0


def parse_identification_json(raw_response: str, raw_text: str) -> BookIdentification:
    """Parse Gemini Flash JSON object into a BookIdentification instance."""
    fallback_title = re.sub(r"\s+", " ", raw_text).strip() or "Unreadable Spine"
    if not raw_response or not raw_response.strip():
        return BookIdentification(title=fallback_title, author=None, raw_text=raw_text, confidence=0.1)

    cleaned = _strip_markdown_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("Malformed OCR identification JSON for %r: %s", raw_text[:60], exc)
        return BookIdentification(title=fallback_title, author=None, raw_text=raw_text, confidence=0.1)

    if isinstance(parsed, list) and parsed:
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        return BookIdentification(title=fallback_title, author=None, raw_text=raw_text, confidence=0.1)

    title = str(parsed.get("title") or "").strip() or fallback_title
    raw_author = parsed.get("author")
    author = str(raw_author).strip() if raw_author is not None else None
    if author in {"", "null", "None", "N/A", "unknown"}:
        author = None
    return BookIdentification(
        title=title,
        author=author,
        raw_text=raw_text,
        confidence=_safe_confidence(parsed.get("confidence"), 0.5),
    )


async def identify_book(
    raw_text: str,
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> BookIdentification:
    """Send raw spine text to Gemini Flash (with cache) to extract clean title and author."""
    cleaned_raw = re.sub(r"\s+", " ", raw_text or "").strip()
    if not cleaned_raw:
        return BookIdentification(title="Unreadable Spine", author=None, raw_text="", confidence=0.0)

    cache_key = _normalize_for_cache(cleaned_raw)
    if cache_key and cache_key in _title_cache:
        cached = _title_cache[cache_key]
        return BookIdentification(
            title=cached.title,
            author=cached.author,
            raw_text=cleaned_raw,
            confidence=cached.confidence,
        )

    prompt = OCR_IDENTIFICATION_PROMPT.format(raw_text=cleaned_raw.replace('"', '\\"'))
    try:
        response_text = await _generate_json(prompt, client, model_id=model_id)
        ident = parse_identification_json(response_text, cleaned_raw)
    except Exception:
        logger.exception("OCR identification failed for %r", cleaned_raw[:60])
        ident = BookIdentification(title=cleaned_raw, author=None, raw_text=cleaned_raw, confidence=0.1)

    if cache_key and ident.confidence > 0.1:
        _title_cache[cache_key] = ident
    return ident


def _parse_batch_json(raw_response: str, items: list[tuple[int, str, str]]) -> dict[str, BookIdentification] | None:
    if not raw_response or not raw_response.strip():
        return None
    cleaned = _strip_markdown_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None

    by_index = {idx: (key, raw_text) for idx, key, raw_text in items}
    resolved: dict[str, BookIdentification] = {}
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("index")
        if idx not in by_index:
            continue
        key, raw_text = by_index[idx]
        title = str(entry.get("title") or "").strip() or raw_text
        raw_author = entry.get("author")
        author = str(raw_author).strip() if raw_author is not None else None
        if author in {"", "null", "None", "N/A", "unknown"}:
            author = None
        ident = BookIdentification(
            title=title,
            author=author,
            raw_text=raw_text,
            confidence=_safe_confidence(entry.get("confidence"), 0.5),
        )
        if key and ident.confidence > 0.1:
            _title_cache[key] = ident
        resolved[key] = ident
    return resolved


async def identify_books_batch(
    raw_texts: list[str],
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> list[BookIdentification]:
    """Identify multiple spine texts with cache deduplication and batched Flash calls."""
    if not raw_texts:
        return []

    ordered_keys: list[tuple[str, str]] = []
    uncached: list[tuple[int, str, str]] = []
    seen_uncached: set[str] = set()

    for text in raw_texts:
        cleaned = re.sub(r"\s+", " ", text or "").strip()
        key = _normalize_for_cache(cleaned)
        ordered_keys.append((key, cleaned))
        if key and key not in _title_cache and key not in seen_uncached:
            seen_uncached.add(key)
            uncached.append((len(uncached), key, cleaned))

    if len(uncached) == 1:
        await identify_book(uncached[0][2], model_id=model_id, client=client)
    elif len(uncached) > 1:
        chunk_size = 25
        for start in range(0, len(uncached), chunk_size):
            chunk = [(i - start, k, txt) for i, (_, k, txt) in enumerate(uncached[start : start + chunk_size], start)]
            payload = json.dumps(
                [{"index": idx, "raw_text": txt} for idx, _k, txt in chunk],
                ensure_ascii=False,
            )
            prompt = OCR_BATCH_PROMPT.format(items_json=payload)
            resolved: dict[str, BookIdentification] | None = None
            try:
                raw_resp = await _generate_json(prompt, client, model_id=model_id)
                resolved = _parse_batch_json(raw_resp, chunk)
            except Exception:
                logger.exception("Batched OCR identification failed for chunk of %d", len(chunk))
            if resolved is None:
                await asyncio.gather(*(identify_book(txt, model_id=model_id, client=client) for _, _k, txt in chunk))

    results: list[BookIdentification] = []
    for key, cleaned in ordered_keys:
        if not cleaned:
            results.append(BookIdentification(title="Unreadable Spine", author=None, raw_text="", confidence=0.0))
        elif key in _title_cache:
            cached = _title_cache[key]
            results.append(
                BookIdentification(
                    title=cached.title,
                    author=cached.author,
                    raw_text=cleaned,
                    confidence=cached.confidence,
                )
            )
        else:
            results.append(BookIdentification(title=cleaned, author=None, raw_text=cleaned, confidence=0.1))
    return results


RECONCILE_LIST_PROMPT = """
These candidate book entries were collected across overlapping video frames of the SAME bookshelf sweep.
Clean and consolidate duplicate reads of the same physical book BEFORE final counting and pricing.

Candidate entries:
{items_json}

Return a JSON array of unique physical books, where each object has:
- canonical_title: clean, properly capitalized canonical book title
- canonical_author: clean author name(s), or null if unknown
- source_indices: array of integer `index` values from the input list that refer to this exact same physical book
- confidence: float from 0.0 to 1.0

Merge rules:
- MERGE entries when they are clearly the same physical book read slightly differently across frames:
  - Co-authors split across frames (combine them, e.g., "Shiv Aroor and Rahul Singh")
  - Minor author OCR typos on the same title (e.g., "Kaniyed" vs "Kanetkar", or Weir vs Thomas on "Thomas' Calculus")
  - Slight OCR misspellings of the same spine (e.g., "Raagav" or "Kaavan" for "Raavan")
  - Hindi / Devanagari OCR spelling variations of the same title
  - Shortened title vs full title of the same book (e.g., "Complex Variable" and "A Textbook of Functions of a Complex Variable" by the same author)
- DO NOT merge genuinely distinct books or different subjects (e.g., Physics vs Chemistry, Algebra vs Calculus, Volume 1 vs Volume 2).
- Every input index from 0 to N-1 MUST appear in exactly one group's `source_indices`.

Return ONLY the JSON array, no other text.
""".strip()


async def reconcile_book_list(
    books: list[Any],
    *,
    model_id: str | None = None,
    client: genai.Client | None = None,
) -> list[dict[str, Any]] | None:
    """Run one single batched Gemini Flash pass to merge duplicate OCR entries across frames."""
    if len(books) < 2:
        return None

    items = []
    for idx, b in enumerate(books):
        title = getattr(b, "title", None) if not isinstance(b, dict) else b.get("title")
        author = getattr(b, "author", None) if not isinstance(b, dict) else b.get("author")
        raw_texts = getattr(b, "raw_texts", None) if not isinstance(b, dict) else b.get("raw_texts")
        times_seen = getattr(b, "times_seen", 1) if not isinstance(b, dict) else b.get("times_seen", 1)
        items.append(
            {
                "index": idx,
                "title": str(title or ""),
                "author": author,
                "raw_texts": list(raw_texts or [])[:3],
                "times_seen": int(times_seen or 1),
            }
        )

    prompt = RECONCILE_LIST_PROMPT.format(
        items_json=json.dumps(items, ensure_ascii=False),
    )
    try:
        raw_resp = await _generate_json(prompt, client, model_id=model_id)
    except Exception as exc:
        logger.warning("Book list reconciliation skipped (%s)", type(exc).__name__)
        return None

    cleaned = _strip_markdown_fences(raw_resp)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Malformed JSON from book list reconciliation")
        return None

    if not isinstance(parsed, list):
        return None
    valid = [entry for entry in parsed if isinstance(entry, dict) and isinstance(entry.get("source_indices"), list)]
    return valid or None


__all__ = [
    "BookIdentification",
    "FLASH_MODEL_ID",
    "OCR_IDENTIFICATION_PROMPT",
    "_normalize_for_cache",
    "clear_title_cache",
    "identify_book",
    "identify_books_batch",
    "parse_identification_json",
    "reconcile_book_list",
]
