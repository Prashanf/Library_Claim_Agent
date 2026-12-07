# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Book replacement pricing via Open Library, Google Books, and deterministic estimation."""

from __future__ import annotations

# TODO: Replace [AUTHOR_EMAIL] before submission
__author__ = "Prashant Sharma"
__author_email__ = "[AUTHOR_EMAIL]"
__submission__ = "cozmo-ai-library-claim-agent-dec-2026"

import asyncio
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import urlencode

import aiohttp

logger = logging.getLogger(__name__)

OPEN_LIBRARY_SEARCH = "https://openlibrary.org/search.json"
OPEN_LIBRARY_WORKS = "https://openlibrary.org/works/{}/editions.json"
GOOGLE_BOOKS_API = "https://www.googleapis.com/books/v1/volumes"

REQUEST_TIMEOUT_SECONDS = 10

CURRENCY_TO_USD: dict[str, float] = {
    "USD": 1.0,
    "GBP": 1.27,
    "EUR": 1.09,
    "CAD": 0.74,
    "AUD": 0.65,
}


@dataclass
class PriceResult:
    """Sourced or deterministically estimated replacement value for a book."""

    price: float
    currency: str = "USD"
    source: str = ""  # "open_library", "google_books", "estimated"
    source_url: str = ""
    isbn: str | None = None
    confidence: float = 0.0
    retrieved_at: str = ""


@dataclass
class PriceCache:
    """Cache prices by ISBN and normalized title+author to avoid redundant lookups."""

    _by_isbn: dict[str, PriceResult] = field(default_factory=dict)
    _by_title_author: dict[str, PriceResult] = field(default_factory=dict)

    def _normalize_key(self, title: str, author: str | None) -> str:
        t = " ".join(title.lower().split())
        a = " ".join((author or "unknown").lower().split())
        return f"{t}|||{a}"

    def get(
        self, title: str, author: str | None = None, isbn: str | None = None
    ) -> PriceResult | None:
        if isbn and isbn in self._by_isbn:
            return self._by_isbn[isbn]
        key = self._normalize_key(title, author)
        return self._by_title_author.get(key)

    def put(self, title: str, author: str | None, result: PriceResult) -> None:
        key = self._normalize_key(title, author)
        self._by_title_author[key] = result
        if result.isbn:
            self._by_isbn[result.isbn] = result

    def clear(self) -> None:
        self._by_isbn.clear()
        self._by_title_author.clear()


_price_cache = PriceCache()


def clear_price_cache() -> None:
    """Clear the module-level price cache."""
    _price_cache.clear()


def _title_match_score(query_title: str, result_title: str) -> float:
    """Return fuzzy title match ratio in [0.0, 1.0]."""
    q = " ".join(query_title.lower().split())
    r = " ".join(result_title.lower().split())
    if not q or not r:
        return 0.0
    return SequenceMatcher(None, q, r).ratio()


def _convert_to_usd(amount: float, currency: str) -> tuple[float, str]:
    code = (currency or "USD").upper()
    rate = CURRENCY_TO_USD.get(code)
    if rate is not None:
        return round(amount * rate, 2), "USD"
    return round(amount, 2), code


def _new_http_session() -> aiohttp.ClientSession:
    return aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS),
        trust_env=True,
    )


async def lookup_open_library(
    title: str,
    author: str | None = None,
    *,
    session: aiohttp.ClientSession | None = None,
) -> PriceResult | None:
    """Search Open Library primarily to discover a matching ISBN."""
    if not title or not title.strip():
        return None

    params: dict[str, Any] = {"title": title.strip(), "limit": 5}
    if author and author.strip():
        params["author"] = author.strip()

    async def _run(http: aiohttp.ClientSession) -> PriceResult | None:
        try:
            async with http.get(OPEN_LIBRARY_SEARCH, params=params) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            logger.debug("Open Library request error for %r: %s", title, exc)
            return None

        if not isinstance(data, dict):
            return None
        docs = data.get("docs") or []
        if not isinstance(docs, list) or not docs:
            return None

        best_match: dict[str, Any] | None = None
        best_score = 0.0
        for doc in docs:
            if not isinstance(doc, dict):
                continue
            score = _title_match_score(title, str(doc.get("title") or ""))
            if score > best_score:
                best_score = score
                best_match = doc

        if best_score < 0.6 or not best_match:
            return None

        isbns = best_match.get("isbn") or []
        isbn_13 = None
        isbn_10 = None
        if isinstance(isbns, list):
            for raw_isbn in isbns:
                candidate = str(raw_isbn).strip()
                if len(candidate) == 13 and isbn_13 is None:
                    isbn_13 = candidate
                elif len(candidate) == 10 and isbn_10 is None:
                    isbn_10 = candidate

        isbn = isbn_13 or isbn_10
        if not isbn:
            return None

        query_url = f"{OPEN_LIBRARY_SEARCH}?{urlencode(params)}"
        return PriceResult(
            price=0.0,
            currency="USD",
            source="open_library",
            source_url=query_url,
            isbn=isbn,
            confidence=0.0,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
        )

    if session is not None:
        return await _run(session)
    async with _new_http_session() as own_session:
        return await _run(own_session)


async def lookup_google_books(
    title: str,
    author: str | None = None,
    isbn: str | None = None,
    *,
    session: aiohttp.ClientSession | None = None,
) -> PriceResult | None:
    """Query Google Books API for list/retail replacement price."""
    if not isbn and (not title or not title.strip()):
        return None

    if isbn:
        query = f"isbn:{isbn.strip()}"
    else:
        query = f"intitle:{title.strip()}"
        if author and author.strip():
            query += f"+inauthor:{author.strip()}"

    params: dict[str, Any] = {"q": query, "maxResults": 3}
    api_key = os.environ.get("GOOGLE_BOOKS_API_KEY", "").strip()
    if api_key:
        params["key"] = api_key

    async def _run(http: aiohttp.ClientSession) -> PriceResult | None:
        data: dict[str, Any] | None = None
        for attempt in range(2):
            try:
                async with http.get(GOOGLE_BOOKS_API, params=params) as resp:
                    if resp.status == 429 and attempt == 0:
                        logger.warning("Google Books HTTP 429 for %r; retrying in 2s", query)
                        await asyncio.sleep(2.0)
                        continue
                    if resp.status != 200:
                        return None
                    data = await resp.json()
                    break
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                logger.debug("Google Books request error for %r: %s", query, exc)
                return None

        if not isinstance(data, dict):
            return None
        items = data.get("items") or []
        if not isinstance(items, list) or not items:
            return None

        best_item: dict[str, Any] | None = None
        if isbn:
            best_item = items[0] if isinstance(items[0], dict) else None
        else:
            best_score = 0.0
            for item in items:
                if not isinstance(item, dict):
                    continue
                vol = item.get("volumeInfo") or {}
                score = _title_match_score(title, str(vol.get("title") or ""))
                if score > best_score:
                    best_score = score
                    best_item = item
            if best_score < 0.6:
                return None

        if not best_item:
            return None

        vol_info = best_item.get("volumeInfo") or {}
        sale_info = best_item.get("saleInfo") or {}
        saleability = str(sale_info.get("saleability") or "")
        if saleability in {"NOT_FOR_SALE", "FREE"}:
            return None

        raw_amount = 0.0
        raw_currency = "USD"
        list_price = sale_info.get("listPrice") or {}
        retail_price = sale_info.get("retailPrice") or {}

        if isinstance(list_price, dict) and list_price.get("amount"):
            raw_amount = float(list_price["amount"])
            raw_currency = str(list_price.get("currencyCode") or "USD")
        elif isinstance(retail_price, dict) and retail_price.get("amount"):
            raw_amount = float(retail_price["amount"])
            raw_currency = str(retail_price.get("currencyCode") or "USD")

        if raw_amount <= 0:
            return None

        price_usd, final_currency = _convert_to_usd(raw_amount, raw_currency)

        found_isbn = isbn
        if not found_isbn:
            identifiers = vol_info.get("industryIdentifiers") or []
            if isinstance(identifiers, list):
                for ident in identifiers:
                    if not isinstance(ident, dict):
                        continue
                    if ident.get("type") == "ISBN_13":
                        found_isbn = str(ident.get("identifier") or "").strip() or None
                        break
                    if ident.get("type") == "ISBN_10" and not found_isbn:
                        found_isbn = str(ident.get("identifier") or "").strip() or None

        public_url = f"{GOOGLE_BOOKS_API}?{urlencode({'q': query, 'maxResults': 3})}"
        return PriceResult(
            price=price_usd,
            currency=final_currency,
            source="google_books",
            source_url=public_url,
            isbn=found_isbn,
            confidence=0.9 if isbn else 0.75,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
        )

    if session is not None:
        return await _run(session)
    async with _new_http_session() as own_session:
        return await _run(own_session)


def estimate_price(
    title: str,
    author: str | None = None,
    spine_height_cm: float | None = None,
    spine_width_cm: float | None = None,
) -> PriceResult:
    """Deterministic price estimation based on physical spine dimensions (no LLM)."""
    _ = (title, author)
    book_format = "paperback"
    if spine_height_cm and spine_height_cm > 28:
        book_format = "large_format"
    elif spine_height_cm and spine_height_cm > 23:
        if spine_width_cm and spine_width_cm > 2.5:
            book_format = "hardcover"

    base_prices = {
        "paperback": 14.99,
        "hardcover": 27.99,
        "large_format": 35.00,
    }
    price = base_prices[book_format]

    estimated_pages = spine_width_cm * 100 if spine_width_cm else 300
    if estimated_pages < 200:
        price *= 0.8
    elif estimated_pages > 600:
        price *= 1.3
    elif estimated_pages > 400:
        price *= 1.15

    price = round(price) - 0.01
    if price < 5.99:
        price = 5.99

    return PriceResult(
        price=round(price, 2),
        currency="USD",
        source="estimated",
        source_url="",
        isbn=None,
        confidence=0.4,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
    )


async def price_book(
    title: str,
    author: str | None = None,
    spine_height_cm: float | None = None,
    spine_width_cm: float | None = None,
    *,
    session: aiohttp.ClientSession | None = None,
) -> PriceResult:
    """Price one book using cache -> Open Library (ISBN) -> Google Books -> deterministic estimate."""
    cached = _price_cache.get(title, author)
    if cached and cached.price > 0:
        return cached

    isbn: str | None = None

    async def _resolve(http: aiohttp.ClientSession) -> PriceResult:
        nonlocal isbn
        try:
            ol_result = await lookup_open_library(title, author, session=http)
            if ol_result and ol_result.isbn:
                isbn = ol_result.isbn
        except Exception as exc:
            logger.warning("Open Library lookup failed for %r: %s", title, exc)

        if isbn:
            cached_by_isbn = _price_cache.get(title, author, isbn=isbn)
            if cached_by_isbn and cached_by_isbn.price > 0:
                return cached_by_isbn

        # Try Google Books with ISBN first, then fall back to title+author if that edition lacks pricing
        for query_isbn in ([isbn, None] if isbn else [None]):
            try:
                gb_result = await lookup_google_books(
                    title, author, isbn=query_isbn, session=http
                )
                if gb_result and gb_result.price > 0:
                    if not gb_result.isbn and isbn:
                        gb_result.isbn = isbn
                    _price_cache.put(title, author, gb_result)
                    return gb_result
            except Exception as exc:
                logger.warning("Google Books lookup failed for %r: %s", title, exc)

        estimate = estimate_price(title, author, spine_height_cm, spine_width_cm)
        if isbn:
            estimate.isbn = isbn
        _price_cache.put(title, author, estimate)
        return estimate

    if session is not None:
        return await _resolve(session)
    async with _new_http_session() as own_session:
        return await _resolve(own_session)


async def price_library(books: list[dict[str, Any]]) -> dict[str, Any]:
    """Concurrently price all books in the library (semaphore limit 5)."""
    if not books:
        return {
            "total_value": 0.0,
            "currency": "USD",
            "books_priced": 0,
            "books_estimated": 0,
            "books_api_priced": 0,
            "prices": [],
        }

    semaphore = asyncio.Semaphore(5)

    async with _new_http_session() as http_session:
        async def _price_one(book: dict[str, Any]) -> dict[str, Any]:
            async with semaphore:
                result = await price_book(
                    title=str(book.get("title") or ""),
                    author=book.get("author"),
                    spine_height_cm=book.get("spine_height_cm"),
                    spine_width_cm=book.get("spine_width_cm"),
                    session=http_session,
                )
                return {
                    "book_id": book.get("book_id"),
                    "title": book.get("title"),
                    "price": result.price,
                    "currency": result.currency,
                    "source": result.source,
                    "source_url": result.source_url,
                    "isbn": result.isbn,
                    "confidence": result.confidence,
                    "retrieved_at": result.retrieved_at,
                }

        results = await asyncio.gather(
            *[_price_one(book) for book in books],
            return_exceptions=True,
        )

    prices: list[dict[str, Any]] = []
    total = 0.0
    api_count = 0
    est_count = 0

    for item in results:
        if isinstance(item, Exception):
            logger.error("Pricing failed for book: %s", item)
            continue
        prices.append(item)
        total += float(item["price"])
        if item["source"] == "estimated":
            est_count += 1
        else:
            api_count += 1

    return {
        "total_value": round(total, 2),
        "currency": "USD",
        "books_priced": len(prices),
        "books_estimated": est_count,
        "books_api_priced": api_count,
        "prices": prices,
    }


__all__ = [
    "CURRENCY_TO_USD",
    "GOOGLE_BOOKS_API",
    "OPEN_LIBRARY_SEARCH",
    "OPEN_LIBRARY_WORKS",
    "PriceCache",
    "PriceResult",
    "clear_price_cache",
    "estimate_price",
    "lookup_google_books",
    "lookup_open_library",
    "price_book",
    "price_library",
]
