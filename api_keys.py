# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Shared Gemini API key rotation pool and model/quota fallback runner."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Any

from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

DEFAULT_FALLBACK_FLASH_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
)

RETRYABLE_ERROR_MARKERS = (
    "429",
    "503",
    "504",
    "404",
    "RESOURCE_EXHAUSTED",
    "DEADLINE_EXCEEDED",
    "UNAVAILABLE",
)

RATE_LIMIT_ERROR_MARKERS = ("429", "RESOURCE_EXHAUSTED")

_lock = threading.Lock()
_rotation_index = 0
_cooldown_until: dict[str, float] = {}
_client_cache: dict[tuple[str, int], genai.Client] = {}


def get_configured_api_keys() -> list[str]:
    """Return deduplicated API keys configured via GOOGLE_API_KEYS / GOOGLE_API_KEY / GEMINI_API_KEY."""
    keys: list[str] = []
    raw_multi = os.getenv("GOOGLE_API_KEYS", "")
    if raw_multi:
        for part in raw_multi.split(","):
            cleaned = part.strip().strip('"').strip("'")
            if cleaned and cleaned not in keys:
                keys.append(cleaned)
    for env_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        val = os.getenv(env_name, "").strip().strip('"').strip("'")
        if val and val not in keys:
            keys.append(val)
    return keys


def has_configured_api_key() -> bool:
    return bool(get_configured_api_keys())


def clear_key_state() -> None:
    """Reset rotation counter, cooldowns, and cached clients (used in tests)."""
    global _rotation_index
    with _lock:
        _rotation_index = 0
        _cooldown_until.clear()
        _client_cache.clear()


def mark_rate_limited(api_key: str | None, cooldown_seconds: float = 60.0) -> None:
    """Temporarily cool down an env key after a 429 quota response."""
    if not api_key:
        return
    with _lock:
        _cooldown_until[api_key] = time.monotonic() + cooldown_seconds


def get_next_api_key(*, prefer_healthy: bool = True) -> str | None:
    """Select the next API key in round-robin order, skipping cooled-down keys when possible."""
    keys = get_configured_api_keys()
    if not keys:
        return None
    now = time.monotonic()
    with _lock:
        global _rotation_index
        n = len(keys)
        if prefer_healthy:
            for offset in range(n):
                idx = (_rotation_index + offset) % n
                candidate = keys[idx]
                if _cooldown_until.get(candidate, 0.0) <= now:
                    _rotation_index = (idx + 1) % n
                    return candidate
        # All keys cooled down (or prefer_healthy=False): advance normally
        idx = _rotation_index % n
        _rotation_index = (idx + 1) % n
        return keys[idx]


def get_client_for_key(api_key: str | None, *, timeout_ms: int = 25_000) -> genai.Client:
    """Return a cached genai.Client bound to a specific API key."""
    if not api_key:
        if os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
            os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]
        cache_key = ("__default__", timeout_ms)
        with _lock:
            client = _client_cache.get(cache_key)
            if client is None:
                client = genai.Client(http_options=types.HttpOptions(timeout=timeout_ms))
                _client_cache[cache_key] = client
            return client

    cache_key = (api_key, timeout_ms)
    with _lock:
        client = _client_cache.get(cache_key)
        if client is None:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
            _client_cache[cache_key] = client
        return client


def get_rotating_client(*, timeout_ms: int = 25_000) -> tuple[genai.Client, str | None]:
    """Return the next round-robin client from configured env keys."""
    key = get_next_api_key(prefer_healthy=True)
    return get_client_for_key(key, timeout_ms=timeout_ms), key


def is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    err_text = str(exc)
    if any(marker in err_text for marker in RETRYABLE_ERROR_MARKERS):
        return True
    lowered = err_text.lower()
    return "timeout" in lowered or "timed out" in lowered


def is_rate_limit_error(exc: Exception) -> bool:
    err_text = str(exc)
    return any(marker in err_text for marker in RATE_LIMIT_ERROR_MARKERS)


async def generate_with_fallback(
    models_to_try: list[str],
    contents: list[Any],
    config: types.GenerateContentConfig,
    *,
    explicit_client: genai.Client | None = None,
    timeout_ms: int = 25_000,
    request_timeout_s: float | None = None,
    op_name: str = "Gemini",
) -> tuple[str, str]:
    """
    Execute aio.models.generate_content across model fallback chain (and rotated env keys).

    When explicit_client is provided (e.g., user-entered API key or test mock), ONLY that
    client is used across models_to_try so user-key precedence is strictly preserved.
    """
    env_keys = get_configured_api_keys() if explicit_client is None else []
    last_exc: Exception | None = None

    for model_idx, candidate_model in enumerate(models_to_try):
        if explicit_client is not None:
            key_attempts: list[tuple[genai.Client, str | None]] = [(explicit_client, None)]
        elif env_keys:
            # Try rotated healthy key first; on 429, rotate across remaining env keys once each
            first_key = get_next_api_key(prefer_healthy=True)
            ordered = [first_key] + [k for k in env_keys if k != first_key]
            key_attempts = [
                (get_client_for_key(k, timeout_ms=timeout_ms), k) for k in ordered if k
            ]
        else:
            key_attempts = [(get_client_for_key(None, timeout_ms=timeout_ms), None)]

        for attempt_idx, (active_client, used_key) in enumerate(key_attempts):
            try:
                coro = active_client.aio.models.generate_content(
                    model=candidate_model,
                    contents=contents,
                    config=config,
                )
                response = (
                    await asyncio.wait_for(coro, timeout=request_timeout_s)
                    if request_timeout_s
                    else await coro
                )
                return response.text or "", candidate_model
            except Exception as exc:
                last_exc = exc
                if is_rate_limit_error(exc) and used_key is not None:
                    mark_rate_limited(used_key)
                    if attempt_idx + 1 < len(key_attempts):
                        logger.warning(
                            "%s rate-limited on %s; rotating to next API key",
                            op_name,
                            candidate_model,
                        )
                        continue
                if is_retryable_error(exc) and model_idx + 1 < len(models_to_try):
                    logger.warning(
                        "%s model %s unavailable (%s); falling back to %s",
                        op_name,
                        candidate_model,
                        type(exc).__name__,
                        models_to_try[model_idx + 1],
                    )
                    break
                raise

    if last_exc is not None:
        raise last_exc
    return "", models_to_try[0] if models_to_try else ""


__all__ = [
    "DEFAULT_FALLBACK_FLASH_MODELS",
    "RATE_LIMIT_ERROR_MARKERS",
    "RETRYABLE_ERROR_MARKERS",
    "clear_key_state",
    "generate_with_fallback",
    "get_client_for_key",
    "get_configured_api_keys",
    "get_next_api_key",
    "get_rotating_client",
    "has_configured_api_key",
    "is_rate_limit_error",
    "is_retryable_error",
    "mark_rate_limited",
]
