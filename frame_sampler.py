# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""Automatic background frame capture and spine/OCR processing during camera sweeps."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Awaitable, Callable

logger = logging.getLogger(__name__)


class FrameSampler:
    """Captures frames at regular intervals during a camera sweep and processes them."""

    def __init__(self, interval_ms: int = 500, max_stored_frames: int = 180):
        self.interval_ms = interval_ms
        self.max_stored_frames = max_stored_frames
        self.is_active = False
        self._last_capture_time = 0.0
        self._frame_count = 0
        self.stored_frames: list[bytes] = []

    def should_capture(self) -> bool:
        """Return True when enough time has elapsed since the last captured frame."""
        now = time.time()
        if now - self._last_capture_time >= self.interval_ms / 1000.0:
            self._last_capture_time = now
            return True
        return False

    def start(self) -> None:
        """Start the frame sampler."""
        if not self.is_active:
            self.is_active = True
            self._last_capture_time = 0.0
            logger.info("Frame sampler started (interval=%dms)", self.interval_ms)

    def stop(self) -> None:
        """Stop the frame sampler."""
        if self.is_active:
            self.is_active = False
            logger.info("Frame sampler stopped after %d frames", self._frame_count)

    async def process_frame(
        self,
        frame_bytes: bytes,
        book_tracker,
        spine_detector: Callable[..., Awaitable[list]],
        ocr_pipeline: Callable[..., Awaitable],
        *,
        on_update: Callable[[dict], Awaitable[None]] | None = None,
    ) -> dict:
        """Run spine detection + OCR on a frame and update the BookTracker."""
        self._frame_count += 1
        frame_index = self._frame_count
        if len(self.stored_frames) >= self.max_stored_frames:
            self.stored_frames.pop(0)
        self.stored_frames.append(frame_bytes)

        new_books = 0
        new_titles: list[str] = []
        spines_detected = 0

        try:
            spines = await spine_detector(frame_bytes, frame_index=frame_index)
            spines_detected = len(spines)
            if spines:
                if getattr(ocr_pipeline, "__name__", "") == "identify_books_batch":
                    identifications = await ocr_pipeline([spine.raw_text for spine in spines])
                else:
                    identifications = await asyncio.gather(
                        *(ocr_pipeline(spine.raw_text) for spine in spines)
                    )
                for spine, ident in zip(spines, identifications):
                    tracked, is_new = book_tracker.add_detection(spine, ident)
                    if is_new:
                        new_books += 1
                        new_titles.append(tracked.title)

            summary = {
                "frame_index": frame_index,
                "spines_detected": spines_detected,
                "new_books": new_books,
                "total_books": book_tracker.get_count(),
                "titles": new_titles,
            }
            logger.info(
                "Processed frame %d: %d spine(s), %d new book(s), %d total",
                frame_index,
                spines_detected,
                new_books,
                summary["total_books"],
            )
            if on_update is not None:
                await on_update(summary)
            return summary
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Frame %d processing failed", frame_index)
            return {
                "frame_index": frame_index,
                "spines_detected": spines_detected,
                "new_books": 0,
                "total_books": book_tracker.get_count(),
                "titles": [],
            }


__all__ = ["FrameSampler"]
