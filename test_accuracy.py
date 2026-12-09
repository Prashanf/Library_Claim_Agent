# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""
Accuracy scoring: compares claim_packet.json against ground_truth.json.

Pass bars (from assignment):
- Book count: within 5% of true count
- Title identification: >=70% correct, <=3% confidently wrong
- Spine dimensions: within 15% on 20-spine sample
- Book prices: within 25% on 15-book sample
- Non-book items: >=80% found with correct category
- Floor area: within 10%
- Wall area: within 15%
- Time to packet: under 5 minutes (300s)

Usage:
    python test_accuracy.py ground_truth.json claim_packet.json
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

PASS_BARS = {
    "book_count_pct": 0.05,
    "title_correct_min": 0.70,
    "title_confidently_wrong_max": 0.03,
    "spine_dimension_pct": 0.15,
    "book_price_pct": 0.25,
    "non_book_recall_min": 0.80,
    "floor_area_pct": 0.10,
    "wall_area_pct": 0.15,
    "time_to_packet_max_s": 300.0,
}


@dataclass
class ScoreResult:
    metric: str
    expected: float
    actual: float
    pass_bar: str
    passed: bool
    detail: str = ""


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _normalize_text(text: str | None) -> str:
    """Normalize English/Unicode text for fuzzy matching."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower(), flags=re.UNICODE)
    return " ".join(cleaned.split())


def _text_similarity(a: str, b: str) -> float:
    """Return fuzzy similarity ratio with subset boost for shortened titles."""
    na, nb = _normalize_text(a), _normalize_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ratio = SequenceMatcher(None, na, nb).ratio()
    if len(na) >= 8 and len(nb) >= 8 and (na in nb or nb in na):
        ratio = max(ratio, 0.85)
    return ratio


def _find_best_match(
    query: str,
    candidates: list[dict[str, Any]],
    key: str = "title",
    threshold: float = 0.68,
) -> tuple[dict[str, Any] | None, float]:
    """Return best matching dict and similarity score above threshold."""
    best_item = None
    best_score = 0.0
    for item in candidates:
        score = _text_similarity(query, str(item.get(key, "")))
        if score > best_score:
            best_score = score
            best_item = item
    if best_score >= threshold:
        return best_item, best_score
    return None, best_score


def score_book_count(truth: dict, packet: dict) -> ScoreResult | None:
    """Book count within 5% of true count."""
    gt_count = float(truth.get("books", {}).get("total_count", 0) or 0)
    if gt_count <= 0:
        return None
    actual_count = float(packet.get("summary", {}).get("total_books", len(packet.get("books", []))))
    err = abs(actual_count - gt_count) / gt_count
    return ScoreResult(
        metric="Book Count",
        expected=round(gt_count, 2),
        actual=round(actual_count, 2),
        pass_bar=f"<= {PASS_BARS['book_count_pct'] * 100:.0f}% error",
        passed=err <= PASS_BARS["book_count_pct"],
        detail=f"relative error {err * 100:.2f}% ({int(actual_count)} vs {int(gt_count)})",
    )


def score_title_identification(truth: dict, packet: dict) -> ScoreResult | None:
    """At least 70% of human-legible spines correctly identified, <=3% confidently wrong."""
    gt_titles = [t for t in truth.get("books", {}).get("titles", []) if t.get("title")]
    if not gt_titles:
        return None
    pkt_books = [b for b in packet.get("books", []) if b.get("title")]

    matched = 0
    for gt_entry in gt_titles:
        match, _ = _find_best_match(gt_entry["title"], pkt_books, key="title", threshold=0.68)
        if match is not None:
            matched += 1

    confidently_wrong = 0
    for b in pkt_books:
        match, _ = _find_best_match(b["title"], gt_titles, key="title", threshold=0.68)
        conf = float(b.get("measurement_confidence") or b.get("ocr_confidence") or 0.0)
        if match is None and conf >= 0.75:
            confidently_wrong += 1

    recall = matched / len(gt_titles)
    wrong_rate = confidently_wrong / max(len(pkt_books), 1)
    passed = (
        recall >= PASS_BARS["title_correct_min"]
        and wrong_rate <= PASS_BARS["title_confidently_wrong_max"]
    )
    return ScoreResult(
        metric="Title Identification",
        expected=round(PASS_BARS["title_correct_min"] * 100, 1),
        actual=round(recall * 100, 1),
        pass_bar=f">= {PASS_BARS['title_correct_min'] * 100:.0f}% matched, <= {PASS_BARS['title_confidently_wrong_max'] * 100:.0f}% wrong",
        passed=passed,
        detail=f"{matched}/{len(gt_titles)} matched ({recall * 100:.1f}%), confidently wrong={confidently_wrong} ({wrong_rate * 100:.1f}%)",
    )


def score_spine_dimensions(truth: dict, packet: dict) -> ScoreResult | None:
    """Within 15% on spine measurement sample."""
    samples = [s for s in truth.get("spine_measurements", {}).get("sample", []) if s.get("title")]
    if not samples:
        return None
    pkt_books = packet.get("books", [])

    height_errs: list[float] = []
    width_errs: list[float] = []
    matched_count = 0
    for sample in samples:
        match, _ = _find_best_match(sample["title"], pkt_books, key="title", threshold=0.68)
        if match is None:
            continue
        matched_count += 1
        gt_h = float(sample.get("height_cm") or 0)
        gt_w = float(sample.get("thickness_cm") or 0)
        act_h = float(match.get("spine_height_cm") or 0)
        act_w = float(match.get("spine_width_cm") or 0)
        if gt_h > 0:
            height_errs.append(abs(act_h - gt_h) / gt_h)
        if gt_w > 0:
            width_errs.append(abs(act_w - gt_w) / gt_w)

    all_errs = height_errs + width_errs
    if not all_errs:
        return None
    mean_err = sum(all_errs) / len(all_errs)
    mean_h = sum(height_errs) / max(len(height_errs), 1)
    mean_w = sum(width_errs) / max(len(width_errs), 1)
    return ScoreResult(
        metric="Spine Dimensions",
        expected=round(PASS_BARS["spine_dimension_pct"] * 100, 1),
        actual=round(mean_err * 100, 2),
        pass_bar=f"<= {PASS_BARS['spine_dimension_pct'] * 100:.0f}% mean error",
        passed=mean_err <= PASS_BARS["spine_dimension_pct"],
        detail=f"{matched_count}/{len(samples)} spines matched; height err={mean_h * 100:.2f}%, width err={mean_w * 100:.2f}%",
    )


def score_book_prices(truth: dict, packet: dict) -> ScoreResult | None:
    """Within 25% on book price sample."""
    samples = [s for s in truth.get("price_checks", {}).get("sample", []) if s.get("title")]
    if not samples:
        return None
    pkt_books = packet.get("books", [])

    errs: list[float] = []
    for sample in samples:
        gt_price = float(sample.get("price") or 0)
        if gt_price <= 0:
            continue
        match, _ = _find_best_match(sample["title"], pkt_books, key="title", threshold=0.68)
        if match is None:
            continue
        act_price = float(match.get("replacement_value") or 0)
        errs.append(abs(act_price - gt_price) / gt_price)

    if not errs:
        return None
    mean_err = sum(errs) / len(errs)
    return ScoreResult(
        metric="Book Prices",
        expected=round(PASS_BARS["book_price_pct"] * 100, 1),
        actual=round(mean_err * 100, 2),
        pass_bar=f"<= {PASS_BARS['book_price_pct'] * 100:.0f}% mean error",
        passed=mean_err <= PASS_BARS["book_price_pct"],
        detail=f"{len(errs)}/{len(samples)} priced books matched; mean error {mean_err * 100:.2f}%",
    )


def score_non_book_items(truth: dict, packet: dict) -> ScoreResult | None:
    """At least 80% of items found with correct category."""
    gt_items = [i for i in truth.get("non_book_items", []) if i.get("description")]
    if not gt_items:
        return None
    pkt_items = packet.get("non_book_items", [])

    matched = 0
    for gt_item in gt_items:
        gt_cat = _normalize_text(gt_item.get("category"))
        same_cat = [p for p in pkt_items if _normalize_text(p.get("category")) == gt_cat]
        match, _ = _find_best_match(gt_item["description"], same_cat, key="description", threshold=0.60)
        if match is not None:
            matched += 1

    recall = matched / len(gt_items)
    return ScoreResult(
        metric="Non-Book Items",
        expected=round(PASS_BARS["non_book_recall_min"] * 100, 1),
        actual=round(recall * 100, 1),
        pass_bar=f">= {PASS_BARS['non_book_recall_min'] * 100:.0f}% recall",
        passed=recall >= PASS_BARS["non_book_recall_min"],
        detail=f"{matched}/{len(gt_items)} items matched with correct category ({recall * 100:.1f}%)",
    )


def score_floor_area(truth: dict, packet: dict) -> ScoreResult | None:
    """Within 10% of tape-measured floor area."""
    gt_area = float(truth.get("room", {}).get("floor_area_m2", 0) or 0)
    if gt_area <= 0:
        return None
    act_area = float(packet.get("summary", {}).get("floor_area_m2", 0) or 0)
    err = abs(act_area - gt_area) / gt_area
    return ScoreResult(
        metric="Floor Area (m2)",
        expected=round(gt_area, 2),
        actual=round(act_area, 2),
        pass_bar=f"<= {PASS_BARS['floor_area_pct'] * 100:.0f}% error",
        passed=err <= PASS_BARS["floor_area_pct"],
        detail=f"relative error {err * 100:.2f}% ({act_area:.2f} vs {gt_area:.2f} m2)",
    )


def score_wall_area(truth: dict, packet: dict) -> ScoreResult | None:
    """Within 15% of tape-measured wall area."""
    gt_area = float(truth.get("room", {}).get("wall_area_m2", 0) or 0)
    if gt_area <= 0:
        return None
    act_area = float(packet.get("summary", {}).get("wall_area_m2", 0) or 0)
    err = abs(act_area - gt_area) / gt_area
    return ScoreResult(
        metric="Wall Area (m2)",
        expected=round(gt_area, 2),
        actual=round(act_area, 2),
        pass_bar=f"<= {PASS_BARS['wall_area_pct'] * 100:.0f}% error",
        passed=err <= PASS_BARS["wall_area_pct"],
        detail=f"relative error {err * 100:.2f}% ({act_area:.2f} vs {gt_area:.2f} m2)",
    )


def score_time_to_packet(packet: dict) -> ScoreResult | None:
    """Under 5 minutes after sweep ends."""
    summary = packet.get("summary", {})
    stats = packet.get("metadata", {}).get("processing_stats", {})
    elapsed = float(stats.get("post_sweep_seconds") or summary.get("sweep_duration_seconds") or 0)
    if elapsed <= 0:
        return None
    return ScoreResult(
        metric="Time to Packet (s)",
        expected=PASS_BARS["time_to_packet_max_s"],
        actual=round(elapsed, 2),
        pass_bar=f"<= {PASS_BARS['time_to_packet_max_s']:.0f}s",
        passed=elapsed <= PASS_BARS["time_to_packet_max_s"],
        detail=f"completed in {elapsed:.1f}s (< 300s target)",
    )


def run_all_scores(truth_path: str, packet_path: str) -> list[ScoreResult]:
    """Run all scoring functions and return implemented results."""
    truth = load_json(truth_path)
    packet = load_json(packet_path)

    scores = [
        score_book_count(truth, packet),
        score_title_identification(truth, packet),
        score_spine_dimensions(truth, packet),
        score_book_prices(truth, packet),
        score_non_book_items(truth, packet),
        score_floor_area(truth, packet),
        score_wall_area(truth, packet),
        score_time_to_packet(packet),
    ]
    return [s for s in scores if s is not None]


def print_report(scores: list[ScoreResult]) -> None:
    """Print a formatted scoring report."""
    print("\n" + "=" * 60)
    print("ACCURACY SCORING REPORT")
    print("=" * 60)

    if not scores:
        print("\nNo scoring checks implemented yet (skeleton placeholder).")
        print("=" * 60)
        return

    passed = sum(1 for s in scores if s.passed)
    total = len(scores)

    for s in scores:
        status = "PASS" if s.passed else "FAIL"
        print(f"\n[{status}] {s.metric}")
        print(f"  Expected: {s.expected}")
        print(f"  Actual:   {s.actual}")
        print(f"  Bar:      {s.pass_bar}")
        if s.detail:
            print(f"  Detail:   {s.detail}")

    print(f"\n{'=' * 60}")
    print(f"RESULT: {passed}/{total} pass bars met")
    print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python test_accuracy.py ground_truth.json claim_packet.json")
        sys.exit(1)

    scores = run_all_scores(sys.argv[1], sys.argv[2])
    print_report(scores)
