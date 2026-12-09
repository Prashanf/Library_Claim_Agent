# Copyright (c) 2026 Prashant Sharma. All rights reserved.
# Licensed under Evaluation License — see LICENSE file.
# This code may not be used, copied, or incorporated into any product
# without written permission from the author.

"""
Generate human-readable HTML report from claim_packet.json.

Usage:
    python generate_report.py claim_packet.json --output report.html
"""

from __future__ import annotations

import argparse
import html
import json


def load_packet(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def generate_html_report(packet: dict) -> str:
    """Generate a standalone, escaped HTML adjuster report from claim_packet.json."""
    summary = packet.get("summary", {})
    room = packet.get("room", {})
    books = packet.get("books", [])
    non_books = packet.get("non_book_items", [])
    issues = packet.get("validation", {}).get("issues", [])
    meta = packet.get("metadata", {})
    stats = meta.get("processing_stats", {})

    book_rows = "\n".join(
        f"<tr><td>{i}</td><td>{html.escape(str(b.get('title', '')))}</td>"
        f"<td>{html.escape(str(b.get('author') or '—'))}</td>"
        f"<td>{b.get('spine_height_cm', 0):.2f} &times; {b.get('spine_width_cm', 0):.2f} cm</td>"
        f"<td>${float(b.get('replacement_value') or 0):.2f}</td>"
        f"<td>{html.escape(str(b.get('price_source', 'estimated')))}</td></tr>"
        for i, b in enumerate(books, 1)
    )
    non_book_rows = "\n".join(
        f"<tr><td>{i}</td><td>{html.escape(str(nb.get('description', '')))}</td>"
        f"<td>{html.escape(str(nb.get('category', '')))} / {html.escape(str(nb.get('sub_type', '')))}</td>"
        f"<td>{html.escape(str(nb.get('location_description', '—')))}</td>"
        f"<td>${float(nb.get('estimated_value') or 0):.2f}</td></tr>"
        for i, nb in enumerate(non_books, 1)
    )
    issue_rows = "\n".join(
        f"<tr><td>{html.escape(str(iss.get('severity', 'warning')))}</td>"
        f"<td>{html.escape(str(iss.get('book_title') or iss.get('field', '—')))}</td>"
        f"<td>{html.escape(str(iss.get('message', '')))}</td></tr>"
        for iss in issues
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Library Claim Report — {html.escape(str(packet.get('claim_id', '')))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 2rem auto; max-width: 980px; color: #1f2937; line-height: 1.5; padding: 0 1rem; }}
  h1, h2 {{ color: #111827; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; margin: 1rem 0 2rem; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 0.85rem; }}
  .card small {{ color: #64748b; display: block; }}
  .card strong {{ font-size: 1.25rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0 2rem; font-size: 0.92rem; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 0.5rem 0.65rem; text-align: left; }}
  th {{ background: #f1f5f9; }}
</style>
</head>
<body>
  <h1>Library Contents Claim Report</h1>
  <p><strong>Claim ID:</strong> {html.escape(str(packet.get('claim_id', '')))} |
     <strong>Generated:</strong> {html.escape(str(packet.get('generated_at', '')))} |
     <strong>Calibration:</strong> {html.escape(str(summary.get('calibration_method', 'N/A')))}
     ({float(summary.get('calibration_confidence') or 0) * 100:.0f}% conf)</p>

  <div class="grid">
    <div class="card"><small>Total Books</small><strong>{summary.get('total_books', len(books))}</strong></div>
    <div class="card"><small>Book Replacement Total</small><strong>${float(summary.get('total_book_value_usd') or 0):.2f}</strong></div>
    <div class="card"><small>Non-Book Items ({summary.get('total_non_book_items', len(non_books))})</small><strong>${float(summary.get('total_non_book_value_usd') or 0):.2f}</strong></div>
    <div class="card"><small>Total Claim Value</small><strong>${float(summary.get('total_claim_value_usd') or 0):.2f}</strong></div>
    <div class="card"><small>Sweep Duration</small><strong>{float(summary.get('sweep_duration_seconds') or 0):.1f}s</strong></div>
    <div class="card"><small>Overall Confidence</small><strong>{float(summary.get('overall_confidence') or 0) * 100:.0f}%</strong></div>
  </div>

  <h2>Room Measurements</h2>
  <table>
    <tr><th>Floor Area</th><th>Wall Area</th><th>Ceiling Height</th><th>Width &times; Depth</th><th>Method</th></tr>
    <tr>
      <td>{float(room.get('floor_area_m2') or 0):.2f} m&sup2;</td>
      <td>{float(room.get('wall_area_m2') or 0):.2f} m&sup2;</td>
      <td>{float(room.get('ceiling_height_m') or 0):.2f} m</td>
      <td>{float(room.get('room_width_m') or 0):.2f} &times; {float(room.get('room_depth_m') or 0):.2f} m</td>
      <td>{html.escape(str(room.get('estimation_method', '')))} ({float(room.get('confidence') or 0) * 100:.0f}% conf)</td>
    </tr>
  </table>

  <h2>Books ({len(books)})</h2>
  <table>
    <tr><th>#</th><th>Title</th><th>Author</th><th>Spine (H &times; W)</th><th>Value</th><th>Source</th></tr>
    {book_rows}
  </table>

  <h2>Non-Book Items ({len(non_books)})</h2>
  <table>
    <tr><th>#</th><th>Description</th><th>Category</th><th>Location</th><th>Est. Value</th></tr>
    {non_book_rows}
  </table>

  <h2>Validation Issues ({len(issues)})</h2>
  <table>
    <tr><th>Severity</th><th>Item</th><th>Message</th></tr>
    {issue_rows}
  </table>

  <h2>Metadata</h2>
  <p>Live model: <code>{html.escape(str(meta.get('live_model', '')))}</code> |
     Flash model: <code>{html.escape(str(meta.get('flash_model', '')))}</code> |
     Spines detected: {stats.get('total_spines_detected', 0)} &rarr; Unique: {stats.get('unique_books_after_dedup', len(books))}</p>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate claim report from packet")
    parser.add_argument("packet", help="Path to claim_packet.json")
    parser.add_argument("--output", "-o", default="report.html", help="Output HTML path")
    args = parser.parse_args()

    packet = load_packet(args.packet)
    html = generate_html_report(packet)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html or "")

    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
