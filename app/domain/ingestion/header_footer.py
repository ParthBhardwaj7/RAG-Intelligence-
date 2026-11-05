"""Header and footer detection and removal for document parsing.

Identifies:
1. Standard page number markers (e.g., 'Page 1 of 10', '- 3 -', 'Page 5').
2. Recurring running headers and footers across multi-page documents
   (e.g., company names, report titles, confidentiality notices).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

_PAGE_NUM_PATTERNS = [
    re.compile(r"^\s*page\s+\d+\s*(of\s+\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-—]\s*\d+\s*[-—]\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
    re.compile(r"^\s*\[\s*\d+\s*\]\s*$"),
    re.compile(r"^\s*\d+\s*$"),
]


def is_page_number_line(line: str) -> bool:
    """Return True if line matches standard page-number formatting."""
    stripped = line.strip()
    if not stripped:
        return False
    return any(p.match(stripped) for p in _PAGE_NUM_PATTERNS)


def clean_page_headers_and_footers(
    page_texts: Sequence[str],
    *,
    min_pages_for_recurring: int = 3,
    recurring_threshold: float = 0.4,
) -> list[str]:
    """Remove header/footer lines and recurring artifacts across pages.

    Args:
        page_texts: List of text strings, one per page.
        min_pages_for_recurring: Minimum page count before statistical recurring line removal activates.
        recurring_threshold: Fraction of pages a top/bottom line must appear on to be deemed recurring.

    Returns:
        List of cleaned page text strings.
    """
    if not page_texts:
        return []

    split_pages = [text.splitlines() for text in page_texts]
    num_pages = len(split_pages)

    recurring_candidates: Counter[str] = Counter()

    if num_pages >= min_pages_for_recurring:
        for lines in split_pages:
            non_empty = [ln.strip() for ln in lines if ln.strip()]
            if non_empty:
                # Top candidate (first 2 lines)
                for top_ln in non_empty[:2]:
                    if len(top_ln) < 100 and not is_page_number_line(top_ln):
                        recurring_candidates[top_ln.lower()] += 1
                # Bottom candidate (last 2 lines)
                for btm_ln in non_empty[-2:]:
                    if len(btm_ln) < 100 and not is_page_number_line(btm_ln):
                        recurring_candidates[btm_ln.lower()] += 1

    recurring_phrases = {
        phrase
        for phrase, count in recurring_candidates.items()
        if (count / num_pages) >= recurring_threshold
    }

    cleaned_pages: list[str] = []

    for lines in split_pages:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if not non_empty:
            cleaned_pages.append("")
            continue

        cleaned_lines: list[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                cleaned_lines.append(line)
                continue

            # Check if it is a page number at top or bottom 3 lines
            is_edge = idx < 3 or idx >= (len(lines) - 3)
            if is_edge and is_page_number_line(stripped):
                continue

            # Check if it matches a recurring header/footer
            if is_edge and stripped.lower() in recurring_phrases:
                continue

            cleaned_lines.append(line)

        cleaned_pages.append("\n".join(cleaned_lines).strip())

    return cleaned_pages
