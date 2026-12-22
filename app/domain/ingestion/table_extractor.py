"""Table extraction using PyMuPDF (fitz) find_tables.

Preserves structured table data in Markdown format to prevent tabular numbers
and column relationships from getting corrupted into unstructured plain text.
"""

from __future__ import annotations

import fitz


def extract_tables_as_markdown(page: fitz.Page) -> list[dict]:
    """Extract all detected tables from a PyMuPDF page as structured Markdown.

    Returns:
        List of dicts: [
            {
                "bbox": tuple(x0, y0, x1, y1),
                "markdown": str,
                "row_count": int,
                "col_count": int,
            }
        ]
    """
    tables_data: list[dict] = []
    try:
        table_finder = page.find_tables()
        for tab in table_finder:
            # tab.to_markdown() returns clean markdown format
            md = tab.to_markdown()
            if md and md.strip():
                tables_data.append(
                    {
                        "bbox": tab.bbox,
                        "markdown": md.strip(),
                        "row_count": tab.row_count,
                        "col_count": tab.col_count,
                    }
                )
    except Exception:
        # Graceful fallback: some pages with unusual vector paths might error in table finding
        pass

    return tables_data


def extract_page_text_with_tables(page: fitz.Page) -> str:
    """Extract text from a page, replacing table regions with their Markdown representations.

    If tables are found, we remove text overlapping the table bounding boxes and insert
    the formatted Markdown table at the appropriate reading position.
    """
    tables = extract_tables_as_markdown(page)
    if not tables:
        return page.get_text("text") or ""

    # Sort tables top to bottom
    tables.sort(key=lambda t: t["bbox"][1])

    # Extract text blocks
    # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
    blocks = page.get_text("blocks")
    if not blocks:
        # Just return the markdown tables if no standard text blocks
        return "\n\n".join(t["markdown"] for t in tables)

    # Filter out blocks that lie within any table bounding box
    filtered_elements: list[tuple[float, str]] = []  # (y0, content)

    for b in blocks:
        if len(b) >= 5 and b[4].strip():
            b_rect = fitz.Rect(b[0], b[1], b[2], b[3])
            # Check overlap with tables
            overlaps = False
            for t in tables:
                t_rect = fitz.Rect(t["bbox"])
                # Intersection area
                intersect = b_rect & t_rect
                if intersect.is_valid and not intersect.is_empty and (intersect.get_area() > 0.5 * b_rect.get_area()):
                    overlaps = True
                    break
            if not overlaps:
                filtered_elements.append((b[1], b[4].strip()))

    for t in tables:
        filtered_elements.append((t["bbox"][1], f"\n\n{t['markdown']}\n\n"))

    # Sort all elements by vertical position (y0) to maintain reading flow
    filtered_elements.sort(key=lambda el: el[0])

    return "\n\n".join(el[1] for el in filtered_elements).strip()
