"""Structured extraction: turn page text into table rows with the fields the user names."""
from __future__ import annotations

import re
import unicodedata

import llm

MAX_FIELDS = 8
MAX_CHARS = 12_000  # per page sent to the model


def parse_fields(text: str) -> list[tuple[str, str]]:
    """'Product name, price, in stock?' -> [('product_name', 'Product name'), ...]"""
    out, seen, labels = [], set(), set()
    for raw in text.split(","):
        label = raw.strip()
        key = re.sub(r"\W+", "_", label.lower()).strip("_")
        if key and not key.isascii():  # JSON-schema property names stay ASCII (Arabic names gave empty tables)
            key = re.sub(r"[^a-z0-9]+", "_", key.encode("ascii", "ignore").decode()).strip("_") or f"field_{len(out) + 1}"
        if label and key and key not in seen and label not in labels:
            out.append((key, label))
            seen.add(key)
            labels.add(label)
    return out[:MAX_FIELDS]


def _schema(fields: list[tuple[str, str]]) -> dict:
    row = {"type": "object", "properties": {k: {"type": "string"} for k, _ in fields}, "required": [k for k, _ in fields], "additionalProperties": False}
    return {"type": "object", "properties": {"rows": {"type": "array", "items": row}}, "required": ["rows"], "additionalProperties": False}


PROMPT = """Extract every item on this web page that has these fields: {fields}.
Return one row per item, in page order. Copy values exactly as written on the page.
Use an empty string when a field is missing for an item. Never invent values.
If the page has no such items, return an empty list.

Page: {url}
---
{text}"""


def _plain(s: str) -> str:
    """Letters and digits only, so quote marks, spacing and case never decide whether a value is on the page."""
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def on_page(value: str, page: str) -> bool:
    """Is this value written on the page? `page` is already passed through _plain. Symbol-only values are kept."""
    v = _plain(value)
    return not v or v in page


def extract_rows(url: str, text: str, fields: list[tuple[str, str]], complete=llm.complete_json, missing: list | None = None) -> list[dict]:
    """Rows with exactly the named fields. A value that is not written on the page is emptied, never shown;
    pass a list as `missing` to collect those as (field, value)."""
    labels = ", ".join(f'"{k}" ({label})' for k, label in fields)
    sent = text[:MAX_CHARS]
    data, _model = complete([{"role": "user", "content": PROMPT.format(fields=labels, url=url, text=sent)}], _schema(fields), "rows")
    page, rows = _plain(sent), []
    for r in data.get("rows", []):
        if not isinstance(r, dict):
            continue
        clean = {label: str(r.get(k, "") or "").strip() for k, label in fields}
        for label, value in clean.items():
            if not on_page(value, page):
                clean[label] = ""
                if missing is not None:
                    missing.append((label, value))
        if any(clean.values()):
            rows.append(clean)
    return rows
