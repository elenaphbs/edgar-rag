"""
Build clickable, passage-level citations for chunks of SEC filings.

A citation links to the original filing on sec.gov plus a Text Fragment
(`#:~:text=start,end`), which makes the browser scroll to and highlight the passage.
Supported by Chrome/Edge 80+, Safari 16.1+, Firefox 131+. If the fragment
doesn't match, the browser still opens the filing (document-level fallback).

Note: use the raw document URL (…/aapl-20260926.htm), NOT the SEC inline-XBRL
viewer (…/ix?doc=…): the viewer loads the filing in an iframe, so fragments don't work.
"""

import re
from urllib.parse import quote

ANCHOR_WORDS = 6  # words taken from the start and end of the passage


def md_to_plain(md: str) -> str:
    """Strip the Markdown syntax that edgartools adds, so text matches what the browser renders."""
    t = re.sub(r"\\(.)", r"\1", md)                 # \. \( \- -> . ( -
    t = re.sub(r"^#+\s*", "", t, flags=re.M)        # headings
    t = re.sub(r"\*\*|__|`", "", t)                 # bold / code markers
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)  # [text](link) -> text
    return t


def prose_lines(md: str) -> list[str]:
    """Plain-text lines that are prose, skipping tables (cell boundaries break text matching)."""
    lines = []
    for line in md_to_plain(md).splitlines():
        line = " ".join(line.split())
        if line and not line.startswith("|") and not re.fullmatch(r"[-| :]+", line):
            lines.append(line)
    return lines


def _enc(s: str) -> str:
    # Text Fragment syntax reserves '-', ',' and '&', so they must be percent-encoded too.
    return quote(s, safe="").replace("-", "%2D")


def text_fragment(md_passage: str) -> str:
    """'#:~:text=start,end' for a passage. Anchors come from prose lines inside the passage."""
    lines = prose_lines(md_passage)
    if not lines:
        return ""
    # Prefer lines long enough to be unique on the page: a short heading such as
    # "Executive Overview" may also appear earlier and start the highlight there
    long_lines = [line for line in lines if len(line.split()) >= ANCHOR_WORDS]
    if long_lines:
        lines = long_lines
    first, last = lines[0].split(), lines[-1].split()
    if len(lines) == 1 and len(first) <= 2 * ANCHOR_WORDS:
        return "#:~:text=" + _enc(" ".join(first))      # short passage: exact match
    start = " ".join(first[:ANCHOR_WORDS])
    end = " ".join(last[-ANCHOR_WORDS:])
    return f"#:~:text={_enc(start)},{_enc(end)}"


def cite(chunk: dict) -> dict:
    """chunk needs: text, url, company, form, period_of_report; section optional."""
    label = f"{chunk['company']} {chunk['form']} ({chunk['period_of_report']})"
    if chunk.get("section"):
        label += f", {chunk['section']}"
    return {
        "label": label,
        "url": chunk["url"] + text_fragment(chunk["text"]),
        "markdown": f"[{label}]({chunk['url'] + text_fragment(chunk['text'])})",
    }


def _normalize(s: str) -> str:
    return " ".join(s.split()).lower()


def quote_fragment(quote: str, md_passage: str) -> str:
    """'#:~:text=<quote>' if the quote appears inside one line or one table cell of the
    passage (a Text Fragment cannot match across cells or block elements), else ''"""
    quote = " ".join(md_to_plain(quote).split())
    if not quote:
        return ""
    needle = quote.lower()
    for line in md_to_plain(md_passage).splitlines():
        for cell in line.split("|"):
            if needle in _normalize(cell):
                return "#:~:text=" + _enc(quote)
    return ""
