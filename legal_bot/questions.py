"""Facts read from the question text itself."""

from __future__ import annotations

from legal_bot.jsregex import js_re, nfkc


def extract_section(question: str) -> str | None:
    """The section number a question asks about ("section 42A" gives "42A")."""
    found = js_re(r'\bsection\s+(\d{1,3}[A-Z]{0,3})\b', 'iu').search(nfkc(question))
    return found.group(1).upper() if found else None
