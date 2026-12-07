"""Which documents are versions of the same legal instrument.

The corpus holds many consolidations of one law, named inconsistently. The
scorer accepts an answer that cites any version containing the expected facts,
so these must fall into one family. Different instruments must not: state GST
Rules, the IGST Act, and Acts of the same name but another year.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from legal_bot.jsregex import js_re, lower, nfkc

MONTH = '(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*'

# Separate rule sets that were later made chapters of a consolidated instrument.
ABSORBED_INTO = {
    # GST Council-approved rule sets published in June 2017 before the CGST
    # Rules, 2017 consolidated them (returns and transition chapters).
    'return rules': 'cgst rules',
    'transition rules': 'cgst rules',
}

LONG_NAMES = [
    (js_re(r'\bcentral goods and services tax\b', 'gu'), 'cgst'),
    (js_re(r'\bintegrated goods and services tax\b', 'gu'), 'igst'),
    (js_re(r'\bunion territory goods and services tax\b', 'gu'), 'utgst'),
]


def instrument_family(title: str) -> str:
    """The family of one document, before families without a year are joined."""
    text = js_re(r'\.pdf$', 'iu').sub('', nfkc(title), count=1)
    text = js_re(r'[-_]+', 'gu').sub(' ', text)
    # Everything from a version phrase onwards describes the version.
    text = js_re(
        r'\s*[([]?\s*\b(?:as\s+amended\s+(?:up\s*to|upto|by)|amended\s+up\s*to|amended\s+upto|up\s*to|upto|updated(?:\s+as)?\s+on|last\s+amended\s+on|as\s+on|effective\s+from)\b.*$',
        'iu',
    ).sub('', text, count=1)
    family = js_re(r'([a-z])([A-Z])', 'gu').sub(r'\1 \2', text)
    family = js_re(r'([A-Za-z])(\d)', 'gu').sub(r'\1 \2', family)
    family = js_re(r'(\d)([A-Za-z])', 'gu').sub(r'\1 \2', family)
    family = lower(family)
    for pattern, replacement in (
        (r'\d{1,2}[./-]\d{1,2}[./-](?:19|20)\d{2}', ' '),
        (r'[^a-z0-9]+', ' '),
        # File-size labels ("1005.21 KB") and compact dates ("15102020").
        (r'\b\d+(?: \d+)? kb\b', ' '),
        (r'\b\d{8}\b', ' '),
        (rf'\b\d{{1,2}}(?: st| nd| rd| th)? {MONTH}\b', ' '),
        (r'\b(?:updated|amended)\b', ' '),
    ):
        family = js_re(pattern, 'gu').sub(replacement, family)
    for long_name, short in LONG_NAMES:
        family = long_name.sub(short, family)
    # "Part A" is the rules text; "Part B" is the forms, a separate document.
    family = js_re(r'\bpart a\b', 'gu').sub(' ', family)
    family = js_re(r'\bpart b\b', 'gu').sub(' forms ', family)
    family = js_re(r'\s+', 'gu').sub(' ', family).strip()
    family = js_re(r'^the ', 'u').sub('', family, count=1)
    family = ' '.join(dict.fromkeys(family.split(' ')))
    # A title that is little more than a date names a document: keep it whole.
    if len(family.split(' ')) >= 2:
        return family
    return js_re(r'[^a-z0-9]+', 'gu').sub(' ', lower(nfkc(title))).strip()


def instrument_families(documents: Iterable[tuple[str, str]]) -> Mapping[str, str]:
    """Family of every (document id, title). A family without a year joins the
    dated family of the same name only when exactly one year exists."""
    families: dict[str, str] = {}
    for document_id, title in documents:
        family = instrument_family(title)
        absorbed = ABSORBED_INTO.get(js_re(r' (?:19|20)\d{2}$', 'u').sub('', family, count=1))
        families[document_id] = absorbed if absorbed else family
    years: dict[str, dict[str, None]] = {}
    for family in families.values():
        found = js_re(r'^(.*) ((?:19|20)\d{2})$', 'u').search(family)
        if found:
            years.setdefault(found.group(1), {})[found.group(2)] = None
    for document_id, family in families.items():
        only = years.get(family)
        if only is not None and len(only) == 1:
            families[document_id] = f'{family} {next(iter(only))}'
    return families
