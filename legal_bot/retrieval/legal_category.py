"""Maps a question to the legal area it is about (GST, trade marks, LLP, ...).

The index retriever refuses questions that match no supported area (unless
they name an indexed instrument or retrieval is strong), which is how
out-of-scope questions are declined before any model call.

Each area lists its statute and regulator names and specific terms of its
field, never generic words such as "bank" or "tax". Terms were added from the
development sets only (see docs/EVALUATION.md).
"""

from __future__ import annotations

from legal_bot.jsregex import js_re, lower, nfkc

AREAS = [
    (
        js_re(
            r'\b(?:[cis]?gst|utgst|goods and services tax|input tax credit|itc|hsn|e-?way bill|reverse charge|place of supply|input service distributor|provisional assessment|consumer welfare fund|cbic)\b',
            'iu',
        ),
        'gst',
    ),
    (
        js_re(
            r'\b(?:trade\s?marks?|trademark|tm-o|brand opposition|madrid protocol|trade marks? registry)\b',
            'iu',
        ),
        'trademarks',
    ),
    (js_re(r'\b(?:llp|limited liability partnership|designated partner)\b', 'iu'), 'llp'),
    (
        js_re(
            r'\b(?:sebi|insider trading|securities and exchange board|listed securities|listed (?:entity|entities)|lodr|icdr|sast|buy-?back|mutual funds?|demat|commodity (?:futures|derivatives))\b',
            'iu',
        ),
        'sebi',
    ),
    (
        js_re(
            r'\b(?:ibbi|insolvency|bankruptcy|resolution professional|resolution process|liquidators?|liquidation|information utilit(?:y|ies)|committee of creditors|cirp)\b',
            'iu',
        ),
        'ibbi',
    ),
    (
        js_re(
            r'\b(?:fema|foreign exchange|reserve bank|rbi|current account transaction|capital account transaction|authori[sz]ed persons?|overseas investment|external commercial borrowings?|franchisee arrangements?|money chang\w*|liberalised remittance|non-debt instruments?|foreign investment)\b',
            'iu',
        ),
        'rbi-fema',
    ),
    (
        js_re(
            r'\b(?:income[ -]?tax|section 80c|tax deduction|finance act|tax year|advance tax|assessment year|capital gains|lower (?:or nil )?deduction certificate)\b',
            'iu',
        ),
        'income-tax',
    ),
    (
        js_re(
            r'\b(?:companies act|company law|roc|registrar of companies|board resolution|director|related[- ]party|independent directors?|accounting standards?|registered valuers?|nclt|nclat|national company law|memorandum of association|articles of association|one person compan(?:y|ies)|csr|key managerial|layers of subsidiaries)\b',
            'iu',
        ),
        'companies',
    ),
    (
        js_re(r'\b(?:case law|case-law|judg(?:e)?ment|supreme court|high court|civil appeal)\b', 'iu'),
        'case-law',
    ),
]


def infer_legal_category(question: str) -> str | None:
    """The first matching area in list order."""
    normalized = lower(nfkc(question))
    for pattern, area in AREAS:
        if pattern.search(normalized):
            return area
    return None


def infer_legal_categories(question: str) -> list[str]:
    """Every matching area, in list order (router A)."""
    normalized = lower(nfkc(question))
    return [area for pattern, area in AREAS if pattern.search(normalized)]
