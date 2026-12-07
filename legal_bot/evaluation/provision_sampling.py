"""Keeps evaluation sets disjoint. A provision counts as already used when an
earlier sample took the same page, or a sentence that is the same or nearly
the same. The second rule matters because the corpus holds several
consolidations of one law: the same rule appears in many documents."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from legal_bot.jsregex import js_re, lower, matches, nfkc

# Share of words two sentences have in common (Jaccard). A copy with one or two
# amended words stays above it; different provisions of one Act do not.
SAME_PROVISION = 0.8


@dataclass(frozen=True)
class SampledProvision:
    document_id: str
    page: int
    chunk_id: str
    sentence: str


def used_provisions(used: Sequence[SampledProvision]) -> Callable[[SampledProvision], bool]:
    pages = {f'{item.document_id}|{item.page}' for item in used}
    sentences = [words(item.sentence) for item in used]

    def is_used(candidate: SampledProvision) -> bool:
        if f'{candidate.document_id}|{candidate.page}' in pages:
            return True
        tokens = words(candidate.sentence)
        return any(jaccard(tokens, other) >= SAME_PROVISION for other in sentences)

    return is_used


def words(sentence: str) -> set[str]:
    return set(matches(js_re(r'[a-z0-9]{2,}', 'gu'), lower(nfkc(sentence))))


def jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0
    shared = len(left & right)
    return shared / (len(left) + len(right) - shared)
