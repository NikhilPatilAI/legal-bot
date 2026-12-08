"""Splits the extracted text of an Indian Act into its numbered sections, for
building verifier benchmarks from laws the verifier was never tuned on.

Two layouts are common in official PDFs:
  with marginal headings:  "7. Designated partners.— (1) Every limited ..."
  without headings:        "10. (1) A trade mark may be limited ..."
Both are tried and the layout that yields more sections is used. Section
numbers must increase through the Act, which rejects table-of-contents
entries, footnotes ("1. Subs. by Act 31 of 2021 ...") and list items.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import regex

from legal_bot.jsregex import js_re, nfkc


@dataclass(frozen=True)
class StatuteSection:
    section: str
    heading: str
    text: str


WITH_HEADING = js_re(r'^(\d{1,3})([A-Z]{0,2})\.\s+([A-Z][^\n]{2,140}?)\s*[.,]?\s*(?:[—–]|-{1,3})\s*', 'gmu')
WITHOUT_HEADING = js_re(
    r'^(\d{1,3})([A-Z]{0,2})\.\s+(?=\(1\)\s|(?:The|A|An|Every|No|Any|Where|If|Nothing|Save|Subject)\s)', 'gmu'
)
FOOTNOTE = js_re(r'^(?:Subs|Ins|Omitted|Added|Renumbered|The words|Vide|See|Rep|Cl\.|Clause|Sub-section)\b', 'u')
# Repealed runs (FEMA sections 20-26, for example) leave gaps.
MAX_STEP = 10


def split_statute_sections(pages: Sequence[str]) -> list[StatuteSection]:
    def keep(line: str) -> bool:
        # Page furniture: running headers, chapter titles and bare page numbers.
        return not (
            js_re(r'^\s*\d{1,4}\s*$', 'u').search(line)
            or js_re(r'^THE GAZETTE OF INDIA', 'iu').search(line.strip())
            or js_re(r'^\s*CHAPTER\s+[IVXLC]+', 'u').search(line)
        )

    text = '\n'.join('\n'.join(line for line in nfkc(page).split('\n') if keep(line)) for page in pages)
    with_headings = _split(text, WITH_HEADING, True)
    without_headings = _split(text, WITHOUT_HEADING, False)
    return with_headings if len(with_headings) >= len(without_headings) else without_headings


def _split(text: str, pattern: regex.Pattern[str], has_heading: bool) -> list[StatuteSection]:
    starts: list[tuple[int, int, str, str, int]] = []
    last = 0
    last_suffix = ''
    for match in pattern.finditer(text):
        number = int(match.group(1))
        suffix = match.group(2) or ''
        heading = match.group(3).strip() if has_heading else ''
        body_start = match.end()
        if FOOTNOTE.search(heading if has_heading else text[body_start : body_start + 20]):
            continue
        # Inserted sections ("10A") follow their base number.
        advances = (number > last and number - last <= MAX_STEP) or (number == last and suffix > last_suffix)
        if not advances:
            continue
        starts.append((match.start(), number, suffix, heading, body_start))
        last = number
        last_suffix = suffix
    sections = []
    for position, (_, number, suffix, heading, body_start) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(text)
        body = js_re(r'^\s*\d{1,3}\.\s+(?:Subs|Ins|Omitted|Added|The words)\b[^\n]*$', 'gmu').sub(
            '', text[body_start:end]
        )
        body = js_re(r'[ \t]+', 'gu').sub(' ', body).strip()
        section = f'{number}{suffix}'
        heading = js_re(r'[.,]$', 'u').sub('', heading, count=1)
        sections.append(
            StatuteSection(section, heading, f'{section}. {heading}.— {body}' if heading else f'{section}. {body}')
        )
    return sections
