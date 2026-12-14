"""Post-generation verification.

Every material statement in a drafted legal answer is checked against the
retrieved evidence before the answer is allowed to reach a user.

The deterministic verifier binds each claim to the passages of the sections it
cites (or to all evidence when it cites none), finds the best-matching source
sentence, and then checks that the claim preserves the source's polarity,
numbers, modality, and stated qualifications. It never calls a model, so it is
cheap, reproducible, and safe to run inline. It is a lexical screen, not proof
of legal entailment: a claim can pass every check and still misstate the law,
and the evaluation reports measure its false acceptances and rejections.

An optional semantic classifier receives only the bound passages. It can
downgrade a claim but can never create support that the deterministic checks
did not find. When it is configured but fails, the claim is reported as
"unverified" rather than silently treated as supported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal, Protocol

from legal_bot.jsregex import js_number, js_re, js_round, lower, matches, nfkc, round3
from legal_bot.types import RagEvidence

ClaimStatus = Literal[
    'supported',
    'unsupported',
    'contradicted',
    'unverified_citation',
    'unverified_quotation',
    'unverified',
]
Modality = Literal['obligation', 'permission', 'mixed', 'none']


@dataclass
class VerifiedClaim:
    id: str
    text: str
    status: ClaimStatus
    reasons: list[str]
    support_score: float
    matched_chunk_ids: list[str]
    matched_section_identifier: str | None
    cited_section: str | None
    cited_sections: list[str]
    quotation: str | None
    supporting_text: str | None


@dataclass
class AnswerVerificationReport:
    verifier_mode: str
    claim_count: int
    supported_claim_count: int
    unsupported_claim_count: int
    unverified_citation_count: int
    unverified_quotation_count: int
    contradicted_claim_count: int
    unverified_claim_count: int
    supported_claim_rate: float
    citation_support_rate: float
    # Sections whose bound passages state a proviso or exception that the answer
    # never mentions. A warning signal, not a claim-level verdict.
    qualification_not_mentioned_sections: list[str]
    claims: list[VerifiedClaim]


class AnswerVerifier(Protocol):
    async def verify(self, answer: str, evidence: Sequence[RagEvidence]) -> AnswerVerificationReport: ...


class ClaimSupportClassifier(Protocol):
    """Optional semantic layer. Implementations may raise; failures become "unverified"."""

    async def classify(self, claim: str, evidence: Sequence[RagEvidence]) -> str: ...


# "Based on the supplied FAQ, ...", "According to the provided extract, ...".
EVIDENCE_FRAMING = js_re(
    r'^\s*(?:based on|according to|as per|under|in|from) (?:the |this )?(?:supplied|provided|quoted|cited|retrieved)\b[^,]{0,120},\s*',
    'iu',
)
# Model notes in brackets: "[the supplied extract ends before ...]".
EVIDENCE_NOTE = js_re(r'\s*\[(?:the |this )?(?:supplied|provided|quoted|retrieved)\b[^\]]{0,200}\]', 'giu')


def asserted_text(text: str) -> str:
    stripped = EVIDENCE_FRAMING.sub('', EVIDENCE_NOTE.sub('', text), count=1)
    return stripped if stripped.strip() else text


def is_year_or_date(value: str) -> bool:
    return value.startswith('d:') or js_re(r'^n:(?:19|20)\d{2}$', 'u').search(value) is not None


def quotation_sources(raw_text: str) -> list[str]:
    """Passage variants for quotation matching: as extracted, and without
    amendment insertions, each with ordinals rejoined ("1 st" -> "1st")."""

    def rejoin(text: str) -> str:
        return js_re(r'\b(\d{1,2}) (st|nd|rd|th)\b', 'gu').sub(r'\1\2', text)

    without_insertions = js_re(r'\s*\[[^\]]{0,200}\]\s*\d{0,3}\s*', 'gu').sub(' ', raw_text)
    variants: list[str] = []
    for text in (raw_text, without_insertions):
        normalized = normalize_for_match(clean_statute_text(text))
        variants += [normalized, rejoin(normalized)]
    return [without_quote_marks(item) for item in dict.fromkeys(variants)]


# Wrong-citation test: another retrieved section supports the claim at least
# this well, and at least this much better than the cited section.
WRONG_CITATION_MATCH = 0.9
WRONG_CITATION_MARGIN = 0.25

# Words that change a rule's meaning without changing its wording: negation
# and modal verbs. Everything else is the "core" of a sentence.
EDIT_WORDS = frozenset(
    [
        'not',
        'no',
        'never',
        'nor',
        'none',
        'cannot',
        'shall',
        'may',
        'must',
        'should',
        'can',
        'will',
        'need',
    ]
)
MIN_VERBATIM_CORE_WORDS = 8


def words_of(text: str) -> list[str]:
    return matches(js_re(r'[a-z0-9]+', 'gu'), lower(nfkc(clean_statute_text(text))))


def core_with_edits(words: Sequence[str]) -> tuple[list[str], list[str]]:
    core: list[str] = []
    edits: list[str] = []
    pending: list[str] = []
    for word in words:
        if word in EDIT_WORDS:
            pending.append(word)
        else:
            core.append(word)
            edits.append(' '.join(pending))
            pending = []
    return core, edits


def verbatim_copy(claim: str, passages: Sequence[str]) -> Literal['same', 'edited'] | None:
    """'same': the claim's words occur contiguously in a passage with the same
    negation and modal words. 'edited': the core words occur contiguously but a
    negation or modal word differs. None: not a verbatim copy."""
    claim_core, claim_edits = core_with_edits(words_of(FRAMING_PHRASE.sub('', claim, count=1)))
    if len(claim_core) < MIN_VERBATIM_CORE_WORDS:
        return None
    edited = False
    size = len(claim_core)
    for passage in passages:
        source_core, source_edits = core_with_edits(words_of(passage))
        for start in range(len(source_core) - size + 1):
            if source_core[start : start + size] != claim_core:
                continue
            # Edit words before the first core word are not compared: the claim
            # may begin mid-sentence.
            if all(source_edits[start + offset] == claim_edits[offset] for offset in range(1, size)):
                return 'same'
            edited = True
    return 'edited' if edited else None


# Words a faithful copy may add or replace without changing the rule.
FUNCTION_WORDS = frozenset(
    'a an the and or of to in it its he she his her they them their this that these those such '
    'said which who whom is are was were be been has have had '
    # Prepositions a restatement reshuffles. Time and condition words such as
    # before, after, within and until are not listed: they change the rule.
    'for by with on at from as into upon per '
    # Restating "shall": "section 173 requires every company to".
    'require required need needed must mandatory obliged'.split()
)
MIN_SUBSTITUTION_CLAIM_WORDS = 8
# Spelling variants with one meaning.
SAME_WORD = {'till': 'until'}


def alignment_stem(word: str) -> str:
    """Suffixes stripped, then the first five letters, as factPresent compares."""
    base = SAME_WORD.get(word, word)
    if len(base) <= 4 or js_re(r'^\d', 'u').search(base):
        return base
    return js_re(r'(?:ing|ed|es|s|e)$', 'u').sub('', base, count=1)[:5]


UNMEANINGFUL_STEMS = frozenset(alignment_stem(word) for word in [*FUNCTION_WORDS, *EDIT_WORDS])
MIN_COPIED_SHARE = 0.8
MAX_REPLACED_SOURCE_WORDS = 6


def substitutes_term(claim: str, span: str) -> bool:
    """Whether a claim copies a source span but replaces a few meaningful words."""
    claim_words = [alignment_stem(word) for word in words_of(FRAMING_PHRASE.sub('', claim, count=1))]
    if len(claim_words) < MIN_SUBSTITUTION_CLAIM_WORDS:
        return False
    span_words = [alignment_stem(word) for word in words_of(span)]
    n, m = len(claim_words), len(span_words)
    lengths = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, below = lengths[i], lengths[i + 1]
        word = claim_words[i]
        for j in range(m - 1, -1, -1):
            row[j] = below[j + 1] + 1 if word == span_words[j] else max(below[j], row[j + 1])
    if lengths[0][0] / n < MIN_COPIED_SHARE:
        return False
    pairs: list[tuple[int, int]] = []
    i = j = 0
    while i < n and j < m:
        if claim_words[i] == span_words[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif lengths[i + 1][j] >= lengths[i][j + 1]:
            i += 1
        else:
            j += 1

    def meaningful(word: str) -> bool:
        return word not in UNMEANINGFUL_STEMS and not js_re(r'^\d', 'u').search(word)

    if not pairs:
        return False
    used = {span_at for _, span_at in pairs}
    unmatched_span = {word for index, word in enumerate(span_words) if index not in used}

    def replaces(added_words: list[str], removed: list[str]) -> bool:
        added = [word for word in added_words if meaningful(word)]
        return (
            len(added) > 0
            and len(removed) <= MAX_REPLACED_SOURCE_WORDS
            and any(meaningful(word) for word in removed)
            and all(word not in unmatched_span for word in added)
        )

    for (claim_at, span_at), (next_claim, next_span) in zip(pairs, pairs[1:], strict=False):
        if replaces(claim_words[claim_at + 1 : next_claim], span_words[span_at + 1 : next_span]):
            return True
    first_claim, first_span = pairs[0]
    last_claim, last_span = pairs[-1]
    head = claim_words[:first_claim]
    tail = claim_words[last_claim + 1 :]
    return (len(head) > 0 and replaces(head, span_words[max(0, first_span - len(head) - 2) : first_span])) or (
        len(tail) > 0 and replaces(tail, span_words[last_span + 1 : last_span + 3 + len(tail)])
    )


DISCLAIMER_MARKERS = [
    'legal information only',
    'not legal advice',
    'consult a qualified',
    'legal currentness is unverified',
    'draft for professional review',
]


@dataclass(eq=False)
class SourceUnit:
    text: str
    tokens: set[str]


@dataclass(eq=False)
class PreparedPassage:
    evidence: RagEvidence
    normalized: str
    units: list[SourceUnit]
    tokens: set[str]
    numbers: set[str]


@dataclass
class SupportMatch:
    passage: PreparedPassage
    unit: SourceUnit
    window_text: str
    score: float


SEVERITY = {'supported': 0, 'unverified': 1, 'unsupported': 2}


def severity(status: str) -> int:
    return SEVERITY.get(status, 3)


@dataclass
class _ClaimBase:
    id: str
    text: str
    cited_section: str | None
    cited_sections: list[str]
    quotation: str | None


def verdict(
    base: _ClaimBase,
    status: ClaimStatus,
    reasons: list[str],
    support_score: float,
    matched: Sequence[PreparedPassage],
    supporting_text: str | None,
) -> VerifiedClaim:
    return VerifiedClaim(
        id=base.id,
        text=base.text,
        status=status,
        reasons=reasons,
        support_score=round3(support_score),
        matched_chunk_ids=[item.evidence.chunk_id for item in matched],
        matched_section_identifier=matched[0].evidence.section_identifier if matched else None,
        cited_section=base.cited_section,
        cited_sections=base.cited_sections,
        quotation=base.quotation,
        supporting_text=supporting_text,
    )


@dataclass
class DeterministicClaimVerifier:
    support_threshold: float = 0.5
    contradiction_threshold: float = 0.8
    min_claim_characters: int = 25
    classifier: ClaimSupportClassifier | None = field(default=None)

    def __post_init__(self) -> None:
        if self.support_threshold <= 0 or self.support_threshold > 1:
            raise ValueError('supportThreshold must be within (0, 1]')
        if self.contradiction_threshold < self.support_threshold or self.contradiction_threshold > 1:
            raise ValueError('contradictionThreshold must be within [supportThreshold, 1]')

    async def verify(self, answer: str, evidence: Sequence[RagEvidence]) -> AnswerVerificationReport:
        prepared = [prepare_passage(item) for item in evidence]
        claims: list[VerifiedClaim] = []
        for index, (text, lead_in) in enumerate(extract_claim_contexts(answer, self.min_claim_characters), start=1):
            claims.append(await self._classify(f'claim_{index}', text, prepared, lead_in))
        return summarize(
            claims,
            'deterministic_plus_semantic' if self.classifier else 'deterministic',
            qualification_not_mentioned(answer, claims, prepared),
        )

    async def _classify(
        self, claim_id: str, raw_text: str, prepared: list[PreparedPassage], lead_in: str = ''
    ) -> VerifiedClaim:
        quotations = extract_quotations(raw_text)
        cited_sections = extract_cited_sections(raw_text)
        text = asserted_text(raw_text)
        base = _ClaimBase(
            claim_id,
            raw_text,
            cited_sections[0] if cited_sections else None,
            cited_sections,
            quotations[0] if quotations else None,
        )

        # Citation binding.
        claim_tokens = set(content_tokens(text))
        scope: list[PreparedPassage] = prepared
        if cited_sections:

            def page_named(item: PreparedPassage) -> list[str]:
                if not item.evidence.section_identifier.startswith('Page '):
                    return []
                return [s for s in cited_sections if page_names_section(item.evidence.text, s)]

            retrieved = {item.evidence.section_identifier.upper() for item in prepared}
            for item in prepared:
                retrieved.update(page_named(item))
            bound = [
                item
                for item in prepared
                if item.evidence.section_identifier.upper() in cited_sections or page_named(item)
            ]
            referenced_by_bound = {section for item in bound for section in extract_cited_sections(item.evidence.text)}
            missing = [s for s in cited_sections if s not in retrieved and s not in referenced_by_bound]
            bound_support = best_support(claim_tokens, bound)
            if not bound or missing or bound_support is None or bound_support.score < self.support_threshold:
                citation_phrases = citation_contexts(text)
                mentioning = [
                    item
                    for item in prepared
                    if item not in bound
                    and citation_phrases
                    and all(phrase in strip_punctuation(item.normalized) for phrase in citation_phrases)
                ]
                quoted = best_support(claim_tokens, mentioning)
                if quoted is not None and quoted.score >= self.contradiction_threshold:
                    scope = mentioning
                elif not bound or missing:
                    return verdict(base, 'unverified_citation', ['cited_section_not_retrieved'], 0, [], None)
                else:
                    scope = bound
            else:
                scope = bound

            # Wrong citation: the cited section only loosely supports the claim
            # while another retrieved section states it almost word for word.
            if scope is bound:
                asserted = set(content_tokens(FRAMING_PHRASE.sub('', text, count=1)))
                tokens = asserted if asserted else claim_tokens
                cited = best_support(tokens, bound)
                elsewhere = best_support(tokens, [item for item in prepared if item not in bound])
                if (
                    cited is not None
                    and elsewhere is not None
                    and elsewhere.score >= WRONG_CITATION_MATCH
                    and elsewhere.score - cited.score >= WRONG_CITATION_MARGIN
                ):
                    return verdict(
                        base,
                        'unverified_citation',
                        ['cited_section_mismatch'],
                        cited.score,
                        [],
                        None,
                    )

        # A quoted span must appear verbatim in a bound passage.
        for quotation in quotations:
            fragments = [
                js_re(r'^[.,;:!?\s]+|[.,;:!?\s]+$', 'gu').sub('', part)
                for part in js_re(r'\s*(?:\.{3}|…)\s*', 'u').split(
                    without_quote_marks(normalize_for_match(clean_statute_text(quotation)))
                )
            ]
            fragments = [part for part in fragments if len(part) >= 8]
            if not fragments or not any(
                any(all(part in source for part in fragments) for source in quotation_sources(item.evidence.text))
                for item in scope
            ):
                return verdict(base, 'unverified_quotation', ['quotation_not_found'], 0, [], None)

        best = best_support(claim_tokens, scope)
        unsupported_reason = 'cited_passage_does_not_support' if cited_sections else 'no_lexical_support'
        if best is None or best.score < self.support_threshold:
            return verdict(base, 'unsupported', [unsupported_reason], best.score if best else 0, [], None)

        matched = [best.passage]
        reasons: list[str] = []
        status: ClaimStatus = 'supported'

        def downgrade(next_status: ClaimStatus, reason: str) -> None:
            nonlocal status
            reasons.append(reason)
            if severity(next_status) > severity(status):
                status = next_status

        # Numbers and ordinals must occur in the source span that supports the claim.
        claim_numbers = extract_numbers(text)
        window_numbers = set(extract_numbers(best.window_text))
        passage_dates = {
            value
            for item in scope
            for value in extract_numbers(f'{item.evidence.title}\n{item.evidence.text}')
            if is_year_or_date(value)
        }
        missing_numbers = [
            value
            for value in claim_numbers
            if value not in window_numbers and not (is_year_or_date(value) and value in passage_dates)
        ]
        asserted_tokens = set(content_tokens(FRAMING_PHRASE.sub('', text, count=1)))
        alternative_tokens = asserted_tokens if asserted_tokens else claim_tokens

        def number_alternative() -> bool:
            for passage in scope:
                for index, unit in enumerate(passage.units):
                    window = passage.units[index : index + 3]
                    tokens = {token for item in window for token in item.tokens}
                    if containment_score(alternative_tokens, tokens) < max(self.support_threshold, best.score - 0.2):
                        continue
                    numbers = set(extract_numbers(' '.join(item.text for item in window)))
                    if len(unit.text) > 0 and all(value in numbers for value in claim_numbers):
                        return True
            return False

        has_alternative = bool(missing_numbers) and number_alternative()
        replaced = any(
            source[:2] == value[:2] and source not in claim_numbers
            for value in missing_numbers
            for source in window_numbers
        )
        if missing_numbers and not has_alternative:
            downgrade('contradicted' if replaced else 'unsupported', 'number_not_in_source')

        copy = verbatim_copy(text, [item.evidence.text for item in scope])
        if copy == 'edited':
            downgrade('contradicted', 'verbatim_edit')
        elif copy is None and (substitutes_term(text, best.unit.text) or substitutes_term(text, best.window_text)):
            # Marked unsupported, not contradicted: on dev, faithful model
            # answers restating a referent tripped it.
            downgrade('unsupported', 'verbatim_substitution')
        claim_negated = is_negated(text)
        best_unit_score = containment_score(claim_tokens, best.unit.tokens)
        matched_clause = best_clause(claim_tokens, best.unit.text)
        source_text = (
            matched_clause[0]
            if matched_clause is not None and matched_clause[1] >= best_unit_score - 0.1
            else best.unit.text
        )
        source_negated = is_negated(source_text)
        same_cap = not claim_negated and states_positive_cap(text) and is_negated_cap_only(source_text)
        same_polarity_alternative = claim_negated != source_negated and any(
            (
                is_negated(candidate) == claim_negated
                or (claim_negated and js_re(r'\bmeans\b.*\bother than\b', 'iu').search(candidate))
            )
            and containment_score(claim_tokens, set(content_tokens(candidate)))
            >= max(self.support_threshold, best_unit_score - 0.2)
            for passage in scope
            for unit in passage.units
            for candidate in clauses(unit.text)
        )
        if (
            copy is None
            and not same_polarity_alternative
            and not same_cap
            and not is_exclusionary_lead_in(lead_in)
            and not (source_negated and is_exclusionary_lead_in(text))
            and claim_negated != source_negated
            and not (source_negated and is_exception_framed(best.unit.text))
        ):
            downgrade(
                'contradicted' if best.score >= self.contradiction_threshold else 'unsupported',
                'polarity_mismatch',
            )

        claim_modality = modality(text)
        source_modality = modality(best.unit.text)
        if (
            copy is None
            and not same_cap
            and claim_modality not in ('none', 'mixed')
            and source_modality not in ('none', 'mixed')
            and claim_modality != source_modality
        ):
            downgrade('unsupported', 'modality_mismatch')

        if denies_qualification(text) and any(has_qualification(item.evidence.text) for item in scope):
            downgrade('contradicted', 'denies_source_qualification')

        if status == 'supported' and self.classifier is not None:
            try:
                semantic = await self.classifier.classify(text, [item.evidence for item in scope])
                if semantic == 'contradicted':
                    downgrade('contradicted', 'semantic_contradicted')
                elif semantic == 'unsupported':
                    downgrade('unsupported', 'semantic_unsupported')
            except Exception:
                downgrade('unverified', 'semantic_unavailable')

        return verdict(base, status, reasons, best.score, matched, best.unit.text)


def summarize(
    claims: list[VerifiedClaim], verifier_mode: str, qualification_sections: list[str]
) -> AnswerVerificationReport:
    def count(status: str) -> int:
        return sum(1 for item in claims if item.status == status)

    supported = count('supported')
    citable = [item for item in claims if item.cited_sections or item.quotation is not None]
    citation_supported = sum(1 for item in citable if item.status == 'supported')
    return AnswerVerificationReport(
        verifier_mode=verifier_mode,
        claim_count=len(claims),
        supported_claim_count=supported,
        unsupported_claim_count=count('unsupported'),
        unverified_citation_count=count('unverified_citation'),
        unverified_quotation_count=count('unverified_quotation'),
        contradicted_claim_count=count('contradicted'),
        unverified_claim_count=count('unverified'),
        supported_claim_rate=0 if not claims else round3(supported / len(claims)),
        citation_support_rate=1 if not citable else round3(citation_supported / len(citable)),
        qualification_not_mentioned_sections=qualification_sections,
        claims=claims,
    )


def qualification_not_mentioned(
    answer: str, claims: Sequence[VerifiedClaim], prepared: Sequence[PreparedPassage]
) -> list[str]:
    if has_qualification_language(answer):
        return []
    used = {chunk for item in claims for chunk in item.matched_chunk_ids}
    return list(
        dict.fromkeys(
            item.evidence.section_identifier.upper()
            for item in prepared
            if item.evidence.chunk_id in used and has_qualification(item.evidence.text)
        )
    )


def prepare_passage(evidence: RagEvidence) -> PreparedPassage:
    text = clean_statute_text(evidence.text)
    units = [SourceUnit(unit, set(content_tokens(unit))) for unit in split_units(text)]
    return PreparedPassage(
        evidence=evidence,
        normalized=normalize_for_match(text),
        units=units,
        tokens=set(content_tokens(text)),
        numbers=set(extract_numbers(text)),
    )


def clean_statute_text(text: str) -> str:
    """Removes consolidation apparatus: footnote markers and bracketed insertions."""
    text = nfkc(text)
    text = js_re(r'(?:^|\s)\d{1,3}\s*\[\s*\*+\s*\]', 'gu').sub(' ', text)
    text = js_re(r'\[\s*\*+\s*\]', 'gu').sub(' ', text)
    text = js_re(r'(^|\s)\d{1,3}\s*\[(?=\s*[A-Za-z(])', 'gu').sub(r'\1', text)
    text = js_re(r'[[\]]', 'gu').sub('', text)
    return js_re(r'[ \t]{2,}', 'gu').sub(' ', text)


def best_support(claim_tokens: set[str], scope: Sequence[PreparedPassage]) -> SupportMatch | None:
    """The source span that best contains the claim: windows of up to three units."""
    best: SupportMatch | None = None
    for passage in scope:
        units = passage.units
        for start in range(len(units)):
            window: set[str] = set()
            best_unit: SourceUnit | None = None
            best_unit_score = -1.0
            for size in range(3):
                if start + size >= len(units):
                    break
                unit = units[start + size]
                window |= unit.tokens
                unit_score = containment_score(claim_tokens, unit.tokens)
                if unit_score > best_unit_score:
                    best_unit_score = unit_score
                    best_unit = unit
                score = containment_score(claim_tokens, window)
                if best_unit is not None and (best is None or score > best.score + 1e-9):
                    best = SupportMatch(
                        passage,
                        best_unit,
                        ' '.join(item.text for item in units[start : start + size + 1]),
                        score,
                    )
    return best


def page_names_section(text: str, section: str) -> bool:
    """Whether a page names a section in running text or as a heading."""
    if section.upper() in extract_cited_sections(text):
        return True
    escaped = js_re(r'[^0-9A-Za-z]', 'gu').sub('', section)
    return js_re(rf'(?:^|[\n.;:\]]\s*){escaped}\.\s*(?:\(\d|[A-Z])', 'u').search(nfkc(text)) is not None


def citation_contexts(text: str) -> list[str]:
    words = [
        word
        for word in js_re(r'\s+', 'u').split(js_re(r'[^a-z0-9() ]+', 'gu').sub(' ', normalize_for_match(text)))
        if word
    ]
    phrases: list[str] = []
    for index, word in enumerate(words):
        following = words[index + 1] if index + 1 < len(words) else ''
        if not js_re(r'^sections?$', 'u').search(word) or not js_re(r'^\d{1,3}[a-z]{0,3}$', 'u').search(following):
            continue
        before = words[max(0, index - 2) : index]
        after = words[index + 2 : index + 4]
        phrases.append(' '.join([*before, word, following, *after]))
    return phrases


def split_units(text: str) -> list[str]:
    text = js_re(r'\s+', 'gu').sub(' ', nfkc(text))
    units = js_re(
        r'(?<=[.;:])\s+(?=[(A-Z—―"\'])|\s(?=Provided\b)|(?<!\b(?:sub-section|section|sub-clause|clause|rule|item|paragraph|and|or|to))\s(?=\(\d{1,3}[A-Z]?\)\s)',
        'iu',
    ).split(text)
    return [unit.strip() for unit in units if unit.strip()]


def extract_claims(answer: str, min_characters: int) -> list[str]:
    return [text for text, _ in extract_claim_contexts(answer, min_characters)]


def extract_claim_contexts(answer: str, min_characters: int) -> list[tuple[str, str]]:
    """Claims with the lead-in lines (ending with ":") of the list they sit in."""
    claims: list[tuple[str, str]] = []
    leads: list[tuple[int, str, bool]] = []
    for raw_line in js_re(r'\r?\n', 'u').split(nfkc(answer)):
        if not raw_line.strip():
            continue
        if js_re(r'^#{1,6}\s', 'u').search(raw_line.strip()):
            leads.clear()
            continue
        indent = len(js_re(r'^\s*', 'u').match(raw_line).group(0))  # type: ignore[union-attr]
        is_list_item = js_re(r'^\s*(?:[-*+]|\d+\.|\[[ xX]\])\s+', 'u').search(raw_line) is not None
        while leads:
            top_indent, _, top_is_list = leads[-1]
            if top_indent > indent or (top_indent == indent and (top_is_list or not is_list_item)):
                leads.pop()
            else:
                break
        line = js_re(r'^\s*(?:>\s*)+', 'u').sub('', raw_line, count=1)
        line = js_re(r'^\s*(?:[-*+]|\d+\.|\[[ xX]\])\s+', 'u').sub('', line, count=1)
        line = js_re(r'\*\*|__', 'gu').sub('', line).strip()
        lead_in = ' '.join(text for _, text, _ in leads)
        for sentence in split_sentences(line):
            trimmed = sentence.strip()
            if len(trimmed) < min_characters or is_disclaimer(trimmed):
                continue
            if not js_re(r'[a-z]', 'iu').search(trimmed):
                continue
            claims.append((trimmed, lead_in))
        if line.endswith(':'):
            leads.append((indent, line, is_list_item))
    return claims


def is_exclusionary_lead_in(lead_in: str) -> bool:
    if lead_in and is_negated(lead_in):
        return True
    return (
        js_re(
            r'\b(?:exclusions?|exclud(?:e|es|ed|ing)|except(?:ions?)?|unless|other than|otherwise than|does not include|do not include|not include|excluded|not apply|does not apply)\b',
            'iu',
        ).search(lead_in)
        is not None
    )


def split_sentences(text: str) -> list[str]:
    return js_re(r'(?<=[.!?;:][”"’\']?)\s+(?=[A-Z("\'“])', 'u').split(text)


def is_disclaimer(sentence: str) -> bool:
    lowered = lower(sentence)
    return (
        any(marker in lowered for marker in DISCLAIMER_MARKERS)
        or js_re(r'\bcurrentness\b.*\b(?:unverified|not verified)\b', 'u').search(lowered) is not None
        or (not extract_numbers(sentence) and not extract_cited_sections(sentence) and is_meta_statement(lowered))
    )


def is_meta_statement(lowered: str) -> bool:
    patterns = [
        r"\b(?:supplied|provided|available|retrieved|cited)\s+(?:evidence|material|materials|extracts?|text|passages?|sources?|documents?|excerpts?)\b.*\b(?:does not|do not|did not|doesn't|don't)\s+(?:state|specify|cover|identify|mention|include|contain|provide|address|say|set out|give)\b",
        r'\b(?:not (?:been )?independently (?:verified|checked|confirmed)|should be (?:independently )?(?:verified|checked|confirmed)|independently (?:checked|verified) for currentness)\b',
        r'^(?:this|the) (?:answer|summary|response|information)\b.{0,40}\b(?:relies|is based|based|draws)\b.{0,20}\bon (?:the |this )?(?:supplied|provided|quoted|retrieved)\b',
        r'\b(?:extract|excerpt|evidence|text|material)s? (?:is|are|was|appears to be) (?:incomplete|truncated|cut off)\b',
        r'\bcannot be confirmed from the (?:supplied|provided|quoted|retrieved)\b',
    ]
    return any(js_re(pattern, 'u').search(lowered) for pattern in patterns)


def extract_quotations(text: str) -> list[str]:
    """Quoted spans of 15-400 characters; straight quotes pair in order."""
    quoted = [found.group(1).strip() for found in js_re(r'“([^“”]{15,400})”', 'gu').finditer(text)]
    parts = text.split('"')
    for index in range(1, len(parts) - 1, 2):
        part = parts[index]
        if 15 <= len(part) <= 400:
            quoted.append(part.strip())
    return quoted


def extract_quotation(text: str) -> str | None:
    found = extract_quotations(text)
    return found[0] if found else None


CITED = js_re(
    r'\bsections?\s+(\d{1,4}[A-Z]{0,3})\b((?:\s*\([0-9A-Za-z]+\))*(?:\s*(?:,|and|or|to)\s*\d{1,3}[A-Z]{0,3}(?:\s*\([0-9A-Za-z]+\))*)*)',
    'giu',
)
CITED_EXTRA = js_re(r'(?:,|and|or|to)\s*(\d{1,3}[A-Z]{0,3})\b', 'giu')


def extract_cited_sections(text: str) -> list[str]:
    sections: dict[str, None] = {}
    for found in CITED.finditer(nfkc(text)):
        sections[found.group(1).upper()] = None
        for extra in CITED_EXTRA.finditer(found.group(2)):
            sections[extra.group(1).upper()] = None
    return list(sections)


def extract_cited_section(text: str) -> str | None:
    found = extract_cited_sections(text)
    return found[0] if found else None


# Polarity, modality and qualification signals.
QUANTITY_LIMITS = js_re(r'\bno[t]?\s+(?:more|less|later|earlier|fewer|exceeding|below|above)\b(?:\s+than)?', 'giu')
NEGATION = js_re(
    r"\b(?:not|no|never|nothing|neither|nor|none|cannot|can't|won't|shan't|isn't|aren't|doesn't|don't|need not)\b",
    'iu',
)


def is_negated(text: str) -> bool:
    cleaned = QUANTITY_LIMITS.sub(' ', nfkc(text))
    cleaned = js_re(r'\bno\.\s*\d', 'giu').sub(' ', cleaned)
    cleaned = js_re(r'\bnot\s+only\b', 'giu').sub(' ', cleaned)
    return NEGATION.search(cleaned) is not None


CAP_QUANTITY = r'(?:rs\.?\s*|₹\s*)?(?:\d|once|twice|thrice|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)'
NEGATED_CAP = js_re(
    rf'\b(?:no|not)\b(?:(?!\b(?:no|not)\b)[^.;:]){{0,200}}?\b(?:more than|exceed(?:s|ing)?|in excess of)\s+{CAP_QUANTITY}',
    'giu',
)


def is_negated_cap_only(text: str) -> bool:
    normalized = nfkc(text)
    if NEGATED_CAP.search(normalized) is None:
        return False
    stripped = NEGATED_CAP.sub(
        lambda found: js_re(r'^(?:no|not)\b', 'iu').sub(' ', found.group(0), count=1), normalized
    )
    return not is_negated(stripped)


def states_positive_cap(text: str) -> bool:
    return (
        js_re(
            rf'\b(?:up\s?to|at most|limited to|no more than|not more than)\s+{CAP_QUANTITY}|\bonly once\b|\bmaximum\b[^.;:]{{0,120}}\b(?:is|of)\s+{CAP_QUANTITY}',
            'iu',
        ).search(nfkc(text))
        is not None
    )


# "Under Section 96 of the Companies Act, 2013," / "As per regulation 17,".
FRAMING_PHRASE = js_re(
    r'^\s*(?:under|as per|according to|in terms of|pursuant to)\b[^,]{0,160}?(?:act|rules|regulations|code|section\s+[\w()]+|regulation\s+[\w()]+),?(?:\s+\d{4})?,\s*',
    'iu',
)


def is_exception_framed(text: str) -> bool:
    return js_re(r'\b(?:except|unless|other than|save as|without)\b', 'iu').search(text) is not None


def modality(text: str) -> Modality:
    cleaned = lower(nfkc(text))
    cleaned = js_re(r'\bas\s+may\s+be\s+\w+', 'gu').sub(' ', cleaned)
    cleaned = js_re(r'\bmay\s+extend\s+to\b', 'gu').sub(' ', cleaned)
    cleaned = js_re(r'\bmay\s+be\s+(?:prescribed|specified|notified)\b', 'gu').sub(' ', cleaned)
    obligation = (
        js_re(
            r'\b(?:must|shall|required|requires|require|has to|have to|needs to|need to|mandatory|obliged|obligated)\b',
            'u',
        ).search(cleaned)
        is not None
    )
    permission = (
        js_re(r'\b(?:may|can|permitted|allowed|optional|entitled|discretion)\b', 'u').search(cleaned) is not None
    )
    if obligation and permission:
        return 'mixed'
    if obligation:
        return 'obligation'
    if permission:
        return 'permission'
    return 'none'


def denies_qualification(text: str) -> bool:
    return (
        js_re(
            r'\b(?:without (?:any )?exceptions?|no exceptions?|in all cases|in every case|in all circumstances|regardless of|irrespective of|always)\b',
            'iu',
        ).search(text)
        is not None
    )


def has_qualification(text: str) -> bool:
    return (
        js_re(
            r'\b(?:provided that|provided further|provided also|nothing in this|shall not apply|shall not be applicable|except|unless|other than)\b',
            'iu',
        ).search(nfkc(text))
        is not None
    )


def has_qualification_language(text: str) -> bool:
    return (
        js_re(
            r'\b(?:provided|proviso|except|exception|exempt|unless|other than|does not apply|do not apply|not applicable|subject to|however|only if)\b',
            'iu',
        ).search(text)
        is not None
    )


# Numbers: cardinal words and digits become "n:<value>", ordinals "o:<value>",
# calendar days "d:<month>-<day>".
UNITS = {
    'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7,
    'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12, 'thirteen': 13,
    'fourteen': 14, 'fifteen': 15, 'sixteen': 16, 'seventeen': 17, 'eighteen': 18,
    'nineteen': 19,
}  # fmt: skip
TENS = {'twenty': 20, 'thirty': 30, 'forty': 40, 'fifty': 50, 'sixty': 60, 'seventy': 70, 'eighty': 80, 'ninety': 90}  # fmt: skip
SCALES = {'hundred': 100, 'thousand': 1_000, 'lakh': 100_000, 'lakhs': 100_000, 'crore': 10_000_000, 'crores': 10_000_000}  # fmt: skip
ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10}  # fmt: skip

DAY = r'3[01]|[12]\d|0?[1-9]'
MONTHS = (
    r'january|february|march|april|may(?=[\s,.]*(?:\d|$|[;)]))|june|july|august|september|october|november|december'
)


def _scale(digits: str, scale: str) -> str:
    multiplier = 100_000 if scale.startswith('lakh') else 10_000_000 if scale.startswith('crore') else 1_000
    return js_number(js_round(float(digits.replace(',', '')) * multiplier))


# The verifier extracts numbers from the same evidence passages for every
# claim. The result depends only on the text, so it is cached. Python's regex
# engine is slower than V8's, and without the cache this repeated work was
# most of the Python version's extra answer time.
NUMBER_CACHE_SIZE = 2_048


def extract_numbers(text: str) -> list[str]:
    return list(_extract_numbers(text))


@lru_cache(maxsize=NUMBER_CACHE_SIZE)
def _extract_numbers(text: str) -> tuple[str, ...]:
    cleaned = lower(nfkc(text))
    for pattern, replacement in (
        (r'\b(?:sub-?)?sections?\s+\d{1,3}[a-z]{0,3}(?:\s*\([0-9a-z]+\))*', ' '),
        (
            r'\b(?:sub-?)?(?:clause|rule|regulation|schedule|form|chapter|item|paragraph)s?\s+[\divxlc]+[a-z]?(?:\s*\([0-9a-z]+\))*',
            ' ',
        ),
        (r'\([0-9a-z]{1,5}\)', ' '),
        (r'\b[a-z]{2,6}-\d{1,3}[a-z]{0,2}\b', ' '),
        (r'\b(?:act|acts|rules|regulations|code|ordinance),?\s+\d{4}\b', ' '),
    ):
        cleaned = js_re(pattern, 'gu').sub(replacement, cleaned)
    cleaned = js_re(r'(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|crores?|thousand)\b', 'gu').sub(
        lambda found: _scale(found.group(1), found.group(2)), cleaned
    )
    for pattern, replacement in (
        (r'\bone\s+person\s+compan(?:y|ies)\b', ' '),
        (r'\bone\s+or\s+more\b', ' '),
        (r'\bbetween\s+(?:the\s+\w+\s+of\s+)?(?:any\s+)?two\b', 'between '),
        (r'\bno\.\s*\d+', ' '),
    ):
        cleaned = js_re(pattern, 'gu').sub(replacement, cleaned)
    found: dict[str, None] = {}

    def day_month(match: object) -> str:
        groups = match.groups()  # type: ignore[attr-defined]
        found[f'd:{groups[1]}-{int(groups[0])}'] = None
        return ' '

    def month_day(match: object) -> str:
        groups = match.groups()  # type: ignore[attr-defined]
        found[f'd:{groups[0]}-{int(groups[1])}'] = None
        return ' '

    dated = js_re(rf'(?<![\d/])\b({DAY})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?({MONTHS})\b', 'gu').sub(day_month, cleaned)
    dated = js_re(rf'\b({MONTHS})\s+({DAY})(?:st|nd|rd|th)?\b(?![\d.])', 'gu').sub(month_day, dated)
    for match in js_re(r'\b(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)(st|nd|rd|th)?\b', 'gu').finditer(dated):
        value = js_number(float(match.group(1).replace(',', '')))
        found[f'o:{value}' if match.group(2) else f'n:{value}'] = None
    words = matches(js_re(r'[a-z]+', 'gu'), dated)
    current: int | None = None
    total = 0

    def flush() -> None:
        nonlocal current, total
        if current is not None or total > 0:
            found[f'n:{total + (current or 0)}'] = None
        current = None
        total = 0

    for word in words:
        if word in ORDINALS:
            flush()
            found[f'o:{ORDINALS[word]}'] = None
        elif word in UNITS:
            current = (current or 0) + UNITS[word]
        elif word in TENS:
            current = (current or 0) + TENS[word]
        elif word in SCALES:
            scale = SCALES[word]
            if scale == 100:
                current = (current if current is not None else 1) * 100
            else:
                total += (current if current is not None else 1) * scale
                current = None
        elif word == 'and' and (current is not None or total > 0):
            continue
        else:
            flush()
    flush()
    return tuple(found)


MATCH_STOP_WORDS = frozenset(
    [
        'about',
        'above',
        'after',
        'again',
        'against',
        'and',
        'any',
        'are',
        'because',
        'been',
        'before',
        'being',
        'below',
        'between',
        'both',
        'but',
        'came',
        'can',
        'come',
        'company',
        'could',
        'did',
        'does',
        'each',
        'for',
        'from',
        'further',
        'has',
        'have',
        'having',
        'her',
        'here',
        'his',
        'how',
        'into',
        'its',
        'itself',
        'like',
        'may',
        'more',
        'most',
        'must',
        'not',
        'now',
        'off',
        'one',
        'only',
        'other',
        'our',
        'out',
        'over',
        'own',
        'said',
        'same',
        'section',
        'shall',
        'she',
        'should',
        'some',
        'such',
        'than',
        'that',
        'the',
        'their',
        'them',
        'then',
        'there',
        'these',
        'they',
        'this',
        'those',
        'through',
        'under',
        'until',
        'very',
        'was',
        'were',
        'what',
        'when',
        'where',
        'which',
        'while',
        'who',
        'will',
        'with',
        'within',
        'would',
        'you',
        'your',
        'require',
        'requires',
        'required',
        'need',
        'needs',
        'act',
    ]
)


def content_tokens(text: str) -> list[str]:
    return [
        stem(token)
        for token in matches(js_re(r'[a-z0-9]{3,}', 'gu'), lower(nfkc(text)))
        if token not in MATCH_STOP_WORDS
    ]


def stem(token: str) -> str:
    if len(token) > 4 and token.endswith('ies'):
        return f'{token[:-3]}y'
    if len(token) > 4 and token.endswith('s') and not token.endswith('ss'):
        return token[:-1]
    return token


def containment_score(claim_tokens: set[str], evidence_tokens: set[str]) -> float:
    if not claim_tokens:
        return 0
    return sum(1 for token in claim_tokens if token in evidence_tokens) / len(claim_tokens)


def normalize_for_match(text: str) -> str:
    text = js_re(r'[‘’′`]', 'gu').sub("'", nfkc(text))
    text = js_re(r'[“”―‖]|̳', 'gu').sub('"', text)
    return lower(js_re(r'\s+', 'gu').sub(' ', text).strip())


def clauses(text: str) -> list[str]:
    """Splits a source sentence where a new condition, contrast or proviso begins."""
    parts = js_re(r'\s*;\s*|,?\s+but\s+|,\s+and\s+if\s+|,?\s+provided\s+(?:further\s+|also\s+)?that\b', 'iu').split(
        text
    )
    kept = [part.strip() for part in parts if js_re(r'[a-z]{3}', 'iu').search(part.strip())]
    return kept if kept else [text]


def best_clause(claim_tokens: set[str], text: str) -> tuple[str, float] | None:
    parts = clauses(text)
    if len(parts) < 2:
        return None
    best: tuple[str, float] | None = None
    for part in parts:
        score = containment_score(claim_tokens, set(content_tokens(part)))
        if best is None or score > best[1]:
            best = (part, score)
    return best


def without_quote_marks(normalized: str) -> str:
    text = js_re(r'(?<![a-z])\'|\'(?![a-z])|"', 'gu').sub('', normalized)
    return js_re(r'\s+', 'gu').sub(' ', text).strip()


def strip_punctuation(text: str) -> str:
    text = js_re(r'[^a-z0-9() ]+', 'gu').sub(' ', text)
    return js_re(r'\s+', 'gu').sub(' ', text).strip()
