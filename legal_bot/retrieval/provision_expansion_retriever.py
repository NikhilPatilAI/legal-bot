"""Connected-provision expansion for any configured retriever.

The base retriever's ranking is kept; this decorator only reserves part of the
same evidence budget for provisions linked to the top-ranked sections:
  - Section 2 definitions of terms that appear in both the question and the
    provision text (so "small company" in a Section 173 question pulls in
    Section 2(85) and its proviso, not an arbitrary block of definitions);
  - sections the provision cross-references, ranked by overlap with the question.
Expansion only uses provisions from the same document as the base evidence, so
scope checks made by the base retriever carry over. Parsed links are
navigational: a cross-reference is not proof that the linked text is an
exception, and the evaluation reports cases where expansion hurts.
"""

from __future__ import annotations

import math
from dataclasses import replace

from legal_bot.ingestion.legal_section_chunker import LegalChunk
from legal_bot.jsregex import js_re
from legal_bot.rag_service import RagRetriever
from legal_bot.retrieval.provision_graph import DefinitionClause, ProvisionGraph, normalize_term
from legal_bot.types import RagCorpusStatus, RagEvidence, RagQueryInput

GENERIC_TERMS = frozenset(
    [
        'company', 'companies', 'board', 'board of directors', 'director', 'member', 'members', 'prescribed',
        'tribunal', 'registrar', 'share', 'person', 'officer', 'section', 'financial year',
    ]
)  # fmt: skip


class ProvisionExpansionRetriever:
    def __init__(
        self,
        base: RagRetriever,
        graph: ProvisionGraph,
        retrieved_at: str,
        *,
        max_expansion_share: float = 0.5,
        expand_top_sections: int = 2,
        max_definitions_per_section: int = 2,
        max_cross_references_per_section: int = 2,
    ) -> None:
        if not 0 <= max_expansion_share <= 0.75:
            raise ValueError('maxExpansionShare must be within [0, 0.75]')
        self.base = base
        self.graph = graph
        self.retrieved_at = retrieved_at
        # Maximum share of the evidence budget used for linked provisions.
        self.max_expansion_share = max_expansion_share
        # How many of the top-ranked base sections are expanded.
        self.expand_top_sections = expand_top_sections
        self.max_definitions_per_section = max_definitions_per_section
        self.max_cross_references_per_section = max_cross_references_per_section

    def status(self) -> RagCorpusStatus:
        status = self.base.status()
        return replace(
            status,
            index_schema_version=f'{status.index_schema_version}+provision-expansion',
            limitations=[
                *status.limitations,
                'Linked definitions and cross-referenced provisions are parsed from the source text; a parsed '
                'link does not establish that the linked provision is a legally verified exception.',
            ],
        )

    def search(self, query: RagQueryInput) -> list[RagEvidence]:
        primary = self.base.search(query)
        budget = query.result_limit
        if not primary or budget < 2:
            return primary[:budget]
        document_id = self.graph.document_id
        top_sections: list[str] = []
        for item in primary:
            section = item.section_identifier.upper()
            if item.document_id != document_id or section in top_sections:
                continue
            top_sections.append(section)
            if len(top_sections) >= self.expand_top_sections:
                break
        present = {item.chunk_id for item in primary[:budget]}
        present_sections = {item.section_identifier.upper() for item in primary[:budget]}
        question_terms = normalize_term(query.question)
        question_tokens = list(dict.fromkeys(token for token in question_terms.split(' ') if len(token) >= 4))

        expansions: list[RagEvidence] = []
        for rank, section in enumerate(top_sections):
            section_text = '\n'.join(
                item.text for item in primary if item.section_identifier.upper() == section
            )
            for definition in self._definitions_for(section_text, question_terms):
                chunk_id = f'{definition.chunk.chunk_id}#def-{definition.clause}'
                if chunk_id in present:
                    continue
                present.add(chunk_id)
                expansions.append(self._definition_evidence(definition, chunk_id, section, 300 - rank))
            references = []
            for reference in self.graph.cross_references(section):
                if reference in present_sections:
                    continue
                chunk = self.graph.representative(reference)
                if chunk is None:
                    continue
                shared = _overlap(chunk, question_tokens)
                if shared > 0:
                    references.append((chunk, shared))
            references.sort(key=lambda item: -item[1])
            for chunk, _ in references[: self.max_cross_references_per_section]:
                if chunk.chunk_id in present:
                    continue
                present.add(chunk.chunk_id)
                expansions.append(self._chunk_evidence(chunk, section, 200 - rank))

        reserved = min(len(expansions), math.floor(budget * self.max_expansion_share))
        return [*primary[: budget - reserved], *expansions[:reserved]]

    def _definitions_for(self, section_text: str, question_terms: str) -> list[DefinitionClause]:
        """Definitions of terms in both the provision and the question; longer
        (more specific) terms first; generic terms skipped."""
        provision = normalize_term(section_text)
        found = []
        for term, clause in self.graph.definition_index().items():
            if term in GENERIC_TERMS:
                continue
            pattern = js_re(rf'\b{term.replace(" ", chr(92) + "s+")}\b', 'u')
            if pattern.search(question_terms) and pattern.search(provision):
                found.append(clause)
        found.sort(key=lambda clause: -len(clause.term))
        return found[: self.max_definitions_per_section]

    def _definition_evidence(
        self, definition: DefinitionClause, chunk_id: str, linked_from: str, score: float
    ) -> RagEvidence:
        return replace(
            self._chunk_evidence(definition.chunk, linked_from, score),
            chunk_id=chunk_id,
            section_heading=f'Definitions: "{definition.term}" (linked definition for Section {linked_from})',
            text=definition.text,
        )

    def _chunk_evidence(self, chunk: LegalChunk, linked_from: str, score: float) -> RagEvidence:
        return RagEvidence(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            title=chunk.act_or_regulation,
            authority=chunk.authority,
            section_identifier=chunk.section_number,
            section_heading=f'{chunk.section_heading} (provision cross-referenced by Section {linked_from})',
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            official_source_url=chunk.official_source_url,
            effective_date=chunk.effective_date,
            retrieval_date=self.retrieved_at,
            sha256=chunk.sha256,
            legal_status=chunk.legal_status,
            text=chunk.text,
            score=score,
        )


def _overlap(chunk: LegalChunk, question_tokens: list[str]) -> int:
    text = normalize_term(f'{chunk.section_heading} {chunk.text}')
    return sum(1 for token in question_tokens if token in text)
