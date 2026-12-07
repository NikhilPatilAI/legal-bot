"""The documents an answer may cite to count as right: every version of the
sampled instrument whose text states all the expected facts. Computed
mechanically, so the author never chooses which documents count."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence

from legal_bot.jsregex import js_re, lower, nfkc
from legal_bot.retrieval.version_family import instrument_families


class AcceptedDocuments:
    def __init__(self, database: sqlite3.Connection) -> None:
        self.database = database
        self.families = instrument_families(database.execute('SELECT document_id, title FROM corpus_documents'))
        self.texts: dict[str, str] = {}

    def family_of(self, document_id: str) -> str | None:
        return self.families.get(document_id)

    def accepted(self, sampled_document_id: str, facts: Sequence[str]) -> list[str]:
        """Sorted ids of the accepted documents."""
        family = self.families.get(sampled_document_id)
        if family is None:
            raise KeyError(f'Unknown document {sampled_document_id}')
        wanted = [normalize(fact) for fact in facts]
        return sorted(
            document_id
            for document_id, other in self.families.items()
            if other == family and all(fact in self._text(document_id) for fact in wanted)
        )

    def _text(self, document_id: str) -> str:
        if document_id not in self.texts:
            rows = self.database.execute('SELECT text FROM corpus_chunks WHERE document_id = ?', (document_id,))
            self.texts[document_id] = normalize('\n'.join(row[0] for row in rows))
        return self.texts[document_id]


def normalize(text: str) -> str:
    """As the held-out builders always compared facts with text."""
    text = js_re(r'[‘’]', 'gu').sub("'", lower(nfkc(text)))
    text = js_re(r'[“”]', 'gu').sub('"', text)
    return js_re(r'\s+', 'gu').sub(' ', text)
