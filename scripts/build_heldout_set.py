"""Builds a full-corpus evaluation set from sampled provisions and the
questions written for them (data/eval/full-corpus-heldout-3.eval.json by
default; later sets pass their own --sample, --questions, --out and --prefix).

  - every expected fact must occur verbatim in the sampled provision's page;
  - accepted documents are computed mechanically: every version of the same
    instrument (same version family) whose text contains all the facts.
    Held-out-3 and held-out-4 were built with the older title-only families;
    sets built from 2026-12-04 use legal_bot/retrieval/version_family.py.

  uv run python scripts/build_heldout_set.py --index <full corpus index>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal_bot.evaluation.accepted_documents import AcceptedDocuments, normalize
from legal_bot.evaluation.legal_eval_dataset import load_legal_eval_dataset
from legal_bot.jsonable import dumps


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index', required=True)
    parser.add_argument('--sample', default='data/eval/heldout-3.sample.json')
    parser.add_argument('--questions', default='data/eval/heldout-3.questions.json')
    parser.add_argument('--out', default='data/eval/full-corpus-heldout-3.eval.json')
    parser.add_argument('--prefix', default='ho3')
    parser.add_argument('--split', default='heldout', choices=['dev', 'test', 'heldout'])
    parser.add_argument('--title', default='third held-out set, randomly sampled provisions')
    # Who drafted the questions and when, for the review note.
    parser.add_argument('--drafted', default='questions written on 2026-09-29 before any run')
    values = parser.parse_args(argv)

    sampled_file = json.loads(Path(values.sample).read_text(encoding='utf-8'))
    seed, sample = sampled_file['seed'], sampled_file['sample']
    questions = json.loads(Path(values.questions).read_text(encoding='utf-8'))
    database = sqlite3.connect(f'file:{Path(values.index).resolve().as_posix()}?mode=ro', uri=True)
    accepted_documents = AcceptedDocuments(database)
    titles = dict(database.execute('SELECT document_id, title FROM corpus_documents').fetchall())

    cases: list[dict[str, Any]] = []
    for item in questions['answerable']:
        if not 0 <= item['index'] < len(sample):
            raise ValueError(f'No sampled provision #{item["index"]}')
        sampled = sample[item['index']]
        row = database.execute('SELECT text FROM corpus_chunks WHERE chunk_id = ?', (sampled['chunkId'],)).fetchone()
        page = normalize(row[0])
        for fact in item['facts']:
            if normalize(fact) not in page:
                raise ValueError(f'#{item["index"]}: fact "{fact}" is not in the sampled provision')
        identifier = f'{values.prefix}-{sampled["area"]}-{item["index"]}'
        cases.append(
            {
                'split': values.split,
                'legalCategory': 'all',
                'jurisdiction': 'India',
                'expectedSections': [],
                'connectedSections': [],
                'expectAbstention': False,
                'id': identifier,
                'family': identifier,
                'type': 'direct_lookup',
                'question': item['question'],
                'expectedFacts': item['facts'],
                'acceptableDocuments': accepted_documents.accepted(sampled['documentId'], item['facts']),
                'note': (
                    f'Sampled provision #{item["index"]}: {titles.get(sampled["documentId"])}, page {sampled["page"]}.'
                ),
                'provenance': {
                    'source': 'full-corpus-index',
                    'locators': [f'{sampled["documentId"]}, page {sampled["page"]}'],
                    'reviewStatus': 'ai_source_verified',
                    'reviewMethod': (
                        'Provision chosen by seeded random sampling; question written for it; facts matched '
                        'verbatim in the sampled page; accepted documents are every version of the same instrument '
                        'containing the facts (computed mechanically).'
                    ),
                    'ambiguity': None,
                },
            }
        )
    for refusal in questions['refusals']:
        identifier = f'{values.prefix}-refusal-{refusal["id"]}'
        cases.append(
            {
                'split': values.split,
                'legalCategory': 'all',
                'jurisdiction': 'India',
                'expectedSections': [],
                'connectedSections': [],
                'expectAbstention': True,
                'id': identifier,
                'family': identifier,
                'type': 'insufficient_evidence',
                'question': refusal['question'],
                'expectedFacts': [],
                'acceptableDocuments': [],
                'note': refusal['basis'],
                'provenance': {
                    'source': 'none',
                    'locators': [],
                    'reviewStatus': 'ai_source_verified',
                    'reviewMethod': f'Refusal basis: {refusal["basis"]}',
                    'ambiguity': None,
                },
            }
        )

    dataset = {
        'schemaVersion': 'legal-bot-legal-eval-v2',
        'act': f'Indian regulatory corpus (5,082 official PDFs): {values.title}',
        'corpus': 'full-corpus-index',
        'reviewStatus': 'source_reviewed',
        # Held-out-4's frozen file carries held-out-3's note (seed 20260929)
        # because this text was once hard-coded; its freeze record has the
        # right seed.
        'reviewNote': (
            f'{values.title}: a seeded random sample of provisions (seed {seed}, {values.sample}) across eight legal '
            f'areas, with fixed exclusion rules (see {values.questions}); {values.drafted}. Facts are verbatim in the '
            'sampled provision; accepted documents were computed mechanically. Not lawyer-reviewed; facts describe '
            'the indexed text, not verified current law.'
        ),
        'cases': cases,
    }
    text = dumps(dataset, indent=2) + '\n'
    Path(values.out).write_text(text, encoding='utf-8', newline='\n')
    load_legal_eval_dataset(values.out)
    print(
        f'{len(cases)} cases ({len(questions["answerable"])} answerable, {len(questions["refusals"])} refusals). '
        f'sha256 {hashlib.sha256(text.encode("utf-8")).hexdigest()}'
    )


if __name__ == '__main__':
    main()
