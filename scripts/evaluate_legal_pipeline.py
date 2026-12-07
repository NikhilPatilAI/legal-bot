"""End-to-end legal evaluation through LegalRagService.query.

Every case runs the real scope checks, retrieval, composition, verification
and abstention path. The composer never sees reference facts.

The default composer is the local deterministic extract composer. It is NOT a
language model; results with it measure the pipeline's retrieval, citation,
verification and abstention behaviour, not generated-answer quality. A model
composer is used only when --composer azure is passed explicitly with the
Azure OpenAI environment configured; that call is billable.

Usage:
  uv run python scripts/evaluate_legal_pipeline.py                  # Companies Act sections, dev split
  uv run python scripts/evaluate_legal_pipeline.py --split test --out reports/test.json
  uv run python scripts/evaluate_legal_pipeline.py --corpus-mode index \\
      --dataset data/eval/full-corpus.eval.json --split dev
  uv run python scripts/evaluate_legal_pipeline.py --composer azure --repeats 3 --pause-ms 9000   # billable
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from legal_bot.evaluation.legal_eval_dataset import load_legal_eval_dataset
from legal_bot.evaluation.pipeline_eval import PipelineEvalRun, RecordingAnswerVerifier, run_pipeline_evaluation
from legal_bot.evaluation.report_provenance import assert_traceable, git_state, sha256_file
from legal_bot.generation.azure_openai import (
    AzureOpenAiComposer,
    ComposerUsage,
    create_embedder,
    create_generation_client,
)
from legal_bot.jsonable import camel, dumps
from legal_bot.rag_service import DeterministicExtractComposer, LegalRagService, RagComposer, RagRetriever
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.retrieval.hybrid_retriever import HybridRetriever
from legal_bot.retrieval.legal_section_json_retriever import LegalSectionJsonRetriever
from legal_bot.retrieval.provision_expansion_retriever import ProvisionExpansionRetriever
from legal_bot.retrieval.provision_graph import ProvisionGraph
from legal_bot.retrieval.reranking import (
    CrossEncoderScorer,
    EmbeddingScorer,
    RerankingRetriever,
    create_azure_embedding_scorer,
)
from legal_bot.service_factory import SECTIONS_RETRIEVED_AT, index_built_at
from legal_bot.temporal.historical_provision_store import HistoricalProvisionStore
from legal_bot.verification.claim_verifier import DeterministicClaimVerifier

ROUTER_PARTS = ('main', 'a0', 'a', 'b', 'r1', 'rerank', 'embed')
SUMMARY_KEYS = (
    'case_count', 'correct_abstention_rate', 'missed_abstention_rate', 'unnecessary_abstention_rate',
    'withheld_by_verifier_rate', 'cited_provision_recall', 'connected_provision_recall',
    'acceptable_document_hit_rate', 'answer_fact_coverage', 'verifier_unsupported_claim_rate',
    'temporal_version_accuracy', 'error_rate', 'latency_ms_p50', 'latency_ms_p95',
)  # fmt: skip


def arguments(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--split', default='dev')
    parser.add_argument('--repeats', default='1')
    parser.add_argument('--composer', default='deterministic', choices=['deterministic', 'azure'])
    parser.add_argument('--verification', default='deterministic', choices=['deterministic', 'off'])
    parser.add_argument('--budget', default='6')
    parser.add_argument('--corpus', default='data/sections/companies-act-2013.sections.json')
    parser.add_argument('--dataset', default='data/eval/companies-act-2013.eval.json')
    parser.add_argument('--history', default='data/history/companies-act-2013.history.json')
    # "sections": parsed Companies Act sections, flat vs connected retrieval.
    # "index": the SQLite FTS5 index built by `legal-bot ingest`.
    parser.add_argument('--corpus-mode', default='sections', choices=['sections', 'index'])
    parser.add_argument('--index', default='data/index/legal-bot.sqlite')
    # Build time for an index made by another tool (no index_metadata table).
    parser.add_argument('--index-built-at')
    # Index mode: also run BM25 + embedding hybrid retrieval (label "index-hybrid").
    parser.add_argument('--hybrid', action='store_true')
    # Index mode: comma-separated router configurations, each run in turn and
    # labelled "index-<config>". Parts joined by "+": main (keyword router of
    # a9eed3a), a0 (named instruments pass the guard), a (all matching areas),
    # b (whole-index fallback), r1 (instrument families in the newest filter),
    # rerank (local cross-encoder over the top --rerank-candidates),
    # embed (Azure embeddings over the same candidates, cached on disk).
    parser.add_argument('--routers')
    parser.add_argument('--fallback-max-top-score', default='-40')
    parser.add_argument('--rerank-candidates', default='50')
    parser.add_argument('--out')
    # Comma-separated configuration labels to run (default: all).
    parser.add_argument('--only')
    # Milliseconds to wait between cases (not counted in latency), to stay
    # within the model deployment's tokens-per-minute quota.
    parser.add_argument('--pause-ms', default='0')
    # Answer deadline, as ANSWER_TIMEOUT_MS in the server (default 60 s).
    parser.add_argument('--answer-timeout-ms', default='60000')
    # Selective answering threshold (0 = answer whenever verification passes).
    parser.add_argument('--min-confidence', default='0')
    # Retail prices in INR per 1M tokens, used only to report cost. Defaults:
    # Azure retail price list, gpt-5.6-luna GlobalStandard East US, checked
    # 2026-09-29 (input 19.1093, cached input 1.9109, output 114.6555).
    parser.add_argument('--price-input', default='19.1093')
    parser.add_argument('--price-cached', default='1.9109')
    parser.add_argument('--price-output', default='114.6555')
    return parser.parse_args(argv)


def positive_integer(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        parsed = 0
    if not 1 <= parsed <= 100:
        raise SystemExit(f'--{name} must be an integer from 1 to 100')
    return parsed


def relative_path(path: Path) -> str:
    """Paths relative to the project, so reports do not reveal local folder or
    user names; files outside the project are named only by file name."""
    try:
        return path.resolve().relative_to(Path.cwd()).as_posix()
    except ValueError:
        return f'(outside project)/{path.name}'


def router_options(config: str, fallback_max_top_score: float) -> dict[str, Any]:
    parts = set(config.split('+'))
    for part in parts:
        if part not in ROUTER_PARTS:
            raise SystemExit(f'Unknown router part "{part}"')
    return {
        'named_scope': 'main' not in parts,
        'multi_area': 'a' in parts,
        'fallback': {'max_top_score': fallback_max_top_score} if 'b' in parts else None,
        'version_families': 'instrument' if 'r1' in parts else 'title',
    }


def router_report(options: dict[str, Any]) -> dict[str, Any]:
    fallback = options['fallback']
    return {
        'namedScope': options['named_scope'],
        'multiArea': options['multi_area'],
        'fallback': {'maxTopScore': fallback['max_top_score']} if fallback else None,
        'versionFamilies': options['version_families'],
    }


class ErrorLoggingComposer:
    """Records provider failures (the service maps them to a generic 503) so a
    report can tell rate limits, timeouts and network errors apart."""

    def __init__(self, inner: RagComposer, errors: list[dict[str, str]]) -> None:
        self.inner = inner
        self.errors = errors
        self.mode = inner.mode

    async def compose(self, question: str, evidence: Any) -> str:
        try:
            return await self.inner.compose(question, evidence)
        except Exception as error:
            status = getattr(error, 'status_code', None) or 'n/a'
            code = getattr(error, 'code', None) or 'n/a'
            self.errors.append(
                {
                    'question': question,
                    'error': f'{type(error).__name__} status={status} code={code} {str(error)[:200]}',
                }
            )
            raise


def create_composer(mode: str, timeout_ms: int) -> RagComposer:
    if mode == 'deterministic':
        return DeterministicExtractComposer()
    endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT')
    deployment = os.environ.get('AZURE_OPENAI_GENERATION_DEPLOYMENT')
    version = os.environ.get('AZURE_OPENAI_API_VERSION')
    if not endpoint or not deployment or not version:
        raise SystemExit(
            'The azure composer requires AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_GENERATION_DEPLOYMENT and '
            'AZURE_OPENAI_API_VERSION'
        )
    return AzureOpenAiComposer(create_generation_client(endpoint, deployment, version, timeout_ms), deployment)


def usage_of(composer: RagComposer) -> ComposerUsage:
    usage = getattr(composer, 'usage', None)
    return ComposerUsage(**vars(usage)) if usage else ComposerUsage()


def usage_delta(before: ComposerUsage, after: ComposerUsage, values: argparse.Namespace) -> dict[str, Any]:
    delta = {camel(name): getattr(after, name) - getattr(before, name) for name in vars(before)}
    # Reasoning tokens are billed as output and are included in completion tokens.
    cost = (
        (delta['promptTokens'] - delta['cachedPromptTokens']) * float(values.price_input)
        + delta['cachedPromptTokens'] * float(values.price_cached)
        + delta['completionTokens'] * float(values.price_output)
    ) / 1_000_000
    return {**delta, 'costInr': cost}


def summary_table(runs: Sequence[PipelineEvalRun]) -> str:
    header = 'metric'.ljust(30) + ''.join(run.label.ljust(12) for run in runs)
    rows = []
    for key in SUMMARY_KEYS:
        cells = []
        for run in runs:
            value = getattr(run.metrics, key)
            cells.append(('n/a' if value is None else f'{float(value):.3f}').ljust(12))
        rows.append(camel(key).ljust(30) + ''.join(cells))
    failures = [f'{run.label} failures: {dumps(run.metrics.failure_counts)}' for run in runs]
    return '\n'.join([header, *rows, *failures])


async def main(argv: Sequence[str] | None = None) -> None:
    values = arguments(argv)
    corpus_path = Path(values.corpus).resolve()
    dataset_path = Path(values.dataset).resolve()
    history_path = Path(values.history).resolve()
    index_path = Path(values.index).resolve()
    repeats = positive_integer(values.repeats, 'repeats')
    result_limit = positive_integer(values.budget, 'budget')
    splits = None if values.split == 'all' else [values.split]
    timeout_ms = int(values.answer_timeout_ms)
    # Checked before anything runs: a report in docs/results must come from committed code.
    git = git_state()
    assert_traceable(values.out, git)

    def built_at() -> str:
        return str(values.index_built_at or index_built_at(index_path))

    dataset = load_legal_eval_dataset(dataset_path)
    graph = ProvisionGraph.from_file(corpus_path)
    history = HistoricalProvisionStore.from_file(history_path)
    composer_errors: list[dict[str, str]] = []
    inner_composer = create_composer(values.composer, timeout_ms)
    composer = ErrorLoggingComposer(inner_composer, composer_errors)

    fallback = float(values.fallback_max_top_score)
    configs = [item.strip() for item in values.routers.split(',')] if values.routers else []
    options = {config: router_options(config, fallback) for config in configs}
    # The index retriever is warmed first, as the server does at startup, so
    # latency reflects a running service rather than one cold read.
    index_retriever = (
        CorpusIndexRetriever(index_path, built_at(), **(options[configs[0]] if configs else {}))
        if values.corpus_mode == 'index'
        else None
    )
    warm_up_ms = index_retriever.warm_up() if index_retriever else 0
    candidates = int(values.rerank_candidates)
    embedding_scorer: EmbeddingScorer | None = None
    configurations: list[tuple[str, RagRetriever]] = []
    if values.corpus_mode == 'index':
        assert index_retriever is not None
        if configs:
            for position, config in enumerate(configs):
                retriever: RagRetriever = (
                    index_retriever
                    if position == 0
                    else CorpusIndexRetriever(index_path, built_at(), **options[config])
                )
                parts = config.split('+')
                if 'rerank' in parts:
                    retriever = RerankingRetriever(retriever, CrossEncoderScorer(), candidates=candidates)
                elif 'embed' in parts:
                    embedding_scorer = embedding_scorer or create_azure_embedding_scorer()
                    # Whole pages: the embedding model reads up to 8,191 tokens.
                    retriever = RerankingRetriever(
                        retriever, embedding_scorer, candidates=candidates, window_characters=10_000
                    )
                configurations.append((f'index-{config}', retriever))
        else:
            configurations.append(('index', index_retriever))
            if values.hybrid:
                endpoint = os.environ.get('AZURE_OPENAI_ENDPOINT')
                deployment = os.environ.get('AZURE_OPENAI_EMBEDDING_DEPLOYMENT')
                if not endpoint or not deployment:
                    raise SystemExit('--hybrid needs AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_EMBEDDING_DEPLOYMENT')
                version = os.environ.get('AZURE_OPENAI_API_VERSION', '2025-04-01-preview')
                configurations.append(
                    (
                        'index-hybrid',
                        HybridRetriever(index_retriever, index_path, create_embedder(endpoint, deployment, version)),
                    )
                )
    else:
        configurations = [
            ('flat', LegalSectionJsonRetriever.open(corpus_path, SECTIONS_RETRIEVED_AT)),
            (
                'connected',
                ProvisionExpansionRetriever(
                    LegalSectionJsonRetriever.open(corpus_path, SECTIONS_RETRIEVED_AT), graph, SECTIONS_RETRIEVED_AT
                ),
            ),
        ]

    only = [item.strip() for item in values.only.split(',')] if values.only else None
    runs: list[PipelineEvalRun] = []
    usage_by_run: dict[str, dict[str, Any]] = {}
    for label, retriever in configurations:
        if only and label not in only:
            continue
        before = usage_of(inner_composer)
        recorder = (
            RecordingAnswerVerifier(DeterministicClaimVerifier()) if values.verification == 'deterministic' else None
        )
        service = LegalRagService(retriever, composer, timeout_ms, recorder, 0.5, history, float(values.min_confidence))
        runs.append(
            await run_pipeline_evaluation(
                service,
                dataset,
                label,
                result_limit=result_limit,
                repeats=repeats,
                splits=splits,
                recorder=recorder,
                pause_between_cases_ms=int(values.pause_ms),
            )
        )
        usage_by_run[label] = usage_delta(before, usage_of(inner_composer), values)

    corpus_description = 'the SQLite corpus index' if values.corpus_mode == 'index' else 'parsed Companies Act sections'
    deterministic = composer.mode == 'deterministic_extract'
    report = {
        'generatedAt': dt.datetime.now(dt.UTC).isoformat(timespec='milliseconds').replace('+00:00', 'Z'),
        'evidenceClass': (
            f'local end-to-end LegalRagService run over {corpus_description} with the deterministic extract composer '
            '(no language model); measures retrieval, citation, verification and abstention behaviour, not '
            'generated-answer quality; not Azure Search; not lawyer-reviewed'
            if deterministic
            else f'local end-to-end LegalRagService run with the Azure OpenAI composer '
            f'({os.environ.get("AZURE_OPENAI_GENERATION_DEPLOYMENT", "unknown deployment")}) over '
            f'{corpus_description} (local retrieval, not Azure Search); not lawyer-reviewed'
        ),
        'implementation': 'python',
        'codeRevision': git.revision,
        'workingTreeDirty': git.dirty,
        'composer': composer.mode,
        'verification': values.verification,
        'resultLimit': result_limit,
        'repeats': repeats,
        'answerTimeoutMs': timeout_ms,
        'minimumConfidence': float(values.min_confidence),
        'routers': {config: router_report(options[config]) for config in configs},
        'indexWarmUpMs': round(warm_up_ms),
        'splits': splits or ['all'],
        'dataset': {
            'path': relative_path(dataset_path),
            'sha256': sha256_file(dataset_path),
            'reviewStatus': dataset.review_status,
        },
        'corpus': (
            {
                'mode': 'index',
                'path': relative_path(index_path),
                'builtAt': built_at(),
                'sha256': sha256_file(index_path),
            }
            if values.corpus_mode == 'index'
            else {'mode': 'sections', 'path': relative_path(corpus_path), 'sha256': sha256_file(corpus_path)}
        ),
        'history': {'path': relative_path(history_path), 'sha256': sha256_file(history_path)},
        'modelUsage': None if deterministic else usage_by_run,
        'rerankEmbeddingTokens': embedding_scorer.tokens if embedding_scorer else None,
        'composerErrors': composer_errors,
        'runs': runs,
    }
    serialized = dumps(report, indent=2) + '\n'
    if values.out:
        Path(values.out).write_text(serialized, encoding='utf-8', newline='\n')
    sys.stdout.write(summary_table(runs) + '\n')
    if not deterministic:
        for label, usage in usage_by_run.items():
            sys.stdout.write(
                f'{label} model usage: {usage["calls"]} calls, {usage["promptTokens"]} input '
                f'({usage["cachedPromptTokens"]} cached), {usage["completionTokens"]} output '
                f'({usage["reasoningTokens"]} reasoning) tokens, cost INR {usage["costInr"]:.4f}\n'
            )
    if not values.out:
        sys.stdout.write(serialized)


if __name__ == '__main__':
    asyncio.run(main())
