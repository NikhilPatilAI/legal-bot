"""Wires the answer pipeline from configuration:
retriever (+ connected-provision expansion) -> composer -> claim verifier,
with optional point-in-time history."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from legal_bot.config import AppConfig
from legal_bot.generation.azure_openai import (
    AzureHybridRagRetriever,
    AzureOpenAiComposer,
    create_embedder,
    create_generation_client,
)
from legal_bot.rag_service import DeterministicExtractComposer, LegalRagService, RagComposer, RagRetriever
from legal_bot.retrieval.corpus_index_retriever import CorpusIndexRetriever
from legal_bot.retrieval.hybrid_retriever import HybridRetriever
from legal_bot.retrieval.legal_section_json_retriever import LegalSectionJsonRetriever
from legal_bot.retrieval.provision_expansion_retriever import ProvisionExpansionRetriever
from legal_bot.retrieval.provision_graph import ProvisionGraph
from legal_bot.temporal.historical_provision_store import HistoricalProvisionStore
from legal_bot.verification.claim_verifier import DeterministicClaimVerifier

# When the bundled Companies Act section corpus was downloaded from its
# official source (see data/sections/SOURCE.md).
SECTIONS_RETRIEVED_AT = '2026-09-01T12:54:17.027Z'


def create_rag_service(config: AppConfig) -> LegalRagService:
    rag = config.rag
    history_path = Path(rag.history_path).resolve() if rag.history_path else None
    history = (
        HistoricalProvisionStore.from_file(history_path, rag.history_minimum_date_evidence)
        if history_path and history_path.exists()
        else None
    )
    return LegalRagService(
        create_retriever(config),
        create_composer(config),
        rag.answer_timeout_ms,
        DeterministicClaimVerifier() if rag.verification == 'deterministic' else None,
        0.5,
        history,
        rag.confidence_threshold,
    )


def create_retriever(config: AppConfig) -> RagRetriever:
    rag = config.rag
    azure = rag.azure
    if rag.retriever == 'sections':
        # Definitions and cross-referenced sections are added within the same
        # evidence budget, so "what is a small company" also sees section 2(85).
        path = Path(rag.sections_path).resolve()
        return ProvisionExpansionRetriever(
            LegalSectionJsonRetriever.open(path, SECTIONS_RETRIEVED_AT),
            ProvisionGraph.from_file(path),
            SECTIONS_RETRIEVED_AT,
        )
    if rag.retriever == 'index':
        path = Path(rag.index_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f'Corpus index not found at {path}. Build it with: legal-bot ingest')
        retriever = CorpusIndexRetriever(path, index_built_at(path))
        # Pre-read the index file so the first question is not slowed by a cold
        # disk read. In the background: the server keeps answering meanwhile.
        threading.Thread(target=retriever.warm_up, daemon=True).start()
        if not rag.hybrid:
            return retriever
        assert azure.openai_endpoint and azure.embedding_deployment
        return HybridRetriever(
            retriever,
            path,
            create_embedder(azure.openai_endpoint, azure.embedding_deployment, azure.openai_api_version),
        )
    assert azure.search_endpoint and azure.search_index_name and azure.openai_endpoint
    assert azure.embedding_deployment
    return AzureHybridRagRetriever(
        azure.search_endpoint,
        azure.search_index_name,
        azure.openai_endpoint,
        azure.embedding_deployment,
        azure.openai_api_version,
    )


def create_composer(config: AppConfig) -> RagComposer:
    rag = config.rag
    if rag.composer != 'azure_openai' and rag.retriever != 'azure_search':
        return DeterministicExtractComposer()
    assert rag.azure.openai_endpoint and rag.azure.generation_deployment
    return AzureOpenAiComposer(
        create_generation_client(
            rag.azure.openai_endpoint,
            rag.azure.generation_deployment,
            rag.azure.openai_api_version,
            rag.answer_timeout_ms,
        ),
        rag.azure.generation_deployment,
    )


def index_built_at(index_path: str | Path) -> str:
    """The build time recorded by `legal-bot ingest`, reported as the corpus date."""
    database = sqlite3.connect(f'file:{Path(index_path).resolve().as_posix()}?mode=ro', uri=True)
    try:
        has_table = database.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'index_metadata'"
        ).fetchone()
        row = (
            database.execute("SELECT value FROM index_metadata WHERE key = 'built_at'").fetchone()
            if has_table
            else None
        )
        if not row:
            raise ValueError('The index has no build metadata; rebuild it with legal-bot ingest')
        return str(row[0])
    finally:
        database.close()
