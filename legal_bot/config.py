"""Runtime settings from environment variables, validated once at start-up, so a
misconfigured deployment fails immediately with a clear message instead of
failing on the first user question."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator


def _url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        raise ValueError('Expected a URL')
    return value


def _flag(value: str) -> bool:
    return value == 'true'


Url = Annotated[str, AfterValidator(_url)]
Flag = Literal['true', 'false']


class Environment(BaseModel):
    model_config = ConfigDict(extra='ignore')

    APP_ENV: Literal['development', 'test', 'production'] = 'development'
    HOST: str = '127.0.0.1'
    PORT: Annotated[int, Field(ge=1, le=65_535)] = 3000
    LOG_LEVEL: Literal['critical', 'error', 'warning', 'info', 'debug'] = 'info'

    # Where evidence comes from:
    #   index        - the SQLite FTS5 index built by `legal-bot ingest` from PDFs;
    #   sections     - the bundled Companies Act, 2013 section corpus, with
    #                  connected-provision expansion and amendment history;
    #   azure_search - an Azure AI Search hybrid (keyword + vector) index.
    RETRIEVER: Literal['sections', 'index', 'azure_search'] = 'index'
    SECTIONS_PATH: str = 'data/sections/companies-act-2013.sections.json'
    INDEX_PATH: str = 'data/index/legal-bot.sqlite'
    # Index mode: also search stored embeddings and merge with BM25 (Reciprocal
    # Rank Fusion). Needs scripts/build_embeddings.py and an embedding deployment.
    HYBRID_RETRIEVAL: Flag = 'false'
    # Point-in-time answers ("as of 1 March 2020") for provisions with recorded
    # amendment history. Empty disables historical lookups.
    HISTORY_PATH: str = 'data/history/companies-act-2013.history.json'
    # Which amendment dates may be used: only dates confirmed by a primary
    # source, or also dates corroborated by secondary official sources.
    HISTORY_MIN_DATE_EVIDENCE: Literal['primary_source_verified', 'secondary_corroborated'] = 'primary_source_verified'
    # How answers are written: verbatim extracts (no model, free) or Azure
    # OpenAI generation over the retrieved evidence (billable per token).
    COMPOSER: Literal['extract', 'azure_openai'] = 'extract'
    # Every drafted answer is checked claim by claim against the evidence and
    # withheld when it fails. Only switch off to measure the verifier's effect.
    VERIFICATION: Literal['deterministic', 'off'] = 'deterministic'
    # Azure OpenAI latency varies under quota pressure; 30 s cut off 15% of
    # answers in the blind test, so the default is 60 s.
    ANSWER_TIMEOUT_MS: Annotated[int, Field(ge=1_000, le=120_000)] = 60_000
    # Unset: off. On 101 pooled dev answers precision was about 88% at every
    # useful threshold, so held-out-5 ran with it off (docs/EVALUATION.md).
    CONFIDENCE_THRESHOLD: Annotated[float, Field(ge=0, le=1)] | None = None

    AZURE_OPENAI_ENDPOINT: Url | None = None
    AZURE_OPENAI_GENERATION_DEPLOYMENT: Annotated[str, Field(min_length=1)] | None = None
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: Annotated[str, Field(min_length=1)] | None = None
    AZURE_OPENAI_API_VERSION: Annotated[str, Field(min_length=1)] = '2025-04-01-preview'
    AZURE_SEARCH_ENDPOINT: Url | None = None
    AZURE_SEARCH_INDEX: Annotated[str, Field(min_length=1)] | None = None

    # API protection. With API keys set, POST /v1/ask needs
    # "Authorization: Bearer <key>". Production requires keys unless the
    # deployment is explicitly a public demo.
    API_KEYS: str | None = None
    PUBLIC_DEMO: Flag = 'false'
    CORS_ORIGINS: str | None = None
    ASK_RATE_LIMIT_PER_MINUTE: Annotated[int, Field(ge=1, le=600)] = 20
    TRUST_PROXY: Flag = 'false'

    @model_validator(mode='after')
    def _consistent(self) -> Environment:
        keys = split_list(self.API_KEYS)
        problems = []
        if any(len(key) < 32 for key in keys):
            problems.append('API_KEYS: Each API key must be at least 32 characters long')
        if self.APP_ENV == 'production' and not keys and self.PUBLIC_DEMO != 'true':
            problems.append('API_KEYS: Production requires API_KEYS, or PUBLIC_DEMO=true for an open demo')
        generation = self.COMPOSER == 'azure_openai' or self.RETRIEVER == 'azure_search'
        if generation and (not self.AZURE_OPENAI_ENDPOINT or not self.AZURE_OPENAI_GENERATION_DEPLOYMENT):
            problems.append(
                'AZURE_OPENAI_ENDPOINT: Azure OpenAI needs AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_GENERATION_DEPLOYMENT'
            )
        if self.HYBRID_RETRIEVAL == 'true' and (
            not self.AZURE_OPENAI_ENDPOINT or not self.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
        ):
            problems.append(
                'HYBRID_RETRIEVAL: Hybrid retrieval needs AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_EMBEDDING_DEPLOYMENT'
            )
        if self.RETRIEVER == 'azure_search' and (
            not self.AZURE_SEARCH_ENDPOINT or not self.AZURE_SEARCH_INDEX or not self.AZURE_OPENAI_EMBEDDING_DEPLOYMENT
        ):
            problems.append(
                'AZURE_SEARCH_ENDPOINT: Azure AI Search needs AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_INDEX and '
                'AZURE_OPENAI_EMBEDDING_DEPLOYMENT'
            )
        if problems:
            raise ValueError('; '.join(problems))
        return self


def split_list(value: str | None) -> list[str]:
    return [item.strip() for item in (value or '').split(',') if item.strip()]


@dataclass(frozen=True)
class HttpConfig:
    host: str
    port: int
    log_level: str
    cors_origins: list[str]
    trust_proxy: bool
    ask_rate_limit_per_minute: int


@dataclass(frozen=True)
class AuthConfig:
    api_keys: list[str]
    public_demo: bool


@dataclass(frozen=True)
class AzureConfig:
    openai_endpoint: str | None
    generation_deployment: str | None
    embedding_deployment: str | None
    openai_api_version: str
    search_endpoint: str | None
    search_index_name: str | None


@dataclass(frozen=True)
class RagConfig:
    retriever: Literal['sections', 'index', 'azure_search']
    sections_path: str
    index_path: str
    hybrid: bool
    history_path: str | None
    history_minimum_date_evidence: Literal['primary_source_verified', 'secondary_corroborated']
    composer: Literal['extract', 'azure_openai']
    verification: Literal['deterministic', 'off']
    answer_timeout_ms: int
    confidence_threshold: float
    azure: AzureConfig


@dataclass(frozen=True)
class AppConfig:
    environment: Literal['development', 'test', 'production']
    http: HttpConfig
    auth: AuthConfig
    rag: RagConfig


class ConfigurationError(ValueError):
    pass


def load_config(source: Mapping[str, str] | None = None) -> AppConfig:
    values = dict(os.environ if source is None else source)
    try:
        env = Environment.model_validate(
            {key: value for key, value in values.items() if value != ''}
            | ({'HISTORY_PATH': ''} if values.get('HISTORY_PATH') == '' else {})
        )
    except ValidationError as error:
        problems = '\n'.join(
            f'  - {".".join(str(part) for part in issue["loc"]) or "environment"}: {issue["msg"]}'
            for issue in error.errors()
        )
        raise ConfigurationError(f'Invalid configuration:\n{problems}') from None
    return AppConfig(
        environment=env.APP_ENV,
        http=HttpConfig(
            host=env.HOST,
            port=env.PORT,
            log_level=env.LOG_LEVEL,
            cors_origins=split_list(env.CORS_ORIGINS),
            trust_proxy=_flag(env.TRUST_PROXY),
            ask_rate_limit_per_minute=env.ASK_RATE_LIMIT_PER_MINUTE,
        ),
        auth=AuthConfig(api_keys=split_list(env.API_KEYS), public_demo=_flag(env.PUBLIC_DEMO)),
        rag=RagConfig(
            retriever=env.RETRIEVER,
            sections_path=env.SECTIONS_PATH,
            index_path=env.INDEX_PATH,
            hybrid=_flag(env.HYBRID_RETRIEVAL),
            history_path=env.HISTORY_PATH or None,
            history_minimum_date_evidence=env.HISTORY_MIN_DATE_EVIDENCE,
            composer=env.COMPOSER,
            verification=env.VERIFICATION,
            answer_timeout_ms=env.ANSWER_TIMEOUT_MS,
            confidence_threshold=env.CONFIDENCE_THRESHOLD or 0,
            azure=AzureConfig(
                openai_endpoint=env.AZURE_OPENAI_ENDPOINT,
                generation_deployment=env.AZURE_OPENAI_GENERATION_DEPLOYMENT,
                embedding_deployment=env.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                openai_api_version=env.AZURE_OPENAI_API_VERSION,
                search_endpoint=env.AZURE_SEARCH_ENDPOINT,
                search_index_name=env.AZURE_SEARCH_INDEX,
            ),
        ),
    )
