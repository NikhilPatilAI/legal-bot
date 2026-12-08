"""HTTP API and configuration."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from legal_bot.app import build_app
from legal_bot.config import ConfigurationError, load_config
from legal_bot.rag_service import ProgressReporter, RagProgressEvent
from legal_bot.types import CategoryStatus, RagCorpusStatus, RagQueryInput

STATUS = RagCorpusStatus(
    state='ready',
    index_schema_version='legal-bot-corpus-index-v1',
    last_successful_ingestion_at='2026-09-02T00:00:00.000Z',
    categories=[CategoryStatus('companies', 1, 499, 'enabled')],
    limitations=['Legal currentness is unverified.'],
)
API_KEY = 'k' * 40


class FakeService:
    def __init__(self) -> None:
        self.calls: list[RagQueryInput] = []
        self.progress = False

    def status(self) -> RagCorpusStatus:
        return STATUS

    async def query(self, query: RagQueryInput, request_id: str, report: ProgressReporter | None = None) -> Any:
        self.calls.append(query)
        if self.progress and report:
            report(RagProgressEvent('checking_scope', 'Checking the question'))
            report(RagProgressEvent('retrieving_sources', 'Retrieving sources'))
            report(RagProgressEvent('drafting_answer', 'Drafting an answer'))
        return {'answer': 'Grounded answer', 'abstained': False}


def client(environment: dict[str, str] | None = None) -> tuple[TestClient, FakeService]:
    service = FakeService()
    config = load_config({'APP_ENV': 'test', **(environment or {})})
    return TestClient(build_app(config, service)), service


QUESTION = {'question': 'What does section 188 cover?'}


def test_liveness_and_readiness_need_no_key() -> None:
    app, _ = client({'API_KEYS': API_KEY})
    assert app.get('/health').json() == {'status': 'ok'}
    assert app.get('/ready').json() == {'status': 'ready'}


def test_requires_a_valid_api_key_when_keys_are_configured() -> None:
    app, service = client({'API_KEYS': API_KEY})
    missing = app.post('/v1/ask', json=QUESTION)
    wrong = app.post('/v1/ask', json=QUESTION, headers={'authorization': f'Bearer {"x" * 40}'})
    assert missing.status_code == 401
    assert 'application/problem+json' in missing.headers['content-type']
    assert missing.json()['code'] == 'authentication_required'
    assert wrong.status_code == 401
    assert app.get('/v1/status').status_code == 401
    assert service.calls == []

    allowed = app.post('/v1/ask', json=QUESTION, headers={'authorization': f'Bearer {API_KEY}'})
    assert allowed.status_code == 200
    assert allowed.headers['cache-control'] == 'no-store'
    (call,) = service.calls
    assert (call.legal_category, call.jurisdiction, call.result_limit) == ('all', 'India', 6)


def test_rejects_malformed_questions_with_a_problem_document() -> None:
    app, _ = client()
    response = app.post('/v1/ask', json={'question': '', 'extra': True})
    assert response.status_code == 422
    assert response.json()['code'] == 'validation_failed'
    assert response.json()['type'] == 'urn:legal-bot:problem:validation-failed'
    assert app.post('/v1/ask', json={**QUESTION, 'resultLimit': 11}).status_code == 422
    assert app.post('/v1/ask', json={**QUESTION, 'asOfDate': '2020-02-30'}).status_code == 422


def test_rejects_oversized_bodies() -> None:
    app, _ = client()
    response = app.post(
        '/v1/ask', content=json.dumps({'question': 'x' * 20_000}), headers={'content-type': 'application/json'}
    )
    assert response.status_code == 413


def test_gives_up_on_a_request_body_that_stalls() -> None:
    import asyncio

    from starlette.requests import Request

    from legal_bot.app import read_limited_body
    from legal_bot.errors import AppError

    async def stalled_receive() -> dict[str, Any]:
        await asyncio.Event().wait()
        return {}

    scope = {'type': 'http', 'method': 'POST', 'headers': [(b'content-type', b'application/json')]}
    with pytest.raises(AppError) as caught:
        asyncio.run(read_limited_body(Request(scope, stalled_receive), timeout_s=0.05))
    assert (caught.value.status_code, caught.value.code) == (408, 'request_timeout')


def test_streams_progress_events() -> None:
    app, service = client()
    service.progress = True
    response = app.post('/v1/ask', json=QUESTION, headers={'accept': 'application/x-ndjson'})
    assert response.status_code == 200
    assert 'application/x-ndjson' in response.headers['content-type']
    events = [json.loads(line) for line in response.text.strip().split('\n')]
    assert [event['type'] for event in events] == ['progress', 'progress', 'progress', 'result']


def test_echoes_a_valid_request_id_and_sets_security_headers() -> None:
    app, _ = client()
    request_id = '0f6f6c2e-5a3b-4c47-9f7e-3a5c0d9a1b2c'
    response = app.get('/health', headers={'x-request-id': request_id})
    assert response.headers['x-request-id'] == request_id
    assert "default-src 'self'" in response.headers['content-security-policy']
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert app.get('/health', headers={'x-request-id': 'not-an-id'}).headers['x-request-id'] != 'not-an-id'


def test_limits_questions_per_minute() -> None:
    app, _ = client({'ASK_RATE_LIMIT_PER_MINUTE': '2'})
    codes = [app.post('/v1/ask', json=QUESTION).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_refuses_production_without_api_keys_unless_public_demo() -> None:
    with pytest.raises(ConfigurationError, match='API_KEYS'):
        load_config({'APP_ENV': 'production'})
    assert load_config({'APP_ENV': 'production', 'PUBLIC_DEMO': 'true'}).auth.public_demo
    with pytest.raises(ConfigurationError, match='at least 32'):
        load_config({'API_KEYS': 'short'})


def test_requires_azure_settings_for_the_azure_composer() -> None:
    with pytest.raises(ConfigurationError, match='AZURE_OPENAI_ENDPOINT'):
        load_config({'COMPOSER': 'azure_openai'})


def test_selective_answering_is_off_unless_a_threshold_is_set() -> None:
    azure = {
        'COMPOSER': 'azure_openai',
        'AZURE_OPENAI_ENDPOINT': 'https://example.openai.azure.com/',
        'AZURE_OPENAI_GENERATION_DEPLOYMENT': 'model',
    }
    assert load_config({}).rag.confidence_threshold == 0
    assert load_config(azure).rag.confidence_threshold == 0
    assert load_config({**azure, 'CONFIDENCE_THRESHOLD': '0'}).rag.confidence_threshold == 0
    with pytest.raises(ConfigurationError):
        load_config({'CONFIDENCE_THRESHOLD': '2'})
