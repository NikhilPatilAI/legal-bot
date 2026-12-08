"""HTTP API.

  GET  /health       liveness (process is up)
  GET  /ready        readiness (corpus loaded)
  GET  /v1/status    corpus coverage and limitations
  POST /v1/ask       answer a question (JSON, or NDJSON progress stream)
  GET  /             browser UI

Logs carry method, status, duration and request id only: never questions,
answers, URLs with query strings, or headers.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Protocol

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from legal_bot.config import AppConfig
from legal_bot.errors import AppError, to_problem
from legal_bot.jsonable import to_json
from legal_bot.jsregex import js_re
from legal_bot.rag_service import ProgressReporter, RagProgressEvent, RagQueryResult
from legal_bot.types import RagCorpusStatus, RagQueryInput

BODY_LIMIT = 16_384
# A question body is at most 16 KB; a client that takes longer than this to
# send it is dropped rather than holding the connection open.
BODY_READ_TIMEOUT_S = 10.0
GENERAL_RATE_LIMIT_PER_MINUTE = 120
REQUEST_ID = js_re(r'^[0-9a-f-]{36}$', 'iu')
CONTENT_SECURITY_POLICY = (
    "default-src 'self';script-src 'self';style-src 'self';img-src 'self' data:;connect-src 'self';"
    "object-src 'none';frame-ancestors 'none';base-uri 'none';form-action 'self'"
)
SECURITY_HEADERS = {
    'content-security-policy': CONTENT_SECURITY_POLICY,
    'cross-origin-opener-policy': 'same-origin',
    'cross-origin-resource-policy': 'same-origin',
    'origin-agent-cluster': '?1',
    'referrer-policy': 'no-referrer',
    'strict-transport-security': 'max-age=31536000; includeSubDomains',
    'x-content-type-options': 'nosniff',
    'x-dns-prefetch-control': 'off',
    'x-download-options': 'noopen',
    'x-frame-options': 'SAMEORIGIN',
    'x-permitted-cross-domain-policies': 'none',
    'x-xss-protection': '0',
}

log = logging.getLogger('legal_bot.http')


class LegalRagClient(Protocol):
    def status(self) -> RagCorpusStatus: ...

    async def query(
        self, query: RagQueryInput, request_id: str, report_progress: ProgressReporter | None = None
    ) -> RagQueryResult: ...


class AskBody(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    question: Annotated[str, Field(min_length=1, max_length=4_000)]
    # Optional filter: "gst", "trademarks", "companies", ... or "all".
    legalCategory: Annotated[str, Field(min_length=1, max_length=100)] | None = None  # noqa: N815
    # Answer as the law stood on this date (point-in-time questions).
    asOfDate: str | None = None  # noqa: N815
    resultLimit: Annotated[int, Field(ge=1, le=10)] = 6  # noqa: N815

    @field_validator('asOfDate')
    @classmethod
    def _date(cls, value: str | None) -> str | None:
        if value is not None:
            if len(value) != 10:
                raise ValueError('Expected a date')
            dt.date.fromisoformat(value)
        return value


@dataclass
class RateLimiter:
    """Fixed one-minute windows per client address, in memory (one process)."""

    limit: int
    windows: dict[str, tuple[int, int]]

    def allow(self, client: str) -> bool:
        window = int(time.monotonic() // 60)
        start, count = self.windows.get(client, (window, 0))
        if start != window:
            start, count = window, 0
        if count >= self.limit:
            return False
        self.windows[client] = (start, count + 1)
        if len(self.windows) > 10_000:
            self.windows = {key: value for key, value in self.windows.items() if value[0] == window}
        return True


def api_key_guard(keys: list[str]) -> Callable[[Request], None]:
    """Bearer API keys, compared by SHA-256 digest in constant time so response
    timing does not reveal how much of a guessed key was right. With no keys
    configured (local development or an explicit public demo) access is open."""
    digests = [hashlib.sha256(key.encode('utf-8')).digest() for key in keys]
    bearer = js_re(r'^Bearer\s+(\S+)$', 'u')

    def authorize(request: Request) -> None:
        if not digests:
            return
        found = bearer.search(request.headers.get('authorization', ''))
        if not found:
            raise AppError(401, 'authentication_required', 'An API key is required')
        presented = hashlib.sha256(found.group(1).encode('utf-8')).digest()
        if not any([hmac.compare_digest(digest, presented) for digest in digests]):
            raise AppError(401, 'authentication_required', 'The API key is not valid')

    return authorize


def build_app(config: AppConfig, rag_service: LegalRagClient, web_root: str | Path | None = None) -> FastAPI:
    production = config.environment == 'production'
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    authorize = api_key_guard(config.auth.api_keys)
    general_limit = RateLimiter(GENERAL_RATE_LIMIT_PER_MINUTE, {})
    ask_limit = RateLimiter(config.http.ask_rate_limit_per_minute, {})
    origins = set(config.http.cors_origins)

    def client_address(request: Request) -> str:
        forwarded = request.headers.get('x-forwarded-for')
        if config.http.trust_proxy and forwarded:
            return forwarded.split(',')[0].strip()
        return request.client.host if request.client else 'unknown'

    def problem(error: BaseException, request: Request, route: str) -> JSONResponse:
        document = to_problem(error, request.state.request_id, route, production)
        if document['status'] >= 500:
            log.error('request failed', extra={'code': document['code'], 'request_id': request.state.request_id})
        return JSONResponse(document, status_code=document['status'], media_type='application/problem+json')

    @app.middleware('http')
    async def protect(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        started = time.perf_counter()
        given = request.headers.get('x-request-id', '')
        request.state.request_id = given if REQUEST_ID.search(given) else str(uuid.uuid4())
        origin = request.headers.get('origin')
        if request.method == 'OPTIONS' and origin and origin in origins:
            response: Response = Response(status_code=204)
            response.headers['access-control-allow-methods'] = 'GET,POST'
            response.headers['access-control-allow-headers'] = 'authorization,content-type,accept,x-request-id'
        elif not general_limit.allow(client_address(request)):
            response = problem(
                AppError(429, 'rate_limited', 'Too many questions; try again in a minute'), request, request.url.path
            )
        else:
            try:
                response = await call_next(request)
            except Exception as error:  # noqa: BLE001
                response = problem(error, request, request.url.path)
        if origin and origin in origins:
            response.headers['access-control-allow-origin'] = origin
            response.headers['access-control-expose-headers'] = 'x-request-id'
            response.headers['vary'] = 'Origin'
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        response.headers['x-request-id'] = request.state.request_id
        log.info(
            'request completed',
            extra={
                'method': request.method,
                'status': response.status_code,
                'request_id': request.state.request_id,
                'duration_ms': round((time.perf_counter() - started) * 1000),
            },
        )
        return response

    @app.exception_handler(AppError)
    async def app_error(request: Request, error: AppError) -> JSONResponse:
        return problem(error, request, request.url.path)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, error: Exception) -> JSONResponse:
        return problem(error, request, request.url.path)

    @app.get('/health')
    async def health() -> dict[str, str]:
        return {'status': 'ok'}

    @app.get('/ready')
    async def ready() -> JSONResponse:
        try:
            status = await asyncio.to_thread(rag_service.status)
        except Exception:  # noqa: BLE001
            return JSONResponse({'status': 'not_ready'}, status_code=503)
        if status.state == 'ready':
            return JSONResponse({'status': 'ready'})
        return JSONResponse({'status': 'not_ready'}, status_code=503)

    @app.get('/v1/status')
    async def corpus_status(request: Request) -> dict[str, Any]:
        authorize(request)
        return {'data': to_json(await asyncio.to_thread(rag_service.status))}

    @app.post('/v1/ask', response_model=None)
    async def ask(request: Request) -> Response:
        authorize(request)
        if not ask_limit.allow(client_address(request)):
            raise AppError(429, 'rate_limited', 'Too many questions; try again in a minute')
        body = await read_limited_body(request)
        try:
            parsed = AskBody.model_validate(json.loads(body))
        except (ValueError, ValidationError) as error:
            raise AppError(422, 'validation_failed', 'Request validation failed') from error
        query = RagQueryInput(
            question=parsed.question,
            legal_category=parsed.legalCategory or 'all',
            jurisdiction='India',
            # The evaluations run with 6 passages.
            result_limit=parsed.resultLimit,
            as_of_date=parsed.asOfDate,
        )
        if 'application/x-ndjson' not in request.headers.get('accept', ''):
            result = await rag_service.query(query, request.state.request_id)
            return JSONResponse({'data': to_json(result)}, headers={'cache-control': 'no-store'})
        return StreamingResponse(
            stream_progress(rag_service, query, request.state.request_id, production),
            media_type='application/x-ndjson; charset=utf-8',
            headers={'cache-control': 'no-store, no-transform', 'x-accel-buffering': 'no'},
        )

    if web_root:
        app.mount('/', StaticFiles(directory=Path(web_root).resolve(), html=True), name='web')
    return app


async def read_limited_body(request: Request, timeout_s: float = BODY_READ_TIMEOUT_S) -> bytes:
    declared = request.headers.get('content-length')
    if declared and declared.isdigit() and int(declared) > BODY_LIMIT:
        raise AppError(413, 'payload_too_large', 'The request body is too large')
    if 'application/json' not in request.headers.get('content-type', ''):
        raise AppError(415, 'unsupported_media_type', 'Send the question as application/json')
    body = b''
    try:
        async with asyncio.timeout(timeout_s):
            async for chunk in request.stream():
                body += chunk
                if len(body) > BODY_LIMIT:
                    raise AppError(413, 'payload_too_large', 'The request body is too large')
    except TimeoutError as error:
        raise AppError(408, 'request_timeout', 'The request body was not received in time') from error
    return body


async def stream_progress(
    rag_service: LegalRagClient, query: RagQueryInput, request_id: str, production: bool
) -> AsyncIterator[str]:
    """Progress events ("retrieving sources", "drafting answer") and the final
    result as newline-delimited JSON, so the UI can show what is happening
    during a slow model call. A client disconnect cancels the pipeline."""
    events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def report(event: RagProgressEvent) -> None:
        events.put_nowait({'type': 'progress', 'data': to_json(event)})

    async def run() -> None:
        try:
            result = await rag_service.query(query, request_id, report)
            events.put_nowait({'type': 'result', 'data': to_json(result)})
        except Exception as error:  # noqa: BLE001
            events.put_nowait({'type': 'error', 'error': to_problem(error, request_id, '/v1/ask', production)})
        finally:
            events.put_nowait(None)

    task = asyncio.create_task(run())
    try:
        while (event := await events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False, separators=(',', ':')) + '\n'
    finally:
        task.cancel()


class JsonFormatter(logging.Formatter):
    """One JSON object per line with structured fields only."""

    FIELDS = ('method', 'status', 'request_id', 'duration_ms', 'code', 'signal')

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            'time': dt.datetime.fromtimestamp(record.created, dt.UTC).isoformat(),
            'level': record.levelname.lower(),
            'msg': record.getMessage(),
        }
        for name in self.FIELDS:
            if hasattr(record, name):
                entry[name] = getattr(record, name)
        return json.dumps(entry)


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger('legal_bot')
    root.handlers = [handler]
    root.setLevel(level.upper())
    root.propagate = False
