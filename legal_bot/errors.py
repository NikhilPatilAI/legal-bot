"""Errors with an HTTP status and a stable code, rendered as RFC 9457 problems."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def to_problem(error: BaseException, request_id: str, instance: str, production: bool) -> dict[str, Any]:
    if isinstance(error, AppError):
        problem: dict[str, Any] = {
            'type': f'urn:legal-bot:problem:{error.code.replace("_", "-")}',
            'title': error.message,
            'status': error.status_code,
            'detail': error.message,
            'instance': instance,
            'code': error.code,
            'requestId': request_id,
        }
        if error.details is not None:
            problem['errors'] = error.details
        return problem
    return {
        'type': 'urn:legal-bot:problem:internal-error',
        'title': 'Internal server error',
        'status': 500,
        'detail': 'The request could not be completed.' if production else str(error) or 'Unknown error',
        'instance': instance,
        'code': 'internal_error',
        'requestId': request_id,
    }
