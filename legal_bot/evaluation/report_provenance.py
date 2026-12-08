"""A number in the docs must be traceable to the exact code that produced it.
Reports saved under docs/results are therefore refused unless every change is
committed; scratch reports elsewhere are not restricted."""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GitState:
    revision: str | None
    # Uncommitted changes outside docs/results. Saved reports cannot change
    # what a run measures, so writing one must not block the next run.
    dirty: bool | None


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ['git', *args], check=True, capture_output=True, text=True, encoding='utf-8'
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_state() -> GitState:
    status = _git('status', '--porcelain', '--', '.', ':!docs/results')
    return GitState(_git('rev-parse', 'HEAD'), None if status is None else len(status) > 0)


def assert_traceable(out_path: str | None, state: GitState) -> None:
    if not out_path:
        return
    target = os.path.relpath(Path(out_path.replace('\\', '/')).resolve(), Path.cwd()).replace('\\', '/')
    if not target.startswith('docs/results/'):
        return
    if state.revision is None or state.dirty is None:
        raise RuntimeError('A report in docs/results needs a known git revision')
    if state.dirty:
        raise RuntimeError(
            'A report in docs/results cannot be made with uncommitted changes; commit first or write to reports/'
        )


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()
