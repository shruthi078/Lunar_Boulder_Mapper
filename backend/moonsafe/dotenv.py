"""Lightweight .env reader so local API keys and paths work without external dependencies."""

from __future__ import annotations

import os
import threading
from pathlib import Path

_DISABLE_ENV_FLAG = "MOONSAFE_DISABLE_DOTENV"
_DOTENV_CACHE_LOCK = threading.Lock()
_DOTENV_CACHE: dict[tuple[tuple[str, ...], tuple[int | None, ...]], dict[str, str]] = {}


def _candidate_dotenv_paths(dotenv_path: str | Path | None = None) -> list[Path]:
    if dotenv_path is not None:
        return [Path(dotenv_path)]
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [repo_root / ".env"]
    cwd_env = Path.cwd() / ".env"
    if cwd_env != candidates[0]:
        candidates.append(cwd_env)
    return candidates


def read_project_dotenv(dotenv_path: str | Path | None = None) -> dict[str, str]:
    """Read non-empty KEY=VALUE entries from ``.env`` unless disabled for isolated tests."""
    if os.environ.get(_DISABLE_ENV_FLAG) == "1" and dotenv_path is None:
        return {}

    candidates = _candidate_dotenv_paths(dotenv_path)
    mtimes: list[int | None] = []
    for path in candidates:
        try:
            mtimes.append(path.stat().st_mtime_ns if path.is_file() else None)
        except OSError:
            mtimes.append(None)

    cache_key = (tuple(str(p) for p in candidates), tuple(mtimes))
    with _DOTENV_CACHE_LOCK:
        cached = _DOTENV_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    parsed: dict[str, str] = {}
    for path, mtime in zip(candidates, mtimes):
        if mtime is None:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for raw_line in lines:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, raw_val = line.split("=", 1)
            key = key.strip()
            if not key:
                continue
            val = raw_val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
                val = val[1:-1]
            elif " #" in val:
                val = val.split(" #", 1)[0].strip()
            if val:
                parsed.setdefault(key, val)

    with _DOTENV_CACHE_LOCK:
        if len(_DOTENV_CACHE) >= 8:
            _DOTENV_CACHE.clear()
        _DOTENV_CACHE[cache_key] = dict(parsed)
    return parsed


def load_project_dotenv(
    dotenv_path: str | Path | None = None,
    *,
    override: bool = False,
) -> dict[str, str]:
    """Populate missing ``os.environ`` keys from the project ``.env`` file."""
    values = read_project_dotenv(dotenv_path=dotenv_path)
    for key, val in values.items():
        if override or not str(os.environ.get(key, "")).strip():
            os.environ[key] = val
    return values
