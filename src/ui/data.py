from __future__ import annotations

from typing import Any
from inspect import Parameter, signature

from src.contracts.exceptions import ConfigurationError


def _call(service: Any, name: str, limit: int | None = 12) -> list[str]:
    provider = getattr(service, name, None)
    if not callable(provider):
        raise ConfigurationError(f"UI service does not provide {name}().")
    params = signature(provider).parameters
    accepts_limit = "limit" in params or any(param.kind == Parameter.VAR_KEYWORD for param in params.values())
    if limit is not None and accepts_limit:
        values = provider(limit=limit)
    else:
        values = provider()
    values = [str(value) for value in values if str(value).strip()]
    if limit is None or len(values) <= limit:
        return values
    step = max(1, len(values) // limit)
    return values[::step][:limit]


def user_id_options(service: Any) -> list[str]:
    return _call(service, "get_available_user_ids")


def genre_options(service: Any) -> list[str]:
    return _call(service, "get_available_genres", limit=None)


def game_id_options(service: Any) -> list[str]:
    return _call(service, "get_available_game_ids")
