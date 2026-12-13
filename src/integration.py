from __future__ import annotations

import json
import logging
import math
import os
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from copy import copy
from pathlib import Path
from functools import lru_cache
from threading import Lock, RLock, Thread
from time import monotonic
from types import MappingProxyType
from typing import Mapping, Optional

import numpy as np

from src.contracts.exceptions import ConfigurationError
from src.contracts.extensions import ComparisonServiceConfig, ModelSpec, ServingModelSpec
from src.contracts.interfaces import ServingRecommendationProvider
from src.service.model_comparison import ComparisonService, load_comparison_service
from src.pretrained_catalog import PRETRAINED_MODELS, PretrainedModelSpec
from src.service.backend_access import legacy_serving_fields
from src.service.prepared_feedback import prepared_feedback
from src.service.pretrained import PretrainedServiceFacade
from src.service.pretrained_comparison import (
    PretrainedComparisonMetadata, VerifiedBundle, _OwnedBundleMetadata,
)
from src.ui.service_adapter import UIServiceAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPARISON_TIMEOUT_SECONDS = 60.0
logger = logging.getLogger(__name__)


class LegacyPretrainedComparisonAdapter:
    """Translate the format-3 model internals once at the integration boundary."""

    def __init__(
        self, model: object, bundle_path=None, *, default_timeout_seconds=None, bundle_signature=None,
        allow_cold_start_fallback=False,
    ) -> None:
        from src.models.pretrained import PretrainedRecommender

        users, items, seen = legacy_serving_fields(model)
        owned_bundle = (
            type(model) is PretrainedRecommender
            and isinstance(users, MappingProxyType)
            and isinstance(items, tuple)
            and isinstance(seen, np.ndarray)
            and not seen.flags.writeable
        )
        self._model = copy(model)
        self._allow_fallback = allow_cold_start_fallback
        self.game_prices = getattr(model, "game_prices", {})
        self.game_genres = getattr(model, "game_genres", {})
        if hasattr(self._model, "allow_cold_start_fallback"):
            self._model.allow_cold_start_fallback = allow_cold_start_fallback
        self._default_timeout_seconds = default_timeout_seconds if owned_bundle and bundle_path else None
        self._inference_slot = Lock()
        self._bundle_path = Path(bundle_path).resolve() if bundle_path is not None else None
        self._bundle_signature = bundle_signature
        if self._bundle_signature is None and self._bundle_path is not None:
            self._bundle_signature = _bundle_signature(self._bundle_path)
        self._check_bundle_signature()
        provenance = getattr(model, "provenance", None)
        if isinstance(seen, np.ndarray):
            seen = seen.view()
            seen.flags.writeable = False
        metadata_type = _OwnedBundleMetadata if owned_bundle else PretrainedComparisonMetadata
        self.comparison_metadata = metadata_type(
            provenance=MappingProxyType(provenance) if isinstance(provenance, dict) else provenance,
            users=MappingProxyType(users) if isinstance(users, dict) else users,
            items=items,
            seen=seen,
        )

    @property
    def model_name(self) -> str:
        return self._model.model_name

    def recommend_games(self, raw_user_id: str, *, top_k: int, exclude_played: bool,
                        extra_seen=(), genre_filter=None, max_price: Optional[float] = None):
        kwargs = dict(top_k=top_k, exclude_played=exclude_played)
        if extra_seen:
            kwargs["extra_seen"] = extra_seen
        if genre_filter is not None:
            kwargs["genre_filter"] = genre_filter
        if max_price is not None:
            kwargs["max_price"] = max_price
        if self._default_timeout_seconds is None:
            return self._recommend_checked(raw_user_id, **kwargs)

        timeout = self._default_timeout_seconds
        deadline = monotonic() + timeout
        if not self._inference_slot.acquire(timeout=timeout):
            raise TimeoutError("Model is still processing another request.")
        if monotonic() >= deadline:
            self._inference_slot.release()
            raise TimeoutError("Model is still processing another request.")

        outcome = Future()

        def infer():
            try:
                outcome.set_result(self._recommend_checked(raw_user_id, **kwargs))
            except BaseException as exc:
                outcome.set_exception(exc)
            finally:
                self._inference_slot.release()

        # Retain the slot after a timeout until the underlying call finishes.
        # This prevents subsequent requests from accumulating abandoned workers.
        try:
            Thread(target=infer, name="pretrained-comparison", daemon=True).start()
        except BaseException:
            self._inference_slot.release()
            raise
        try:
            return outcome.result(timeout=max(0.0, deadline - monotonic()))
        except FutureTimeoutError as exc:
            raise TimeoutError(f"Model did not respond within {timeout:g} seconds.") from exc

    def _recommend_checked(self, raw_user_id, **kwargs):
        self._check_bundle_signature()
        rows = self._model.recommend_games(raw_user_id, **kwargs)
        self._check_bundle_signature()
        return rows

    def _check_bundle_signature(self):
        if self._bundle_path is not None and _bundle_signature(self._bundle_path) != self._bundle_signature:
            raise ConfigurationError("Bundle changed since comparison was configured; restart the app.")

    def recommend_with_timeout(self, raw_user_id, *, timeout, **kwargs):
        if self._bundle_path is None:
            raise ConfigurationError("Isolated execution requires a configured bundle path.")
        from src.service.comparison_worker import run_isolated
        self._check_bundle_signature()
        rows = run_isolated(
            self._bundle_path, raw_user_id, timeout=timeout,
            game_prices=self.game_prices, allow_cold_start_fallback=self._allow_fallback, **kwargs,
        )
        self._check_bundle_signature()
        return rows


def model_dir_for(model_kind: str) -> Path:
    try:
        folder_name = PRETRAINED_MODELS[model_kind].folder
    except KeyError as exc:
        supported = ", ".join(sorted(PRETRAINED_MODELS))
        raise ConfigurationError(
            f"Model mode {model_kind!r} is unsupported. Choose: {supported}."
        ) from exc
    return PROJECT_ROOT / "artifacts" / "models" / folder_name / "cpu"


_cache_lock = RLock()
_loaded_signatures: dict[Path, tuple[object, ...]] = {}
_startup_inventory: Optional[tuple[tuple[str, Path, tuple[object, ...]], ...]] = None


def _bundle_signature(folder: Path) -> tuple[object, ...]:
    """Track artifact changes; a running process never hot-swaps model weights."""
    signature: list[object] = []
    for name in ("model_info.json", "weights.npz"):
        path = folder / name
        try:
            stat = path.stat()
            signature.append((path.resolve(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except FileNotFoundError:
            signature.append(None)
    return tuple(signature)


def assert_bundle_inventory_unchanged() -> None:
    """Reject changes on rerun, including installing a previously missing bundle."""
    global _startup_inventory
    inventory = tuple(
        (kind, model_dir_for(kind).resolve(), _bundle_signature(model_dir_for(kind)))
        for kind in PRETRAINED_MODELS
    )
    with _cache_lock:
        if _startup_inventory is None:
            _startup_inventory = inventory
        elif inventory != _startup_inventory:
            raise ConfigurationError(
                "Pretrained bundle files changed while the app is running. "
                "Restart the app to load a consistent set of models."
            )


@lru_cache(maxsize=None)
def _read_game_prices(path: Path) -> Mapping[str, float]:
    def unique_entries(pairs):
        entries = dict(pairs)
        if len(entries) != len(pairs):
            raise ValueError("Duplicate game IDs")
        return entries

    try:
        with path.open(encoding="utf-8-sig") as source:
            prices = json.load(source, object_pairs_hook=unique_entries)
        if not isinstance(prices, dict):
            raise ValueError("Expected a JSON object keyed by game ID")
        for game_id, price in prices.items():
            if not game_id or game_id != game_id.strip():
                raise ValueError("Game IDs must be nonempty and have no surrounding whitespace")
            if price is not None and (
                type(price) not in (int, float) or not math.isfinite(price) or price < 0
            ):
                raise ValueError(f"Invalid price for game {game_id}")
        return MappingProxyType({game_id: price for game_id, price in prices.items() if price is not None})
    except FileNotFoundError:
        return MappingProxyType({})
    except (OSError, ValueError, OverflowError) as exc:
        logger.warning("Ignoring invalid game price catalog at %s: %s", path, exc)
        return MappingProxyType({})


def _game_prices_for(bundle_dir: Path) -> Mapping[str, float]:
    artifacts = bundle_dir.resolve().parent.parent.parent
    return _read_game_prices(artifacts / "catalog" / "game_prices.json")


@lru_cache(maxsize=None)
def _cached_facade(folder: Path):
    """One loaded facade per configured bundle path for the process lifetime."""
    prices = _game_prices_for(folder)
    price_options = {"game_prices": prices} if prices else {}
    return PretrainedServiceFacade.load(folder, allow_cold_start_fallback=True, **price_options)


def _load_shared_facade(folder: Path):
    folder = folder.resolve()
    with _cache_lock:
        signature = _bundle_signature(folder)
        previous = _loaded_signatures.get(folder)
        if previous is not None and previous != signature:
            raise ConfigurationError(
                f"Bundle at '{folder}' changed after loading. Restart the app to reload it."
            )
        facade = _cached_facade(folder)
        if _bundle_signature(folder) != signature:
            _cached_facade.cache_clear()
            raise ConfigurationError(
                f"Bundle at '{folder}' changed during loading. Restart the app before serving it."
            )
        _loaded_signatures[folder] = signature
        return facade


def create_real_service(model_kind: str = "bpr") -> UIServiceAdapter:
    """Create UI even when this mode's bundle is unavailable.

    A missing primary bundle disables single-model actions for this mode, but
    leaves the comparison tab available so another installed model can still
    return recommendations and the missing model gets its own error result.
    """
    model_dir = model_dir_for(model_kind)
    spec = PRETRAINED_MODELS[model_kind]
    display_name = spec.display_name
    required = (model_dir / "model_info.json", model_dir / "weights.npz")
    missing = [path.name for path in required if not path.is_file()]

    facade = None
    unavailable_reason: Optional[str] = None

    if missing:
        bundle_name = spec.archive_name or f"the {display_name} CPU bundle"
        unavailable_reason = (
            f"{display_name} bundle is not installed at '{model_dir}'. "
            f"Missing: {', '.join(missing)}. Install {bundle_name}."
        )
    else:
        try:
            template = _load_shared_facade(model_dir)
            facade = template.new_session() if isinstance(template, PretrainedServiceFacade) else copy(template)
        except Exception as exc:
            unavailable_reason = f"Could not load {display_name} bundle: {exc}"

    return UIServiceAdapter(
        facade,
        mode=model_kind,
        supports_catalog_filters=bool(getattr(getattr(facade, "model", None), "game_genres", {})),
        supports_price_filter=bool(_game_prices_for(model_dir)),
        price_currency="USD",
        comparison_service_factory=_shared_pretrained_comparison_service,
        comparison_model_names=tuple(spec.display_name for spec in PRETRAINED_MODELS.values()),
        unavailable_reason=unavailable_reason,
        benchmark_identity_provider=installed_benchmark_identities,
        feedback_provider=lambda user: prepared_feedback(
            PROJECT_ROOT / "artifacts" / "prepared_original",
            getattr(facade, "provenance", {}).get("data_fingerprint"), user,
        ),
    )


def installed_benchmark_identities():
    from src.service.benchmark_audit import bundle_identity
    assert_bundle_inventory_unchanged()
    identities = {}
    for kind, spec in PRETRAINED_MODELS.items():
        try:
            identities[spec.display_name] = bundle_identity(model_dir_for(kind))
        except (OSError, ValueError, KeyError):
            identities[spec.display_name] = {}
        identities[spec.folder] = identities[spec.display_name]
    return identities


def _load_pretrained_recommender(model_kind: str):
    model_dir = model_dir_for(model_kind)
    required = (model_dir / "model_info.json", model_dir / "weights.npz")
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{PRETRAINED_MODELS[model_kind].display_name} bundle is missing from '{model_dir}': {', '.join(missing)}."
        )
    return _load_shared_facade(model_dir).model


def _timeouts():
    configured = os.getenv("RECSYS_COMPARISON_TIMEOUT_SECONDS", "").strip()
    if not configured:
        return DEFAULT_COMPARISON_TIMEOUT_SECONDS, None
    if configured.lower() == "off":
        return None, None
    try:
        seconds = float(configured)
        if math.isfinite(seconds) and seconds > 0:
            return None, seconds
    except ValueError:
        pass
    raise ConfigurationError("RECSYS_COMPARISON_TIMEOUT_SECONDS must be a positive number or 'off'.")


def load_serving_model(spec: ModelSpec, *, allow_cold_start_fallback: bool) -> ServingRecommendationProvider:
    """Dispatch a registered CPU bundle to an independent raw-ID serving adapter."""
    if not isinstance(spec, ModelSpec) or spec.mode != "pretrained" or type(allow_cold_start_fallback) is not bool:
        raise ConfigurationError("Expected a pretrained model and an explicit fallback policy.")
    kind = spec.model_id.replace("_", "-")
    if kind not in PRETRAINED_MODELS or spec.parameters or spec.config_version != "1":
        raise ConfigurationError("Unknown serving model, config version or parameters.")
    default_timeout, hard_timeout = _timeouts()
    folder = Path(spec.artifact_path).expanduser().resolve()
    if folder == model_dir_for(kind).resolve():
        model = _load_pretrained_recommender(kind)
    else:
        model = _load_shared_facade(folder).model
    if model.model_name != PRETRAINED_MODELS[kind].folder:
        raise ConfigurationError("Bundle identity differs from the requested model.")
    adapter = LegacyPretrainedComparisonAdapter(
        model, folder, default_timeout_seconds=default_timeout, bundle_signature=_loaded_signatures.get(folder),
        allow_cold_start_fallback=allow_cold_start_fallback,
    )
    return VerifiedBundle(
        adapter, allow_fallback=allow_cold_start_fallback, timeout=hard_timeout,
        expected_fingerprint=os.getenv("RECSYS_COMPARISON_DATA_FINGERPRINT", "").strip() or None,
    )


def _installed_slots():
    enabled = {key.strip() for key in os.getenv("RECSYS_COMPARISON_FALLBACK_MODELS", "").split(",")
               if key.strip()}
    if enabled.difference(spec.display_name for spec in PRETRAINED_MODELS.values()):
        raise ConfigurationError("Unknown slot in RECSYS_COMPARISON_FALLBACK_MODELS.")
    return tuple((entry.display_name, entry.folder, str(model_dir_for(kind).resolve()),
                  entry.display_name in enabled) for kind, entry in PRETRAINED_MODELS.items())


def _installed_config(slots) -> ComparisonServiceConfig:
    return ComparisonServiceConfig(tuple(
        ServingModelSpec(key, ModelSpec(model_id, key, "1", {}, "pretrained", path), allow_fallback)
        for key, model_id, path, allow_fallback in slots
    ))


def _load_pretrained_comparison_service() -> ComparisonService:
    _timeouts()
    return load_comparison_service(_installed_config(_installed_slots()))


def _shared_pretrained_comparison_service() -> ComparisonService:
    return _cached_comparison(_installed_slots(), _timeouts(),
                              os.getenv("RECSYS_COMPARISON_DATA_FINGERPRINT", ""))


@lru_cache(maxsize=1)
def _cached_comparison(slots, timeouts, expected_fingerprint) -> ComparisonService:
    # Settings affecting the loader are part of the cache key, across all Streamlit sessions.
    return load_comparison_service(_installed_config(slots))


__all__ = ["PRETRAINED_MODELS", "PretrainedModelSpec", "assert_bundle_inventory_unchanged",
           "create_real_service", "model_dir_for", "load_serving_model", "load_comparison_service"]
