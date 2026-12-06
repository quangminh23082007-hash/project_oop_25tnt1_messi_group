from __future__ import annotations

from pathlib import Path
from functools import lru_cache
from threading import RLock
from types import MappingProxyType
from typing import Mapping, Optional

import numpy as np

from src.contracts.exceptions import ConfigurationError
from src.pretrained_catalog import PRETRAINED_MODELS, PretrainedModelSpec
from src.service.pretrained import PretrainedServiceFacade
from src.service.pretrained_comparison import PretrainedComparisonMetadata, PretrainedComparisonService
from src.ui.service_adapter import UIServiceAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LegacyPretrainedComparisonAdapter:
    """Translate the format-3 model internals once at the integration boundary."""

    def __init__(self, model: object) -> None:
        self._model = model
        users = getattr(model, "_users", None)
        provenance = getattr(model, "provenance", None)
        seen = getattr(model, "_seen", None)
        if isinstance(seen, np.ndarray):
            seen = seen.view()  # A tiny header, never a copy of the interaction history.
            seen.flags.writeable = False
        self.comparison_metadata = PretrainedComparisonMetadata(
            provenance=MappingProxyType(provenance) if isinstance(provenance, dict) else provenance,
            users=MappingProxyType(users) if isinstance(users, dict) else users,
            items=getattr(model, "_items", None),
            seen=seen,
        )

    @property
    def model_name(self) -> str:
        return self._model.model_name

    def recommend_games(self, raw_user_id: str, *, top_k: int, exclude_played: bool):
        return self._model.recommend_games(raw_user_id, top_k=top_k, exclude_played=exclude_played)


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
def _cached_facade(folder: Path):
    """One loaded facade per configured bundle path for the process lifetime."""
    return PretrainedServiceFacade.load(folder, allow_cold_start_fallback=True)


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
        unavailable_reason = (
            f"{display_name} bundle is not installed at '{model_dir}'. "
            f"Missing: {', '.join(missing)}. Install {spec.archive_name}."
        )
    else:
        try:
            facade = _load_shared_facade(model_dir)
        except Exception as exc:
            unavailable_reason = f"Could not load {display_name} bundle: {exc}"

    return UIServiceAdapter(
        facade,
        mode=model_kind,
        supports_catalog_filters=False,
        comparison_service_factory=lambda: _shared_pretrained_comparison_service(
            tuple(model_dir_for(kind).resolve() for kind in PRETRAINED_MODELS)
        ),
        comparison_model_names=tuple(spec.display_name for spec in PRETRAINED_MODELS.values()),
        unavailable_reason=unavailable_reason,
    )


def _load_pretrained_recommender(model_kind: str):
    model_dir = model_dir_for(model_kind)
    required = (model_dir / "model_info.json", model_dir / "weights.npz")
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{PRETRAINED_MODELS[model_kind].display_name} bundle is missing from '{model_dir}': {', '.join(missing)}."
        )
    return _load_shared_facade(model_dir).model


def _load_pretrained_comparison_service(
    *,
    preloaded_models: Optional[Mapping[str, object]] = None,
    model_errors: Optional[Mapping[str, tuple[str, str]]] = None,
) -> PretrainedComparisonService:
    models = {
        name: (model if isinstance(getattr(model, "comparison_metadata", None), PretrainedComparisonMetadata)
               else LegacyPretrainedComparisonAdapter(model))
        for name, model in (preloaded_models or {}).items()
    }
    errors = dict(model_errors or {})
    for model_kind, spec in PRETRAINED_MODELS.items():
        display_name = spec.display_name
        if display_name in models or display_name in errors:
            continue
        try:
            models[display_name] = LegacyPretrainedComparisonAdapter(
                _load_pretrained_recommender(model_kind)
            )
        except Exception as exc:
            errors[display_name] = (type(exc).__name__, str(exc))
    return PretrainedComparisonService(models, model_errors=errors)


@lru_cache(maxsize=1)
def _shared_pretrained_comparison_service(bundle_paths: tuple[Path, ...]) -> PretrainedComparisonService:
    """Validate the same immutable installed bundles once across UI modes."""
    return _load_pretrained_comparison_service()


__all__ = ["PRETRAINED_MODELS", "PretrainedModelSpec", "assert_bundle_inventory_unchanged", "create_real_service", "model_dir_for"]
