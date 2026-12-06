from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

from src.contracts.exceptions import ConfigurationError
from src.service.pretrained import PretrainedServiceFacade
from src.service.pretrained_comparison import PretrainedComparisonService
from src.ui.service_adapter import UIServiceAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_FOLDERS = {
    "bpr": "bpr",
    "text-bpr": "text_bpr",
}
DISPLAY_NAMES = {
    "bpr": "BPR",
    "text-bpr": "TextBPR",
}


def model_dir_for(model_kind: str) -> Path:
    try:
        folder_name = MODEL_FOLDERS[model_kind]
    except KeyError as exc:
        supported = ", ".join(sorted(MODEL_FOLDERS))
        raise ConfigurationError(
            f"Model mode {model_kind!r} is unsupported. Choose: {supported}."
        ) from exc
    return PROJECT_ROOT / "artifacts" / "models" / folder_name / "cpu"


def create_real_service(model_kind: str = "bpr") -> UIServiceAdapter:
    """Create UI even when this mode's bundle is unavailable.

    A missing primary bundle disables single-model actions for this mode, but
    leaves the comparison tab available so another installed model can still
    return recommendations and the missing model gets its own error result.
    """
    model_dir = model_dir_for(model_kind)
    display_name = DISPLAY_NAMES[model_kind]
    required = (model_dir / "model_info.json", model_dir / "weights.npz")
    missing = [path.name for path in required if not path.is_file()]

    facade = None
    comparison_models = {}
    comparison_errors = {}
    unavailable_reason: Optional[str] = None

    if missing:
        archive_name = (
            "text-bpr-cpu-legacy-v1.zip" if model_kind == "text-bpr"
            else "bpr-cpu-legacy-v1.zip"
        )
        unavailable_reason = (
            f"{display_name} bundle is not installed at '{model_dir}'. "
            f"Missing: {', '.join(missing)}. Install {archive_name}."
        )
        comparison_errors[display_name] = ("FileNotFoundError", unavailable_reason)
    else:
        try:
            facade = PretrainedServiceFacade.load(
                model_dir,
                allow_cold_start_fallback=True,
            )
            # Reuse the selected model instead of loading its weights twice.
            # Comparison validates the user mapping before inference, so it
            # never needs to enable or disable model-level cold-start fallback.
            comparison_models[display_name] = facade.model
        except Exception as exc:
            unavailable_reason = f"Could not load {display_name} bundle: {exc}"
            comparison_errors[display_name] = (type(exc).__name__, str(exc))

    return UIServiceAdapter(
        facade,
        mode=model_kind,
        supports_catalog_filters=False,
        comparison_service_factory=lambda: _load_pretrained_comparison_service(
            preloaded_models=comparison_models,
            model_errors=comparison_errors,
        ),
        comparison_model_names=("BPR", "TextBPR"),
        unavailable_reason=unavailable_reason,
    )


def _load_pretrained_recommender(model_kind: str):
    from src.models.pretrained import PretrainedRecommender

    model_dir = model_dir_for(model_kind)
    required = (model_dir / "model_info.json", model_dir / "weights.npz")
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{DISPLAY_NAMES[model_kind]} bundle is missing from '{model_dir}': {', '.join(missing)}."
        )
    return PretrainedRecommender.load(model_dir, allow_cold_start_fallback=False)


def _load_pretrained_comparison_service(
    *,
    preloaded_models: Optional[Mapping[str, object]] = None,
    model_errors: Optional[Mapping[str, tuple[str, str]]] = None,
) -> PretrainedComparisonService:
    models = dict(preloaded_models or {})
    errors = dict(model_errors or {})
    for display_name, model_kind in (("BPR", "bpr"), ("TextBPR", "text-bpr")):
        if display_name in models or display_name in errors:
            continue
        try:
            models[display_name] = _load_pretrained_recommender(model_kind)
        except Exception as exc:
            errors[display_name] = (type(exc).__name__, str(exc))
    return PretrainedComparisonService(models, model_errors=errors)


__all__ = ["create_real_service", "model_dir_for"]
