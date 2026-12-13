from __future__ import annotations

from pathlib import Path

from src.contracts.exceptions import ConfigurationError
from src.models.hybrid import HybridRecommender, load_selected_weight
from src.models.deployment import load_best_model
from src.service.pretrained import PretrainedServiceFacade
from src.ui.service_adapter import UIServiceAdapter


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_FOLDERS = {
    "bpr": "bpr",
    "text-bpr": "text_bpr",
    "hybrid": "bpr",
    "lightgcn": "lightgcn",
}


def model_dir_for(model_kind: str) -> Path:
    if model_kind == "best":
        return PROJECT_ROOT / "artifacts" / "models"
    try:
        folder_name = MODEL_FOLDERS[model_kind]
    except KeyError as exc:
        supported = ", ".join(sorted((*MODEL_FOLDERS, "best")))
        raise ConfigurationError(
            f"Chế độ model '{model_kind}' không được hỗ trợ. Hãy chọn: {supported}."
        ) from exc
    return PROJECT_ROOT / "artifacts" / "models" / folder_name / "cpu"


def create_real_service(model_kind: str = "bpr") -> UIServiceAdapter:
    model_dir = model_dir_for(model_kind)
    if model_kind == "best":
        recommender = load_best_model(model_dir, allow_cold_start_fallback=True)
        facade = PretrainedServiceFacade(recommender, allow_cold_start_fallback=True)
        return UIServiceAdapter(facade, mode="best", supports_catalog_filters=False)
    required = (model_dir / "model_info.json", model_dir / "weights.npz")
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        if model_kind == "lightgcn":
            raise ConfigurationError(
                f"Chưa cài model LIGHTGCN tại '{model_dir}'. Thiếu: {', '.join(missing)}. "
                "Train LightGCN on the original prepared split, then extract its CPU export "
                "to artifacts/models/lightgcn/cpu. See docs/LIGHTGCN.md."
            )
        archive_name = (
            "text-bpr-cpu-legacy-v1.zip"
            if model_kind == "text-bpr"
            else "bpr-cpu-legacy-v1.zip"
        )
        raise ConfigurationError(
            f"Chưa cài model {model_kind.upper()} tại '{model_dir}'. "
            f"Thiếu: {', '.join(missing)}. Hãy cài từ {archive_name} trước."
        )

    if model_kind == "hybrid":
        hybrid_root = PROJECT_ROOT / "artifacts" / "models" / "hybrid"
        content_dir = hybrid_root / "content"
        selection = hybrid_root / "selection.json"
        required_content = (
            content_dir / "content_info.json", content_dir / "content.npz", selection,
        )
        missing_content = [str(path.relative_to(PROJECT_ROOT))
                           for path in required_content if not path.is_file()]
        if missing_content:
            raise ConfigurationError(
                "Hybrid content/validation selection is not installed. Missing: "
                + ", ".join(missing_content)
                + ". Build content with scripts/build_hybrid.py, then select the weight "
                "with scripts/tune_hybrid.py before choosing Hybrid."
            )
        weight = load_selected_weight(selection, model_dir, content_dir)
        recommender = HybridRecommender.load(
            model_dir, content_dir, content_weight=weight,
            allow_cold_start_fallback=True,
        )
        facade = PretrainedServiceFacade(recommender, allow_cold_start_fallback=True)
    else:
        facade = PretrainedServiceFacade.load(
            model_dir,
            allow_cold_start_fallback=True,
        )
    # Legacy bundles contain titles/images but do not provide verified genre,
    # price and developer fields used by the UI filters.
    return UIServiceAdapter(
        facade,
        mode=model_kind,
        supports_catalog_filters=False,
    )


__all__ = ["create_real_service", "model_dir_for"]
