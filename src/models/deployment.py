"""Load the validation-selected model from one complete CPU deployment export."""
import json
import math
from numbers import Integral, Real
from pathlib import Path, PurePosixPath, PureWindowsPath

from src.contracts.exceptions import ConfigurationError, DataValidationError
from ._array.data import file_sha256
from .pretrained import PretrainedRecommender
from .hybrid import HybridRecommender, load_selected_weight


def _inside(root, relative):
    if not isinstance(relative, str) or not relative.strip():
        raise DataValidationError("Deployment paths must be nonempty relative strings")
    # Exports use slash-separated relative paths on every operating system.
    # Check both path syntaxes so an export validated on Linux remains safe on Windows.
    portable = PurePosixPath(relative)
    windows = PureWindowsPath(relative)
    if ("\\" in relative or portable.is_absolute() or windows.drive or windows.root
            or any(part in (".", "..", "") for part in relative.split("/"))):
        raise DataValidationError("Deployment paths must stay inside the model folder")
    path = (root / relative).resolve()
    if path == root or root not in path.parents:
        raise DataValidationError("Deployment file path escapes the model folder")
    return path


def load_best_model(models_root, *, allow_cold_start_fallback=True):
    root = Path(models_root).resolve()
    try:
        info = json.loads((root / "best_model.json").read_text(encoding="utf-8"))
        if (not isinstance(info, dict) or isinstance(info.get("format_version"), bool)
                or info.get("format_version") != 1
                or info.get("kind") != "full-retrain-selection"):
            raise DataValidationError("Unsupported best-model manifest")
        fingerprint = info.get("data_fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise DataValidationError("Best-model data fingerprint is required")
        k = info.get("k")
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise DataValidationError("Invalid deployment evaluation cutoff")
        if info.get("selection_split") != "validation" or info.get("primary_metric") != f"ndcg@{k}":
            raise DataValidationError("Best model must be selected using validation NDCG")
        selected = info["selected"]
        if not isinstance(selected, dict) or selected.get("kind") not in ("base", "hybrid"):
            raise DataValidationError("Invalid selected model entry")
        metrics = selected.get("validation")
        if not isinstance(metrics, dict):
            raise DataValidationError("Selected validation metrics must be a JSON object")
        for metric in (f"ndcg@{k}", f"recall@{k}"):
            value = metrics.get(metric)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
                raise DataValidationError("Invalid selected validation metrics")
        base = selected.get("base")
        if base not in ("bpr", "text_bpr", "lightgcn"):
            raise DataValidationError("Unknown selected base model")
        expected_name = base if selected["kind"] == "base" else "hybrid/" + base
        if selected.get("name") != expected_name:
            raise DataValidationError("Selected model name does not match its kind and base")
        model_dir = _inside(root, selected["model_dir"])
        model_info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
        expected_type = {"bpr": "BPRMatrixFactorization", "text_bpr": "TextBPRMatrixFactorization",
                         "lightgcn": "LightGCNRecommender"}[base]
        if (not isinstance(model_info, dict) or model_info.get("model_type") != expected_type
                or model_info.get("data_fingerprint") != fingerprint):
            raise DataValidationError("Selected model metadata does not match this deployment")
        if selected.get("weights_sha256") != file_sha256(model_dir / "weights.npz"):
            raise DataValidationError("Selected weights do not match this deployment; install the complete export from one run")
        if selected["kind"] == "hybrid":
            content = _inside(root, selected["content_dir"])
            selection = _inside(root, selected["selection"])
            weight = load_selected_weight(selection, model_dir, content)
            report = json.loads(selection.read_text(encoding="utf-8"))
            recorded_weight = selected.get("content_weight")
            if (isinstance(recorded_weight, bool) or not isinstance(recorded_weight, Real)
                    or recorded_weight != weight or report["k"] != k):
                raise DataValidationError("Selected hybrid settings differ from the validation report")
            trial = next(trial for trial in report["trials"] if trial["content_weight"] == weight)
            if any(metrics[key] != trial[key] for key in (f"ndcg@{k}", f"recall@{k}")):
                raise DataValidationError("Selected hybrid metrics differ from the validation report")
            return HybridRecommender.load(model_dir, content, content_weight=weight,
                allow_cold_start_fallback=allow_cold_start_fallback)
        return PretrainedRecommender.load(model_dir, allow_cold_start_fallback=allow_cold_start_fallback)
    except FileNotFoundError as exc:
        raise ConfigurationError("Complete full-retraining CPU export is not installed. Missing: " + str(exc.filename)) from exc
    except (KeyError, TypeError, ValueError, OSError) as exc:
        if isinstance(exc, (DataValidationError, ConfigurationError)):
            raise
        raise DataValidationError(f"Cannot load best-model deployment: {exc}") from exc
