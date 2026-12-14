"""Static ModelSpec dispatch for native training and explicit API boundaries.

This factory never loads a checkpoint, downloads an encoder, or fits a model.
Legacy benchmark and raw-ID serving loaders remain separate owner APIs.
"""
from dataclasses import replace
from importlib.util import find_spec
from numbers import Integral, Real

from src.contracts.exceptions import ConfigurationError
from src.contracts.extensions import ModelCapabilities, ModelSpec
from .lightgcn import LightGCNRecommender
from .matrix_factorization import BPRMatrixFactorization
from .popularity import PopularityRecommender
from .text_bpr import TextBPRMatrixFactorization


_ALIASES = {"text-bpr": "text_bpr"}
_TRAIN_TYPES = {
    "popularity": PopularityRecommender,
    "bpr": BPRMatrixFactorization,
    "text_bpr": TextBPRMatrixFactorization,
    "lightgcn": LightGCNRecommender,
}
_PARAMETER_ALIASES = {
    "n_factors": "factors", "n_epochs": "epochs", "random_seed": "seed",
    "n_layers": "layers",
}
_COMMON_PARAMETERS = {"factors", "epochs", "seed", "learning_rate", "reg", "patience"}


def _model_id(value):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ConfigurationError("model_id must be a nonblank registered identifier")
    return _ALIASES.get(value, value)


def get_model_capabilities(model_id, *, mode, boundary):
    """Declare the available API for exactly one mode and integration boundary.

    Native classes expose score_items/recommend; the benchmark wrapper supplies
    rank_items. Serving ranks raw IDs and deliberately does not advertise the
    internal-ID score_items API required by benchmark AUC.
    """
    model_id = _model_id(model_id)
    if boundary == "native_benchmark" and mode == "train" and model_id in _TRAIN_TYPES:
        return ModelCapabilities(True, True, False, model_id == "popularity", model_id == "text_bpr")
    if boundary == "legacy_benchmark" and mode == "pretrained" and model_id in {"bpr", "text_bpr", "lightgcn"}:
        return ModelCapabilities(False, True, True, False, False)
    if boundary == "service" and mode == "pretrained" and model_id in {"bpr", "text_bpr", "lightgcn", "hybrid", "best"}:
        return ModelCapabilities(False, False, True, False, False)
    raise ConfigurationError(f"Unsupported model/mode/boundary: {model_id!r}/{mode!r}/{boundary!r}")


def _parameters(spec, model_id):
    output = {}
    for old, value in spec.parameters.items():
        name = _PARAMETER_ALIASES.get(old, old)
        if name in output:
            raise ConfigurationError(f"Specify only one alias for parameter {name!r}")
        output[name] = value
    supported = set() if model_id == "popularity" else set(_COMMON_PARAMETERS)
    if model_id == "text_bpr":
        supported.add("text_reg")
    if model_id == "lightgcn":
        supported.update({"layers", "device", "batch_size", "graph_updates_per_epoch",
                          "negatives_per_positive", "bias", "graph_dropout"})
    unknown = set(output) - supported
    if unknown:
        raise ConfigurationError(f"Unsupported {model_id} parameters: {', '.join(sorted(unknown))}")
    if model_id == "lightgcn":
        # These are fixed properties of the implemented profile, not tunable
        # features. Refuse a requested algorithm that this engine cannot run.
        negatives = output.pop("negatives_per_positive", 1)
        if isinstance(negatives, bool) or not isinstance(negatives, Integral) or negatives != 1:
            raise ConfigurationError("This LightGCN profile supports negatives_per_positive=1 only")
        bias = output.pop("bias", False)
        if type(bias) is not bool or bias:
            raise ConfigurationError("This LightGCN profile requires bias=False")
        dropout = output.pop("graph_dropout", 0.0)
        if isinstance(dropout, bool) or not isinstance(dropout, Real) or dropout != 0:
            raise ConfigurationError("This LightGCN profile requires graph_dropout=0")
    return output


class _RegisteredLightGCN(LightGCNRecommender):
    def config(self):
        resolved = super().config()
        resolved["n_layers"] = resolved.pop("layers")
        return dict(resolved, negatives_per_positive=1, bias=False, graph_dropout=0.0,
                    layer_combination="uniform_mean_0_to_L",
                    loss_profile="bpr_softplus_sampled_ego_l2/1")


def build_model(spec):
    """Build an unfitted shared BaseRecommender from a checked native ModelSpec."""
    if not isinstance(spec, ModelSpec):
        raise ConfigurationError("spec must be the shared ModelSpec")
    spec = replace(spec)  # Revalidate even a forcibly mutated frozen DTO.
    model_id = _model_id(spec.model_id)
    get_model_capabilities(model_id, mode=spec.mode, boundary="native_benchmark")
    version = "lightgcn/1" if model_id == "lightgcn" else "1"
    if spec.config_version != version:
        raise ConfigurationError(f"{model_id} requires config_version={version!r}")
    parameters = _parameters(spec, model_id)
    if model_id == "lightgcn":
        if find_spec("torch") is None:
            raise ConfigurationError("Native LightGCN training requires the optional PyTorch dependency")
        model = _RegisteredLightGCN(**parameters)
    else:
        model = _TRAIN_TYPES[model_id](**parameters)
    # BaseRecommender owns a read-only name property; this is constructor setup,
    # before any fit/provider exists. Numerical engine identity is unchanged.
    model._name = spec.display_name
    return model


__all__ = ["build_model", "get_model_capabilities"]
