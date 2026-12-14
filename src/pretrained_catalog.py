"""Names, types and install locations for pretrained CPU bundles."""
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class PretrainedModelSpec:
    folder: str
    display_name: str
    model_type: str
    archive_name: str | None = None


# Only bundles implementing the legacy pretrained API belong in this catalog.
PRETRAINED_MODELS = MappingProxyType({
    "bpr": PretrainedModelSpec("bpr", "BPR", "BPRMatrixFactorization", "bpr-cpu-legacy-v1.zip"),
    "text-bpr": PretrainedModelSpec(
        "text_bpr", "TextBPR", "TextBPRMatrixFactorization", "text-bpr-cpu-legacy-v1.zip",
    ),
    "lightgcn": PretrainedModelSpec("lightgcn", "LightGCN", "LightGCNRecommender"),
})

PRETRAINED_MODEL_TYPES = MappingProxyType({
    spec.folder: spec.model_type for spec in PRETRAINED_MODELS.values()
})
