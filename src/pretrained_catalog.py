"""Configuration for legacy pretrained bundles supported by the UI."""
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class PretrainedModelSpec:
    folder: str
    display_name: str
    archive_name: str


# Only bundles implementing the legacy pretrained API belong in this catalog.
PRETRAINED_MODELS = MappingProxyType({
    "bpr": PretrainedModelSpec("bpr", "BPR", "bpr-cpu-legacy-v1.zip"),
    "text-bpr": PretrainedModelSpec("text_bpr", "TextBPR", "text-bpr-cpu-legacy-v1.zip"),
})
