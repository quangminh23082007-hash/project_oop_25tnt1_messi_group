"""Shared-contract adapter for positive-TRAIN LightGCN graph learning.

Torch is needed only by fit. Scores and portable saved embeddings use NumPy.
"""
from numbers import Integral
import re

from src.contracts.exceptions import ConfigurationError
from ._adapter import ArrayModelAdapter, engine_options


class LightGCNRecommender(ArrayModelAdapter):
    def __init__(self, config=None, *, factors=None, learning_rate=None, reg=None,
                 epochs=None, seed=None, patience=None, layers=2,
                 graph_updates_per_epoch=4, device="cpu", batch_size=32768,
                 **unsupported):
        super().__init__("LightGCN")
        if unsupported:
            raise ConfigurationError(f"Unsupported LightGCN parameters: {', '.join(sorted(unsupported))}")
        if not isinstance(device, str) or re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
            raise ConfigurationError("LightGCN device must be cpu or cuda[:index]")
        for value, name, minimum in ((batch_size, "batch_size", 1), (layers, "layers", 0),
                                     (graph_updates_per_epoch, "graph_updates_per_epoch", 1)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ConfigurationError(f"{name} must be an integer >= {minimum}")
        options = engine_options(config, factors=factors, learning_rate=learning_rate,
                                 reg=reg, epochs=epochs, seed=seed, patience=patience)
        options.pop("text_reg")
        from ._array.lightgcn import LightGCNRecommender as ArrayLightGCN
        try:
            self._engine = ArrayLightGCN(**options, layers=int(layers),
                                        graph_updates_per_epoch=int(graph_updates_per_epoch))
        except (ValueError, TypeError) as exc:
            raise ConfigurationError(f"Invalid LightGCN settings: {exc}") from exc
        self.device, self.batch_size = device, int(batch_size)

    def _feature_options(self, dataset, item_features):
        super()._feature_options(dataset, item_features)
        return {"device": self.device, "batch_size": self.batch_size}

    def config(self):
        return dict(super().config(), device=self.device, batch_size=self.batch_size)


__all__ = ["LightGCNRecommender"]
