"""Shared public contracts: existing v1 API and additive v2.1 extensions."""

from .dto import *
from .dto import __all__ as _dto_exports

from .exceptions import *
from .exceptions import __all__ as _exception_exports

from .extensions import *
from .extensions import __all__ as _extension_exports

from .interfaces import *
from .interfaces import __all__ as _interface_exports


__all__ = list(dict.fromkeys([
    *_dto_exports,
    *_exception_exports,
    "BaseDataLoader",
    "BaseEvaluator",
    "BaseMetric",
    "BaseRecommender",
    *_extension_exports,
    *_interface_exports,
]))
