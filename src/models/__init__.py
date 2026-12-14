"""Recommendation models implementing the team's shared dataset contract."""
from .base import BaseRecommender
from .popularity import PopularityRecommender
from .matrix_factorization import BPRMatrixFactorization, MatrixFactorizationRecommender
from .text_bpr import TextBPRMatrixFactorization
from .hybrid import HybridRecommender
from .lightgcn import LightGCNRecommender

__all__ = ["BaseRecommender", "PopularityRecommender", "BPRMatrixFactorization",
           "MatrixFactorizationRecommender", "TextBPRMatrixFactorization", "HybridRecommender", "LightGCNRecommender"]
