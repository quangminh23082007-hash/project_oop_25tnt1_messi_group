"""Public API for ranking evaluation, score metrics and evaluation reports."""

from src.contracts.dto import (
    EvaluationResult,
    Interaction,
    SkippedUser,
    UserEvaluation,
)
from src.contracts.extensions import (
    CohortMember,
    CohortSpec,
    CohortSummary,
    EvaluationReport,
    MetricDefinition,
    MetricSummary,
    ScoreMetricObservation,
    ScoreMetricValue,
)

from .evaluator import Evaluator
from .metrics import NDCGAtK, PrecisionAtK, RankingMetric, RecallAtK
from .protocol import (
    EvaluationProtocol,
    RankingEvaluationData,
    RankingModel,
    RankingProviderProtocol,
    ScoringRankingProviderProtocol,
    validate_interactions,
)
from .reporting import save_evaluation_reports
from .result import save_results, summarize_result
from .score_metrics import AUC


__all__ = [
    "Evaluator",
    "RankingMetric",
    "RecallAtK",
    "NDCGAtK",
    "PrecisionAtK",
    "AUC",
    "EvaluationProtocol",
    "RankingModel",
    "RankingEvaluationData",
    "RankingProviderProtocol",
    "ScoringRankingProviderProtocol",
    "Interaction",
    "validate_interactions",
    "EvaluationResult",
    "UserEvaluation",
    "SkippedUser",
    "EvaluationReport",
    "MetricDefinition",
    "ScoreMetricObservation",
    "ScoreMetricValue",
    "MetricSummary",
    "CohortSpec",
    "CohortMember",
    "CohortSummary",
    "summarize_result",
    "save_results",
    "save_evaluation_reports",
]
