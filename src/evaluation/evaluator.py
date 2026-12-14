from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from hashlib import sha256
import json
from math import fsum, isfinite
from numbers import Integral, Real
from time import perf_counter

import numpy as np

from src.contracts.dto import (
    EvaluationResult,
    Interaction,
    ScoredItem,
    SkippedUser,
    UserEvaluation,
)
from src.contracts.exceptions import (
    ColdStartError,
    ConfigurationError,
    DataValidationError,
    EmptyDatasetError,
    ModelNotFittedError,
)
from src.contracts.extensions import (
    CohortMember, CohortSpec, CohortSummary, EvaluationReport,
    MetricDefinition, MetricSummary, ScoreMetricObservation, ScoreMetricValue,
    canonical_sha256,
)
from src.contracts.interfaces import (
    BaseEvaluator, BaseMetric, BaseScoreMetric, InteractionDataset,
)

from .metrics import NDCGAtK, PrecisionAtK, RecallAtK
from .score_metrics import _score_keys
from .protocol import (
    EvaluationProtocol,
    RankingEvaluationData,
    RankingModel,
    RankingProviderProtocol,
    validate_interactions,
)


__all__ = ["Evaluator"]


def _integer(value: object, name: str, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < minimum
    ):
        raise DataValidationError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError(f"{name} must be a nonempty string.")
    return value


class Evaluator(BaseEvaluator):
    def __init__(
        self,
        protocol: EvaluationProtocol,
        metrics: Iterable[BaseMetric] | None = None,
    ) -> None:
        if not isinstance(protocol, EvaluationProtocol):
            raise ConfigurationError("protocol must be an EvaluationProtocol.")

        if metrics is None:
            metrics = [
                metric_type(k)
                for k in protocol.ks
                for metric_type in (RecallAtK, NDCGAtK)
            ]
        elif isinstance(metrics, (str, bytes, bytearray, Mapping, Set)):
            raise ConfigurationError("metrics must be an ordered iterable.")

        try:
            metrics = tuple(metrics)
        except TypeError as error:
            raise ConfigurationError("metrics must be an ordered iterable.") from error

        if not metrics:
            raise ConfigurationError("At least one metric is required.")

        names = []
        for metric in metrics:
            if not isinstance(metric, BaseMetric):
                raise ConfigurationError("Every metric must inherit shared BaseMetric.")

            k = metric.k
            if (
                isinstance(k, bool)
                or not isinstance(k, Integral)
                or k < 1
                or k not in protocol.ks
            ):
                raise ConfigurationError(
                    "Every metric must have a positive cutoff in protocol.ks."
                )

            name = metric.name
            if not isinstance(name, str) or not name.strip():
                raise ConfigurationError("Metric names must be nonempty strings.")
            if name in names:
                raise ConfigurationError("Metric names must be unique.")
            names.append(name)

        self.protocol = protocol
        self.metrics = metrics
        self._metric_names = tuple(names)

    def evaluate(
        self,
        model: RankingModel,
        train_dataset: InteractionDataset,
        evaluation_dataset: InteractionDataset,
        *,
        additional_seen_dataset: InteractionDataset | None = None,
    ) -> EvaluationResult:
        started = perf_counter()

        train = self._dataset_rows(train_dataset, "train", ("train",))
        if not train:
            raise EmptyDatasetError("Training interactions must not be empty.")

        evaluation = self._dataset_rows(
            evaluation_dataset,
            "evaluation",
            ("validation", "test"),
            reference=train_dataset,
        )

        additional = ()
        if additional_seen_dataset is not None:
            if evaluation_dataset.split_name != "test":
                raise DataValidationError(
                    "Additional validation history is allowed only when evaluating test."
                )
            additional = self._dataset_rows(
                additional_seen_dataset,
                "additional validation",
                ("validation",),
                reference=train_dataset,
            )

        self._validate_model(model, train_dataset)
        self._validate_disjoint(train, evaluation, additional)

        num_items = int(train_dataset.num_items)
        seen_items: dict[int, set[int]] = defaultdict(set)
        positive_train_users = set()

        for interaction in train:
            user_id = int(interaction.user_id)
            item_id = int(interaction.item_id)
            seen_items[user_id].add(item_id)
            if self.protocol.is_positive(interaction.rating):
                positive_train_users.add(user_id)

        for interaction in additional:
            seen_items[int(interaction.user_id)].add(int(interaction.item_id))

        ground_truth: dict[int, set[int]] = defaultdict(set)
        evaluation_users = set()

        for interaction in evaluation:
            user_id = int(interaction.user_id)
            evaluation_users.add(user_id)
            if self.protocol.is_positive(interaction.rating):
                ground_truth[user_id].add(int(interaction.item_id))

        per_user = []
        skipped_users = []

        for user_id in sorted(evaluation_users):
            if user_id not in positive_train_users:
                if self.protocol.cold_start_policy == "error":
                    raise ColdStartError(
                        f"User {user_id} has no positive training profile.",
                        user_id=user_id,
                    )
                skipped_users.append(SkippedUser(user_id, "no_positive_train"))
                continue

            relevant = frozenset(ground_truth[user_id])
            if not relevant and self.protocol.empty_ground_truth_policy == "skip":
                skipped_users.append(SkippedUser(user_id, "empty_ground_truth"))
                continue

            candidates = tuple(
                item_id
                for item_id in range(num_items)
                if not self.protocol.exclude_seen or item_id not in seen_items[user_id]
            )

            if not candidates:
                skipped_users.append(SkippedUser(user_id, "no_candidates"))
                continue

            recommended = self._recommend(model, user_id, candidates)
            values = {}

            for name, metric in zip(self._metric_names, self.metrics):
                value = (
                    metric.compute(set(relevant), recommended, num_total_items=num_items)
                    if relevant
                    else 0.0
                )
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise DataValidationError(f"Metric {name} must return a real scalar.")
                try:
                    value = float(value)
                except (OverflowError, ValueError) as error:
                    raise DataValidationError(f"Metric {name} must be finite.") from error
                if not isfinite(value) or not 0.0 <= value <= 1.0:
                    raise DataValidationError(
                        f"Metric {name} must return a finite value in [0, 1]."
                    )
                values[name] = value

            per_user.append(
                UserEvaluation(
                    user_id=user_id,
                    metrics=values,
                    recommended_items=recommended,
                    relevant_items=relevant,
                    candidate_count=len(candidates),
                )
            )

        averages = (
            {
                name: fsum(user.metrics[name] for user in per_user) / len(per_user)
                for name in self._metric_names
            }
            if per_user
            else {}
        )

        return EvaluationResult(
            model_name=model.name,
            split_name=evaluation_dataset.split_name,
            metrics=averages,
            per_user=tuple(per_user),
            skipped_users=tuple(skipped_users),
            evaluate_seconds=perf_counter() - started,
        )

    def evaluate_rankings(
        self,
        model: RankingProviderProtocol,
        data: RankingEvaluationData,
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> EvaluationResult:
        started = perf_counter()
        model_name = self._validate_ranking_inputs(model, data)
        per_user = []
        skipped_users = []

        total_users = len(data.user_ids)
        if progress is not None and total_users:
            progress(0, total_users)
        for processed, raw_user_id in enumerate(data.user_ids):
            if progress is not None and processed:
                progress(processed, total_users)
            user_id = int(raw_user_id)
            relevant = self._ranking_item_set(
                data.get_relevant_items(user_id),
                data.num_items,
                f"User {user_id} relevant items",
            )
            seen = self._ranking_item_set(
                data.get_seen_items(user_id),
                data.num_items,
                f"User {user_id} seen items",
            )
            if relevant.intersection(seen):
                raise DataValidationError(
                    f"User {user_id} relevant items overlap with known history."
                )

            has_positive = data.has_positive_train(user_id)
            if type(has_positive) is not bool:
                raise DataValidationError("has_positive_train must return a boolean.")
            if not has_positive:
                if self.protocol.cold_start_policy == "error":
                    raise ColdStartError(
                        f"User {user_id} has no positive training profile.",
                        user_id=user_id,
                    )
                skipped_users.append(SkippedUser(user_id, "no_positive_train"))
                continue

            if not relevant and self.protocol.empty_ground_truth_policy == "skip":
                skipped_users.append(SkippedUser(user_id, "empty_ground_truth"))
                continue

            candidate_count = data.num_items - len(seen)
            if candidate_count == 0:
                skipped_users.append(SkippedUser(user_id, "no_candidates"))
                continue

            ranked_items = model.rank_items(
                user_id,
                top_k=self.protocol.max_k,
                seen_items=seen,
            )
            recommended = self._validate_ranking(
                ranked_items,
                data.num_items,
                seen,
                min(self.protocol.max_k, candidate_count),
            )
            values = {}
            for name, metric in zip(self._metric_names, self.metrics):
                value = (
                    metric.compute(
                        set(relevant),
                        recommended,
                        num_total_items=data.num_items,
                    )
                    if relevant
                    else 0.0
                )
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise DataValidationError(f"Metric {name} must return a real scalar.")
                try:
                    value = float(value)
                except (OverflowError, ValueError) as error:
                    raise DataValidationError(f"Metric {name} must be finite.") from error
                if not isfinite(value) or not 0.0 <= value <= 1.0:
                    raise DataValidationError(
                        f"Metric {name} must return a finite value in [0, 1]."
                    )
                values[name] = value

            per_user.append(
                UserEvaluation(
                    user_id=user_id,
                    metrics=values,
                    recommended_items=recommended,
                    relevant_items=relevant,
                    candidate_count=candidate_count,
                )
            )

        averages = (
            {
                name: fsum(user.metrics[name] for user in per_user) / len(per_user)
                for name in self._metric_names
            }
            if per_user
            else {}
        )
        result = EvaluationResult(
            model_name=model_name,
            split_name=data.split_name,
            metrics=averages,
            per_user=tuple(per_user),
            skipped_users=tuple(skipped_users),
            evaluate_seconds=perf_counter() - started,
        )
        if progress is not None and total_users:
            progress(total_users, total_users)
        return result

    def _validate_ranking_inputs(
        self,
        model: RankingProviderProtocol,
        data: RankingEvaluationData,
        *,
        allow_seen: bool = False,
    ) -> str:
        if not self.protocol.exclude_seen and not allow_seen:
            raise ConfigurationError("Ranking-provider evaluation requires exclude_seen=True.")
        if not isinstance(data, RankingEvaluationData):
            raise DataValidationError("data must be RankingEvaluationData.")
        if _text(data.split_name, "data.split_name") not in ("validation", "test"):
            raise DataValidationError("Ranking data split_name must be validation or test.")
        num_users = _integer(data.num_users, "data.num_users", 1)
        num_items = _integer(data.num_items, "data.num_items", 1)
        if not isinstance(data.user_ids, tuple):
            raise DataValidationError("data.user_ids must be an ordered tuple.")
        user_ids = tuple(_integer(value, "data.user_ids entry") for value in data.user_ids)
        if user_ids != tuple(sorted(set(user_ids))):
            raise DataValidationError("data.user_ids must be sorted and unique.")
        if any(user_id >= num_users for user_id in user_ids):
            raise DataValidationError("data.user_ids contains an out-of-range user.")
        for name in ("get_relevant_items", "get_seen_items", "has_positive_train"):
            if not callable(getattr(data, name, None)):
                raise DataValidationError(f"data.{name} must be callable.")

        fingerprint = data.data_fingerprint
        if (
            not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(character not in "0123456789abcdef" for character in fingerprint)
        ):
            raise DataValidationError("data_fingerprint must be a lowercase SHA256 hex digest.")
        model_name = _text(getattr(model, "name", None), "model.name")
        for name, expected in (("num_users", num_users), ("num_items", num_items)):
            value = _integer(getattr(model, name, None), f"model.{name}", 1)
            if value != expected:
                raise DataValidationError(f"Ranking provider {name} does not match data.")
        if getattr(model, "data_fingerprint", None) != fingerprint:
            raise DataValidationError("Ranking provider and data fingerprints must match.")
        if not callable(getattr(model, "rank_items", None)):
            raise DataValidationError("Ranking provider must provide rank_items.")
        return model_name

    @staticmethod
    def _ranking_item_set(
        values: frozenset[int],
        num_items: int,
        label: str,
    ) -> frozenset[int]:
        if not isinstance(values, frozenset):
            raise DataValidationError(f"{label} must be a frozenset.")
        for value in values:
            item_id = _integer(value, label)
            if item_id >= num_items:
                raise DataValidationError(f"{label} contains an out-of-range item.")
        return values

    @staticmethod
    def _validate_ranking(
        ranking: Sequence[ScoredItem],
        num_items: int,
        seen_items: frozenset[int],
        expected_count: int,
    ) -> tuple[int, ...]:
        if (
            isinstance(ranking, (str, bytes, bytearray, Mapping))
            or not isinstance(ranking, Sequence)
        ):
            raise DataValidationError("rank_items must return an ordered sequence.")
        if len(ranking) != expected_count:
            raise DataValidationError("rank_items must fill the requested available top-K.")
        item_ids = []
        returned = set()
        raw_scores = []
        for entry in ranking:
            if not isinstance(entry, ScoredItem):
                raise DataValidationError("rank_items must return shared ScoredItem records.")
            item_id = _integer(entry.item_idx, "ranked item index")
            if item_id >= num_items or item_id in seen_items or item_id in returned:
                raise DataValidationError("Ranked items must be unique, unseen, in-range IDs.")
            raw_scores.append(entry.score)
            returned.add(item_id)
            item_ids.append(item_id)

        # Share full-scoring validation without rounding distinct large integers
        # or mixed real scalars to float64. Compare directly instead of negating
        # keys so signed minima and unsigned scores cannot overflow.
        scores = _score_keys(tuple(raw_scores), len(item_ids))
        for index in range(1, len(item_ids)):
            score, previous_score = scores[index], scores[index - 1]
            if (score > previous_score
                    or (score == previous_score and item_ids[index] < item_ids[index - 1])):
                raise DataValidationError(
                    "Ranked items must use descending scores and ascending IDs for ties."
                )
        return tuple(item_ids)

    @staticmethod
    def _dataset_rows(
        dataset: InteractionDataset,
        label: str,
        allowed_splits: tuple[str, ...],
        reference: InteractionDataset | None = None,
    ) -> tuple[Interaction, ...]:
        split_name = _text(getattr(dataset, "split_name", None), f"{label}.split_name")
        if split_name not in allowed_splits:
            raise DataValidationError(
                f"{label}.split_name must be one of {allowed_splits}."
            )

        num_users = _integer(getattr(dataset, "num_users", None), f"{label}.num_users", 1)
        num_items = _integer(getattr(dataset, "num_items", None), f"{label}.num_items", 1)
        count = _integer(
            getattr(dataset, "num_interactions", None),
            f"{label}.num_interactions",
        )

        for name in ("mapping_fingerprint", "fingerprint", "review_fingerprint"):
            _text(getattr(dataset, name, None), f"{label}.{name}")

        for name, expected in (("user_mapper", num_users), ("item_mapper", num_items)):
            mapper = getattr(dataset, name, None)
            size = _integer(getattr(mapper, "size", None), f"{label}.{name}.size")
            if size != expected:
                raise DataValidationError(f"{label}.{name}.size does not match dimensions.")

        if reference is not None:
            if (
                num_users != reference.num_users
                or num_items != reference.num_items
                or dataset.mapping_fingerprint != reference.mapping_fingerprint
            ):
                raise DataValidationError(
                    f"{label} must use the same dimensions and mapping as train."
                )

        records = getattr(dataset, "interactions", None)
        if (
            isinstance(records, (str, bytes, bytearray))
            or not isinstance(records, Sequence)
        ):
            raise DataValidationError(f"{label}.interactions must be an ordered sequence.")

        rows = validate_interactions(
            records,
            num_users,
            num_items,
            label,
        )
        if len(rows) != count:
            raise DataValidationError(f"{label}.num_interactions does not match its records.")
        return rows

    @staticmethod
    def _validate_model(
        model: RankingModel,
        train_dataset: InteractionDataset,
    ) -> None:
        if getattr(model, "is_fitted", False) is not True:
            raise ModelNotFittedError("The model must be fitted before evaluation.")

        _text(getattr(model, "name", None), "model.name")

        for name in ("num_users", "num_items"):
            value = _integer(getattr(model, name, None), f"model.{name}", 1)
            if value != getattr(train_dataset, name):
                raise DataValidationError(f"Model {name} does not match train.")

        mapping_fingerprint = _text(
            getattr(model, "mapping_fingerprint", None),
            "model.mapping_fingerprint",
        )
        train_fingerprint = _text(
            getattr(model, "train_fingerprint", None),
            "model.train_fingerprint",
        )
        if mapping_fingerprint != train_dataset.mapping_fingerprint:
            raise DataValidationError("Model and train mapping fingerprints must match.")
        if train_fingerprint != train_dataset.fingerprint:
            raise DataValidationError("Model must be fitted on the supplied train fingerprint.")
        if not callable(getattr(model, "score_items", None)):
            raise DataValidationError("Model must provide score_items(user_id, item_ids).")

    @staticmethod
    def _validate_disjoint(
        train: Sequence[Interaction],
        evaluation: Sequence[Interaction],
        additional: Sequence[Interaction],
    ) -> None:
        pair_sets = [
            {(row.user_id, row.item_id) for row in rows}
            for rows in (train, evaluation, additional)
        ]
        labels = ("train", "evaluation", "additional validation")

        for left, right in ((0, 1), (0, 2), (1, 2)):
            if pair_sets[left].intersection(pair_sets[right]):
                raise DataValidationError(
                    f"User-item pairs overlap between {labels[left]} and {labels[right]}."
                )

    def _recommend(
        self,
        model: RankingModel,
        user_id: int,
        candidates: Sequence[int],
    ) -> tuple[int, ...]:
        if not candidates:
            return ()

        raw_scores = model.score_items(user_id, candidates)

        if isinstance(raw_scores, np.ndarray):
            if raw_scores.ndim != 1 or raw_scores.dtype.kind not in "fiu":
                raise DataValidationError("Model scores must be a real numeric vector.")
            scores = np.asarray(raw_scores, dtype=float)
        else:
            if isinstance(raw_scores, (str, bytes, bytearray, Mapping, Set)):
                raise DataValidationError("Model scores must preserve candidate order.")
            try:
                values = tuple(raw_scores)
            except TypeError as error:
                raise DataValidationError("Model scores must be an ordered iterable.") from error
            if any(isinstance(value, bool) or not isinstance(value, Real) for value in values):
                raise DataValidationError("Model scores must contain real numbers without bool.")
            try:
                scores = np.asarray(values, dtype=float)
            except (TypeError, ValueError, OverflowError) as error:
                raise DataValidationError("Model scores must be finite real numbers.") from error

        if scores.shape != (len(candidates),):
            raise DataValidationError("Model must return one score for each candidate.")
        if not np.isfinite(scores).all():
            raise DataValidationError("Model scores must be finite.")

        item_ids = np.asarray(candidates, dtype=np.int64)
        order = np.lexsort((item_ids, -scores))[:self.protocol.max_k]
        return tuple(int(item_ids[index]) for index in order)

    def evaluate_report(
        self,
        model: RankingModel,
        train_dataset: InteractionDataset,
        evaluation_dataset: InteractionDataset,
        *,
        additional_seen_dataset: InteractionDataset | None = None,
        score_metrics: Iterable[BaseScoreMetric] = (),
        cohort_spec: CohortSpec | None = None,
    ) -> EvaluationReport:
        """Evaluate native datasets with additive score/cohort reporting.

        The original evaluate() API is unchanged. This method never fits the
        model. Ranking and score metrics share one score snapshot per user.
        """
        started = perf_counter()
        score_metrics = self._report_preflight(score_metrics, cohort_spec)
        train = self._dataset_rows(train_dataset, 'train', ('train',))
        if not train:
            raise EmptyDatasetError('Training interactions must not be empty.')
        evaluation = self._dataset_rows(
            evaluation_dataset, 'evaluation', ('validation', 'test'), reference=train_dataset)
        additional = ()
        if additional_seen_dataset is not None:
            if evaluation_dataset.split_name != 'test':
                raise DataValidationError('Additional validation history is allowed only for test.')
            additional = self._dataset_rows(
                additional_seen_dataset, 'additional validation', ('validation',), reference=train_dataset)
        self._validate_model(model, train_dataset)
        self._validate_disjoint(train, evaluation, additional)

        seen: dict[int, set[int]] = defaultdict(set)
        positive_train: dict[int, set[int]] = defaultdict(set)
        truth: dict[int, set[int]] = defaultdict(set)
        selected = set()
        for row in train:
            user, item = int(row.user_id), int(row.item_id)
            seen[user].add(item)
            if self.protocol.is_positive(row.rating):
                positive_train[user].add(item)
        for row in additional:
            seen[int(row.user_id)].add(int(row.item_id))
        for row in evaluation:
            user = int(row.user_id)
            selected.add(user)
            if self.protocol.is_positive(row.rating):
                truth[user].add(int(row.item_id))

        identity = {
            'identity_profile': 'native_dataset_v1',
            'mapping_fingerprint': train_dataset.mapping_fingerprint,
            'train_fingerprint': train_dataset.fingerprint,
            'evaluation_fingerprint': evaluation_dataset.fingerprint,
            'additional_seen_fingerprint': (additional_seen_dataset.fingerprint
                                             if additional_seen_dataset is not None else None),
        }
        derived = canonical_sha256({
            'definition': 'native_evaluation_context/1', **identity,
            'num_users': int(train_dataset.num_users), 'num_items': int(train_dataset.num_items),
            'split': evaluation_dataset.split_name,
        })
        data = RankingEvaluationData(
            split_name=evaluation_dataset.split_name,
            num_users=int(train_dataset.num_users),
            num_items=int(train_dataset.num_items),
            user_ids=tuple(sorted(selected)),
            get_relevant_items=lambda user: frozenset(truth.get(user, ())),
            get_seen_items=lambda user: frozenset(seen.get(user, ())),
            has_positive_train=lambda user: bool(positive_train.get(user)),
            data_fingerprint=derived,
            get_positive_train_count=lambda user: len(positive_train.get(user, ())),
        )
        history_policy = 'train_validation' if additional_seen_dataset is not None else 'train_only'
        strict = (
            self.protocol.exclude_seen and self.protocol.empty_ground_truth_policy == 'skip'
            and self.protocol.cold_start_policy == 'skip'
            and (data.split_name == 'validation' or additional_seen_dataset is not None)
        )
        metadata = {
            **identity,
            'data_fingerprint': derived,
            'data_fingerprint_kind': 'derived_native_context/1',
            'history_policy': history_policy,
            'protocol_profile': 'topk_binary/2.0' if strict else 'custom',
            'positive_train_count_source': 'verified_train_pairs',
        }
        return self._run_report(
            model, data, score_metrics, cohort_spec,
            provider_mode=False, progress=None, metadata=metadata, started=started)

    def evaluate_rankings_report(
        self,
        model: RankingProviderProtocol,
        data: RankingEvaluationData,
        *,
        score_metrics: Iterable[BaseScoreMetric] = (),
        cohort_spec: CohortSpec | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> EvaluationReport:
        """Report on a verified provider context, preserving rank-only support.

        Requesting score metrics requires score_items before any user is scored.
        Callback-provided history is not relabeled as train+validation merely
        because the selected split is test.
        """
        started = perf_counter()
        score_metrics = self._report_preflight(score_metrics, cohort_spec, progress)
        self._validate_ranking_inputs(model, data, allow_seen=True)
        if score_metrics and not callable(getattr(model, 'score_items', None)):
            raise ConfigurationError('Score metrics require provider.score_items(user_id, item_ids).')
        if cohort_spec is not None and not callable(data.get_positive_train_count):
            raise ConfigurationError('Cohort analysis requires get_positive_train_count.')
        metadata = {
            'identity_profile': 'ranking_provider_context_v1',
            'data_fingerprint': data.data_fingerprint,
            'data_fingerprint_kind': 'provided_context_identity',
            'history_policy': 'provided_context',
            'protocol_profile': 'custom',
            'positive_train_count_source': 'provider_callback' if cohort_spec is not None else None,
        }
        return self._run_report(
            model, data, score_metrics, cohort_spec,
            provider_mode=True, progress=progress, metadata=metadata, started=started)

    def _report_preflight(self, score_metrics, cohort_spec, progress=None):
        if cohort_spec is not None and not isinstance(cohort_spec, CohortSpec):
            raise ConfigurationError('cohort_spec must be a shared CohortSpec or None.')
        if progress is not None and not callable(progress):
            raise ConfigurationError('progress must be callable or None.')
        if isinstance(score_metrics, (str, bytes, bytearray, Mapping, Set)):
            raise ConfigurationError('score_metrics must be an ordered iterable.')
        try:
            values = tuple(score_metrics)
        except TypeError as error:
            raise ConfigurationError('score_metrics must be an ordered iterable.') from error
        names = set(self._metric_names)
        for metric in values:
            if not isinstance(metric, BaseScoreMetric):
                raise ConfigurationError('Every score metric must inherit shared BaseScoreMetric.')
            name = metric.name
            if not isinstance(name, str) or not name.strip() or name in names:
                raise ConfigurationError('Score metric names must be nonblank, unique and disjoint from ranking metrics.')
            names.add(name)
        # Validate metadata now, including AUC being score-only, not after a run.
        self._report_definitions(values)
        return values

    def _report_definitions(self, score_metrics):
        definitions = []
        known = (
            (RecallAtK, 'recall_binary/1', 'hits / positive_count'),
            (NDCGAtK, 'ndcg_binary_log2/1', 'binary DCG / ideal DCG at K'),
            (PrecisionAtK, 'precision_fixed_k/1', 'hits / requested K'),
        )
        for name, metric in zip(self._metric_names, self.metrics):
            if metric.name != name:
                raise ConfigurationError('Ranking metric identity changed after Evaluator construction.')
            version = f'{type(metric).__module__}.{type(metric).__qualname__}/unversioned'
            normalization = 'implementation_defined'
            for kind, candidate_version, candidate_normalization in known:
                if type(metric) is kind:
                    version, normalization = candidate_version, candidate_normalization
                    break
            definitions.append(MetricDefinition(
                name, getattr(metric, 'definition_version', version), 'ranking', metric.k,
                getattr(metric, 'higher_is_better', True), getattr(metric, 'unit', 'ratio'),
                'macro_user_mean', getattr(metric, 'normalization', normalization)))
        for metric in score_metrics:
            fallback = f'{type(metric).__module__}.{type(metric).__qualname__}/unversioned'
            normalization = ('positive-negative pairs; exact score ties receive 0.5'
                             if metric.name == 'AUC' else 'implementation_defined')
            definitions.append(MetricDefinition(
                metric.name, getattr(metric, 'definition_version', fallback), 'score', None,
                getattr(metric, 'higher_is_better', True), getattr(metric, 'unit', 'ratio'),
                'macro_defined_user_mean', getattr(metric, 'normalization', normalization)))
        return tuple(definitions)

    @staticmethod
    def _report_candidates(num_items, seen, exclude_seen):
        if exclude_seen:
            mask = np.ones(num_items, dtype=bool)
            if seen:
                mask[np.fromiter(seen, dtype=np.int64, count=len(seen))] = False
            items = np.flatnonzero(mask).astype(np.int64, copy=False)
        else:
            items = np.arange(num_items, dtype=np.int64)
        items.flags.writeable = False
        return items

    @staticmethod
    def _report_score_vector(model, user_id, candidates):
        raw = model.score_items(user_id, candidates)
        if not isinstance(raw, np.ndarray):
            if isinstance(raw, (str, bytes, bytearray, Mapping, Set)):
                raise DataValidationError('Model scores must be an ordered iterable.')
            try:
                raw = tuple(raw)
            except TypeError as error:
                raise DataValidationError('Model scores must be an ordered iterable.') from error
        # Reuse the package's exact score validation: never cast int64 to float
        # before ranking/AUC, and reject masked/nonfinite/bool/misaligned values.
        scores = _score_keys(raw, len(candidates))
        scores.flags.writeable = False
        return scores

    @staticmethod
    def _report_top_items(candidates, scores, top_k):
        # Input IDs are ascending. A stable ascending score sort preserves that
        # order within ties. Visit score groups in reverse, NOT individual IDs.
        # This avoids unsigned/signed integer overflow from negating scores.
        order = np.argsort(scores, kind='mergesort')
        ordered_scores = scores[order]
        starts = np.concatenate((np.array([0], dtype=np.intp),
                                 np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1))
        ends = np.concatenate((starts[1:], np.array([len(candidates)], dtype=np.intp)))
        wanted = min(top_k, len(candidates))
        result = []
        for start, end in zip(starts[::-1], ends[::-1]):
            for position in order[start:end][:wanted - len(result)]:
                result.append(int(candidates[position]))
            if len(result) == wanted:
                break
        return tuple(result)

    def _report_ranking_values(self, relevant, recommended, num_items):
        values = {}
        for name, metric in zip(self._metric_names, self.metrics):
            raw = metric.compute(set(relevant), recommended, num_total_items=num_items) if relevant else 0.0
            if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Real):
                raise DataValidationError(f'Metric {name} must return a real scalar without bool.')
            try:
                value = float(raw)
            except (OverflowError, ValueError) as error:
                raise DataValidationError(f'Metric {name} must be finite.') from error
            if not isfinite(value) or not 0 <= value <= 1:
                raise DataValidationError(f'Metric {name} must return a finite value in [0, 1].')
            values[name] = value
        return values

    @staticmethod
    def _report_summary(name, values, reasons):
        reasons = Counter(reasons)
        return MetricSummary(
            metric_name=name, value=fsum(values) / len(values) if values else None,
            num_defined_users=len(values), num_undefined_users=sum(reasons.values()),
            undefined_reasons=dict(sorted(reasons.items())))

    def _report_cohorts(self, result, score_values, members, cohort_spec, score_names):
        if cohort_spec is None:
            return ()
        rows = {row.user_id: row for row in result.per_user}
        scores = {(row.user_id, row.metric_name): row for row in score_values}
        endpoints = (1, *cohort_spec.boundaries, None)
        groups = []
        for lower, upper in zip(endpoints, endpoints[1:]):
            ids = [member.user_id for member in members if member.positive_train_count >= lower
                   and (upper is None or member.positive_train_count < upper)]
            summaries = [self._report_summary(name, [rows[uid].metrics[name] for uid in ids], [])
                         for name in self._metric_names]
            for name in score_names:
                selected = [scores[(uid, name)] for uid in ids]
                summaries.append(self._report_summary(
                    name, [row.value for row in selected if row.value is not None],
                    [row.undefined_reason for row in selected if row.value is None]))
            cohort_id = f'positive_train_{lower}_' + (str(upper - 1) if upper is not None else 'plus')
            groups.append(CohortSummary(cohort_id, lower, upper, len(ids), tuple(summaries)))
        return tuple(groups)

    def _run_report(
        self, model, data, score_metrics, cohort_spec, *, provider_mode, progress, metadata, started,
    ):
        definitions = self._report_definitions(score_metrics)
        score_names = tuple(definition.name for definition in definitions if definition.family == 'score')
        max_ranking_k = max(metric.k for metric in self.metrics)
        if score_metrics and not callable(getattr(model, 'score_items', None)):
            raise ConfigurationError('Score metrics require score_items(user_id, item_ids).')
        if cohort_spec is not None and not callable(data.get_positive_train_count):
            raise ConfigurationError('Cohort analysis requires get_positive_train_count.')
        per_user, skipped, score_rows, members = [], [], [], []
        total = len(data.user_ids)
        context_digest = sha256()
        self._report_hash_update(context_digest, {
            'definition': 'candidate_context_stream/1', 'data_fingerprint': data.data_fingerprint,
            'num_items': int(data.num_items), 'exclude_seen': self.protocol.exclude_seen,
        })
        if progress is not None and total:
            progress(0, total)
        for processed, raw_user in enumerate(data.user_ids):
            if progress is not None and processed:
                progress(processed, total)
            user = int(raw_user)
            relevant = frozenset(int(i) for i in self._ranking_item_set(
                data.get_relevant_items(user), data.num_items, f'User {user} relevant items'))
            seen = frozenset(int(i) for i in self._ranking_item_set(
                data.get_seen_items(user), data.num_items, f'User {user} seen items'))
            if relevant.intersection(seen):
                raise DataValidationError(f'User {user} positives overlap known history.')
            has_positive = data.has_positive_train(user)
            if type(has_positive) is not bool:
                raise DataValidationError('has_positive_train must return a bool.')
            positive_train_count = None
            if cohort_spec is not None:
                positive_train_count = _integer(data.get_positive_train_count(user), 'positive train count')
                if positive_train_count > min(int(data.num_items), len(seen)):
                    raise DataValidationError('Positive train count exceeds the provided history/catalog.')
                if (positive_train_count > 0) != has_positive:
                    raise DataValidationError('Positive train count disagrees with has_positive_train.')
            # Freeze/hash these exact callback results once, including skipped
            # users; never call them again to reconstruct report metadata.
            self._report_hash_update(context_digest, [user, sorted(seen), sorted(relevant)])
            if not has_positive:
                if self.protocol.cold_start_policy == 'error':
                    raise ColdStartError(f'User {user} has no positive training profile.', user_id=user)
                skipped.append(SkippedUser(user, 'no_positive_train'))
                continue
            if not relevant and self.protocol.empty_ground_truth_policy == 'skip':
                skipped.append(SkippedUser(user, 'empty_ground_truth'))
                continue
            candidates = self._report_candidates(int(data.num_items), seen, self.protocol.exclude_seen)
            if not len(candidates):
                skipped.append(SkippedUser(user, 'no_candidates'))
                continue
            if provider_mode and not score_metrics:
                # Preserve the old optimized provider request and trim only the
                # report's retained ranking when metrics use a subset of Ks.
                recommended = self._validate_ranking(
                    model.rank_items(user, top_k=self.protocol.max_k,
                                     seen_items=seen if self.protocol.exclude_seen else frozenset()),
                    int(data.num_items), seen if self.protocol.exclude_seen else frozenset(),
                    min(self.protocol.max_k, len(candidates)))[:max_ranking_k]
                scores = None
            else:
                scores = self._report_score_vector(model, user, candidates)
                recommended = self._report_top_items(candidates, scores, max_ranking_k)
            values = self._report_ranking_values(relevant, recommended, int(data.num_items))
            per_user.append(UserEvaluation(user, values, recommended, relevant, len(candidates)))
            for name, metric in zip(score_names, score_metrics):
                raw = metric.compute(relevant, candidates, scores)
                if not isinstance(raw, ScoreMetricObservation):
                    raise DataValidationError(f'Score metric {name} must return ScoreMetricObservation.')
                checked = ScoreMetricObservation(raw.value, raw.undefined_reason)
                score_rows.append(ScoreMetricValue(user, name, checked.value, checked.undefined_reason,
                                                   len(relevant), len(candidates) - len(relevant)))
            if cohort_spec is not None:
                members.append(CohortMember(user, positive_train_count))

        averages = {name: fsum(row.metrics[name] for row in per_user) / len(per_user)
                    for name in self._metric_names} if per_user else {}
        summaries = []
        for name in score_names:
            selected = [row for row in score_rows if row.metric_name == name]
            summaries.append(self._report_summary(
                name, [row.value for row in selected if row.value is not None],
                [row.undefined_reason for row in selected if row.value is None]))
        result = EvaluationResult(
            model_name=model.name, split_name=data.split_name, metrics=averages,
            per_user=tuple(per_user), skipped_users=tuple(skipped),
            evaluate_seconds=perf_counter() - started)
        # Requested names are retained even when every user was skipped. Keep
        # this context local: no per-run state is attached to the evaluator.
        cohorts = self._report_cohorts(result, score_rows, members, cohort_spec, score_names)
        eligible_ids = tuple(row.user_id for row in per_user)
        candidate_fingerprint = context_digest.hexdigest()
        report_metadata = {
            **metadata,
            'source_kind': 'recomputed_benchmark', 'recomputed': True,
            'protocol': self.protocol.to_dict(),
            'ranking_cutoffs': sorted({metric.k for metric in self.metrics}),
            'candidate_policy': ('full_train_catalog_minus_history' if self.protocol.exclude_seen else 'full_train_catalog'),
            'ranking_tie_policy': 'score_desc_item_index_asc',
            'auc_negative_policy': 'catalog_complement' if 'AUC' in score_names else None,
            'auc_tie_policy': 'exact_score_equal_half_credit' if 'AUC' in score_names else None,
            'selected_user_count': total,
            'num_evaluated_users': len(per_user), 'num_skipped_users': len(skipped),
            'selected_user_fingerprint': canonical_sha256(tuple(int(i) for i in data.user_ids)),
            'cohort_fingerprint': canonical_sha256(eligible_ids),
            'candidate_context_fingerprint': candidate_fingerprint,
            'candidate_context_definition': 'candidate_context_stream/1',
            'defined_user_fingerprints': {
                name: canonical_sha256(tuple(row.user_id for row in score_rows
                                              if row.metric_name == name and row.value is not None))
                for name in score_names},
            'cohort_boundaries': list(cohort_spec.boundaries) if cohort_spec is not None else None,
            'positive_train_count_fingerprint': (canonical_sha256(
                tuple((member.user_id, member.positive_train_count) for member in members))
                if cohort_spec is not None else None),
            'fit_performed_by_evaluator': False,
            'fit_performed': False, 'fit_seconds': None,
            'timing_scope': 'preflight_context_scoring_metrics_aggregation; excludes_report_snapshot_and_export',
        }
        report_metadata['comparison_key'] = canonical_sha256({
            'candidate_context_fingerprint': candidate_fingerprint,
            'cohort_fingerprint': report_metadata['cohort_fingerprint'],
            'protocol': self.protocol.to_dict(),
            'history_policy': metadata['history_policy'],
            'metric_definitions': definitions,
        })
        # The overall comparison key is independent of how a fixed eligible
        # cohort is partitioned for analysis. Group comparisons additionally
        # bind both boundaries and verified per-user train-positive counts.
        report_metadata['comparison_key_scope'] = 'overall_metrics'
        report_metadata['cohort_comparison_key'] = (canonical_sha256({
            'comparison_key': report_metadata['comparison_key'],
            'boundaries': cohort_spec.boundaries,
            'positive_train_count_fingerprint': report_metadata['positive_train_count_fingerprint'],
        }) if cohort_spec is not None else None)
        # Include cohort and metadata aggregation in the measured phase. DTO
        # snapshot/validation and disk export remain outside this timing.
        result = EvaluationResult(
            model_name=result.model_name, split_name=result.split_name, metrics=result.metrics,
            per_user=result.per_user, skipped_users=result.skipped_users,
            evaluate_seconds=perf_counter() - started)
        report = EvaluationReport(
            ranking_result=result, metric_definitions=definitions,
            score_values=tuple(score_rows), score_summaries=tuple(summaries),
            cohort_summaries=cohorts, cohort_members=tuple(members), metadata=report_metadata)
        if progress is not None and total:
            progress(total, total)
        return report

    @staticmethod
    def _report_hash_update(digest, value):
        # Length-prefix canonical JSON to avoid ambiguous stream boundaries.
        payload = json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(',', ':'), allow_nan=False).encode('utf-8')
        digest.update(len(payload).to_bytes(8, 'big'))
        digest.update(payload)
