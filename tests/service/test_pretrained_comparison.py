import numpy as np
import tracemalloc

from src.contracts.dto import RecommendationResult
from src.service.pretrained_comparison import PretrainedComparisonMetadata, PretrainedComparisonService


class StubPretrained:
    def __init__(self, name, *, fingerprint="same", users=("u0",), items=("g0", "g1")):
        self.model_name = name
        self.provenance = {"data_fingerprint": fingerprint}
        self._users = {user: i for i, user in enumerate(users)}
        self._items = tuple(items)
        self._seen = np.asarray([[0, 0]], dtype=np.int64)
        self.allow_cold_start_fallback = True

    @property
    def comparison_metadata(self):
        return PretrainedComparisonMetadata(self.provenance, self._users, self._items, self._seen)

    def recommend_games(self, user_id, *, top_k, exclude_played):
        return [RecommendationResult(
            rank=1, game_id="g1", title="Game 1", genres=(), predicted_score=0.5,
            model_name=self.model_name,
        )]


def test_pretrained_comparison_runs_compatible_models_and_normalizes_names():
    bpr = StubPretrained("bpr")
    text_bpr = StubPretrained("text_bpr")
    service = PretrainedComparisonService({"BPR": bpr, "TextBPR": text_bpr})

    result = service.compare_recommendations("u0", ["BPR", "TextBPR"], top_k=5)

    assert [entry.status for entry in result.results.values()] == ["success", "success"]
    assert result.results["BPR"].recommendations[0].model_name == "BPR"
    assert result.results["TextBPR"].actual_model_name == "text_bpr"
    assert all(not row.is_fallback for entry in result.results.values() for row in entry.recommendations)
    assert bpr.allow_cold_start_fallback is True
    assert text_bpr.allow_cold_start_fallback is True
    assert set(service.validation_seconds) == {"BPR", "TextBPR"}
    assert service.startup_seconds >= max(service.validation_seconds.values())


def test_comparison_accepts_public_metadata_without_model_internals():
    class PublicModel:
        model_name = "public"
        comparison_metadata = PretrainedComparisonMetadata(
            {"data_fingerprint": "same"}, {"u0": 0}, ("g0", "g1"),
            np.asarray([[0, 0]], dtype=np.int64),
        )

        def recommend_games(self, user_id, *, top_k, exclude_played):
            return []

    result = PretrainedComparisonService({"Public": PublicModel()}).compare_recommendations(
        "u0", ["Public"]
    )
    assert result.results["Public"].status == "success"


def test_legacy_model_requires_explicit_boundary_adapter():
    class PrivateOnlyModel:
        model_name = "legacy"
        provenance = {"data_fingerprint": "same"}
        _users = {"u0": 0}
        _items = ("g0", "g1")
        _seen = np.asarray([[0, 0]], dtype=np.int64)

        def recommend_games(self, user_id, *, top_k, exclude_played):
            return []

    result = PretrainedComparisonService({"Legacy": PrivateOnlyModel()}).compare_recommendations(
        "u0", ["Legacy"]
    )
    assert result.results["Legacy"].error_code == "DataValidationError"
    assert "comparison metadata" in result.results["Legacy"].error_message


def test_comparison_does_not_copy_interaction_history():
    bpr = StubPretrained("bpr")
    text = StubPretrained("text_bpr")
    # Two roughly 8 MiB arrays; the comparator should hold only small digests.
    history = np.column_stack((np.arange(500_000, dtype=np.int64), np.zeros(500_000, dtype=np.int64)))
    users = {str(index): index for index in range(500_000)}
    bpr._users = text._users = users
    bpr._seen = text._seen = history
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    comparison = PretrainedComparisonService({"BPR": bpr, "TextBPR": text})
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert comparison._descriptors["BPR"] == comparison._descriptors["TextBPR"]
    assert peak - before < 5_000_000


def test_pretrained_comparison_isolates_missing_and_incompatible_models():
    service = PretrainedComparisonService(
        {"BPR": StubPretrained("bpr"), "Wrong": StubPretrained("wrong", fingerprint="other")},
        model_errors={"TextBPR": ("FileNotFoundError", "bundle is missing")},
    )

    result = service.compare_recommendations("u0", ["BPR", "TextBPR", "Wrong"])

    assert result.results["BPR"].status == "success"
    assert result.results["TextBPR"].error_code == "FileNotFoundError"
    assert result.results["Wrong"].error_code == "DataValidationError"


def test_invalid_first_bundle_does_not_skip_validation_of_later_bundle():
    invalid_reference = StubPretrained("broken")
    invalid_reference.provenance = None
    valid = StubPretrained("text_bpr")
    service = PretrainedComparisonService({"BPR": invalid_reference, "TextBPR": valid})

    result = service.compare_recommendations("u0", ["BPR", "TextBPR"])

    assert result.results["BPR"].status == "error"
    assert result.results["BPR"].error_code == "DataValidationError"
    assert "provenance" in result.results["BPR"].error_message.lower()
    assert result.results["TextBPR"].status == "success"


def test_no_bundle_with_verifiable_metadata_never_returns_success():
    missing_fingerprint = StubPretrained("bpr")
    missing_fingerprint.provenance = {"data_fingerprint": ""}
    missing_history = StubPretrained("text_bpr")
    missing_history._seen = None
    service = PretrainedComparisonService({
        "BPR": missing_fingerprint,
        "TextBPR": missing_history,
    })

    result = service.compare_recommendations("u0", ["BPR", "TextBPR"])

    assert all(entry.status == "error" for entry in result.results.values())
    assert all(entry.error_code == "DataValidationError" for entry in result.results.values())
