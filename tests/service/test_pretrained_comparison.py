import tracemalloc
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

from src.integration import LegacyPretrainedComparisonAdapter
from src.models.pretrained import PretrainedRecommender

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


class GenreStubPretrained(StubPretrained):
    def __init__(self, name, genre):
        super().__init__(name)
        self.game_genres = {"g1": (genre,)}

    def recommend_games(self, user_id, *, top_k, exclude_played, genre_filter):
        assert genre_filter == ("action",)
        if "Action" not in self.game_genres["g1"]:
            return []
        rows = super().recommend_games(user_id, top_k=top_k, exclude_played=exclude_played)
        return [replace(rows[0], genres=self.game_genres["g1"])]


@pytest.mark.parametrize("names", [("BPR", "TextBPR", "LightGCN"), ("TextBPR", "LightGCN", "BPR")])
def test_genre_filter_isolates_model_without_genre_metadata(names):
    service = PretrainedComparisonService({
        "BPR": GenreStubPretrained("bpr", "Action"),
        "TextBPR": StubPretrained("text_bpr"),
        "LightGCN": GenreStubPretrained("lightgcn", "Action"),
    })

    result = service.compare_recommendations("u0", names, genre_filter="Action")

    assert tuple(result.results) == names
    missing_genres = result.results["TextBPR"]
    assert (missing_genres.status, missing_genres.error_code) == ("error", "ConfigurationError")
    assert "Genre filtering is unavailable" in missing_genres.error_message
    for name in ("BPR", "LightGCN"):
        assert result.results[name].status == "success"
        assert [row.game_id for row in result.results[name].recommendations] == ["g1"]


def test_genre_filter_reports_disagreement_after_excluding_unsupported_model():
    service = PretrainedComparisonService({
        "BPR": GenreStubPretrained("bpr", "Action"),
        "TextBPR": StubPretrained("text_bpr"),
        "LightGCN": GenreStubPretrained("lightgcn", "RPG"),
    })

    result = service.compare_recommendations("u0", service.available_models, genre_filter="Action")

    assert "Genre filtering is unavailable" in result.results["TextBPR"].error_message
    assert result.results["BPR"].status == "success"
    assert result.results["LightGCN"].status == "success"
    assert not result.results["LightGCN"].recommendations
    assert service.recommend_models("u0", genre_filter="Action").comparison_scope == "independent"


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
    history = np.column_stack((np.arange(500_000, dtype=np.int64), np.zeros(500_000, dtype=np.int64)))
    history.flags.writeable = False
    users = MappingProxyType({str(index): index for index in range(500_000)})

    def loaded_adapter(name):
        model = PretrainedRecommender()
        model._users, model._items, model._seen = users, ("g0", "g1"), history
        model.model_name = name
        model.provenance = {"data_fingerprint": "same"}
        return LegacyPretrainedComparisonAdapter(model)

    bpr, text = loaded_adapter("bpr"), loaded_adapter("text_bpr")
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
        expected_data_fingerprint="same",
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



@pytest.mark.parametrize("history", [[[0, 0]], []])
def test_public_list_history_is_normalized_and_can_serve(history):
    model = StubPretrained("bpr")
    model._seen = history
    result = PretrainedComparisonService({"BPR": model}).compare_recommendations("u0", ["BPR"])
    assert result.results["BPR"].recommendations[0].game_id == "g1"


def test_conflicting_sources_have_no_implicit_winner_and_do_not_block_single_selection():
    old = StubPretrained("old", fingerprint="before", users=("old-user",))
    new = StubPretrained("new", fingerprint="after")
    for order in ({"Old": old, "New": new}, {"New": new, "Old": old}):
        service = PretrainedComparisonService(order)
        result = service.compare_recommendations("u0", ["Old", "New"])
        assert result.results["Old"].error_code == "UnknownUserError"
        assert result.results["New"].status == "success"
        assert service.recommend_models("u0").comparison_scope == "unknown"
        assert not service.configuration_errors
        assert service.compare_recommendations("u0", ["New"]).results["New"].status == "success"


def test_pinning_source_does_not_force_identical_history():
    first = StubPretrained("first")
    second = StubPretrained("second")
    second._seen = np.array([[0, 1]], dtype=np.int64)
    service = PretrainedComparisonService({"First": first, "Second": second},
                                          expected_data_fingerprint="same")
    result = service.compare_recommendations("u0", ["First", "Second"])
    assert result.results["First"].status == "success"
    # The second provider wrongly recommends its own seen item.
    assert result.results["Second"].error_code == "DataValidationError"
    assert service.recommend_models("u0", exclude_played=False).comparison_scope == "independent"


@pytest.mark.parametrize("wrong_name", ["Popularity", ""])
def test_result_with_wrong_execution_identity_is_isolated(wrong_name):
    class WrongModel(StubPretrained):
        def recommend_games(self, *args, **kwargs):
            return [replace(super().recommend_games(*args, **kwargs)[0], model_name=wrong_name)]

    service = PretrainedComparisonService({"Wrong": WrongModel("actual"), "Right": StubPretrained("right")})
    results = service.compare_recommendations("u0", ["Wrong", "Right"]).results
    assert results["Wrong"].error_code == "DataValidationError"
    assert results["Right"].status == "success"


def test_mutation_of_original_history_is_detected_after_inference():
    class ChangesHistory(StubPretrained):
        def recommend_games(self, *args, **kwargs):
            self._seen[0, 1] = 1
            return super().recommend_games(*args, **kwargs)

    service = PretrainedComparisonService(
        {"Changed": ChangesHistory("changed"), "Good": StubPretrained("good")}
    )
    results = service.compare_recommendations("u0", ["Changed", "Good"]).results
    assert results["Changed"].error_code == "DataValidationError"
    assert "changed after registration" in results["Changed"].error_message
    assert results["Good"].status == "success"
