"""Exercise the real Evaluation producer through the Phase 2 benchmark reader."""

import pytest

from src.service.benchmark_audit import audit_view, bundle_identity
from src.service.benchmark_reader import BenchmarkReportReader


def test_phase2_producer_reports_roundtrip_and_keep_real_coverage():
    pytest.importorskip("cornac", reason="The producer integration fixture requires Cornac.")
    from tests.evaluation.test_extended_benchmark import ExtendedBenchmarkFixture

    fixture = ExtendedBenchmarkFixture()
    fixture.setUpClass()
    fixture.setUp()
    try:
        from tests.evaluation.helpers import make_legacy_fixture
        fixture.fixture = make_legacy_fixture(fixture.root, include_lightgcn=True)
        fixture.config["models"].insert(2, {
            **fixture.config["models"][0], "model_id": "lightgcn", "display_name": "LightGCN",
            "artifact_path": str(fixture.fixture["bundles"]["lightgcn"]),
        })
        paths = fixture.run_fixture()
        reader = BenchmarkReportReader(paths["summary"].parent.parent)
        (info,) = reader.list_runs()
        view = reader.load_run(info.run_id)
        assert info.status == "completed" and len(view.score_rows) == 4
        assert len(view.cohort_rows) == 56
        bpr_auc = next(row for row in view.score_rows if row["model_name"] == "BPR")
        assert bpr_auc["value"] == 1.0
        assert bpr_auc["num_defined_users"] == bpr_auc["num_undefined_users"] == 1
        assert bpr_auc["undefined_reasons"] == {"no_negative": 1}
        installed = {kind: bundle_identity(fixture.fixture["bundles"][kind])
                     for kind in ("bpr", "text_bpr", "lightgcn")}
        audit = audit_view(view, installed)
        lightgcn = next(row for row in view.score_rows if row["model_name"] == "LightGCN")
        assert lightgcn["value"] == bpr_auc["value"] and lightgcn["num_defined_users"] == 1
        assert audit["common_context"] and audit["comparable"]
        assert [entry["status"] for entry in audit["models"]] == ["matched", "matched", "matched", "unknown"]
        paths["score_summary"].write_bytes(paths["score_summary"].read_bytes() + b"\n")
        assert not reader.list_runs() and info.run_id in reader.errors
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize("all_skipped", [False, True])
def test_phase2_reports_with_empty_sidecars_remain_readable(all_skipped):
    from dataclasses import replace
    from tests.evaluation.helpers import FixedScoreModel, make_splits
    from tests.evaluation.test_reporting import ReportingTests
    from src.contracts import CohortSpec, Interaction
    from src.evaluation.evaluator import Evaluator
    from src.evaluation.protocol import EvaluationProtocol
    from src.evaluation.score_metrics import AUC

    fixture = ReportingTests()
    fixture.setUp()
    try:
        if all_skipped:
            splits = make_splits()
            target = replace(splits.validation, interactions=(Interaction(2, 1, 1.),))
            report = Evaluator(EvaluationProtocol(ks=(1, 2))).evaluate_report(
                FixedScoreModel(splits.train), splits.train, target,
                score_metrics=(AUC(),), cohort_spec=CohortSpec(),
            )
        else:
            report = fixture.report(scores=False, cohorts=False)
        paths = fixture.save(report)
        reader = BenchmarkReportReader(paths["summary"].parent)
        (info,) = reader.list_runs()
        view = reader.load_run(info.run_id)
        if all_skipped:
            assert view.ranking_rows[0]["num_evaluated_users"] == 0
            assert view.score_rows[0]["value"] is None
            assert view.score_rows[0]["num_defined_users"] == view.score_rows[0]["num_undefined_users"] == 0
        else:
            assert view.ranking_rows[0]["num_evaluated_users"] == 2
            assert not view.score_rows and not view.cohort_rows
    finally:
        fixture.doCleanups()
