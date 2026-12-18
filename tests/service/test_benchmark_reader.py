import hashlib
import json

import pytest

from src.contracts import BenchmarkRunView, DataValidationError, InvalidParameterError, canonical_sha256
from src.service.benchmark_audit import audit_report, audit_view
from src.service.benchmark_reader import BenchmarkReportReader, PAYLOADS, SCHEMA, file_digest


def publish(folder, *, undefined=False):
    """Minimal recomputed report with a display name different from the slot ID."""
    folder.mkdir()
    reasons = {"no_negative": 1} if undefined else {}
    cohort = canonical_sha256([0])
    defined = canonical_sha256([] if undefined else [0])
    score = {
        "value": None if undefined else 0., "num_defined_users": int(not undefined),
        "num_undefined_users": int(undefined), "undefined_reasons": reasons, "defined_user_fingerprint": defined,
    }
    identity = {"weights_sha256": "a"*64, "model_info_sha256": "b"*64, "data_fingerprint": "train"}
    name = "BPR small"
    definition = {"name": "AUC", "definition_version": "auc/1", "family": "score", "k": None,
                  "higher_is_better": True, "unit": "ratio", "aggregation": "macro", "normalization": "pairs"}
    context = {
        "cohort_fingerprint": cohort, "candidate_context_fingerprint": canonical_sha256(["g1", "g2"]),
        "history_policy": "train_validation", "protocol": {"ks": [5]}, "metric_definitions": [definition, {
            **definition, "name": "Recall@5", "family": "ranking", "k": 5,
        }],
    }
    cfg = {
        **context,
        "schema_version": SCHEMA, "run_id": folder.name, "split": "test", "recomputed": True,
        "created_at_utc": "2026-01-01T00:00:00Z", "comparison_key": canonical_sha256(context),
        "variant_models": {"small": name},
        "models": {name: {
            "model_spec": {"display_name": name, "model_id": "bpr", "mode": "pretrained"},
            "source": identity, "fit_performed": False, "variant_id": "small",
            "cohort_summaries": [{
                "cohort_id": "group1", "positive_train_min": 1, "positive_train_max_exclusive": None,
                "num_users": 1, "metrics": [{"metric_name": "AUC",
                    **{k: v for k, v in score.items() if k != "defined_user_fingerprint"}}],
            }],
            "artifact_checksums": {"weights.npz": "a"*64, "model_info.json": "b"*64},
            "coverage": {"num_evaluated_users": 1, "num_skipped_users": 0, "score_metrics": {"AUC": score}},
        }},
    }
    header = "model_name,split_name,"
    value = ',no_defined_users,0,1,"{""no_negative"":1}"' if undefined else '0.0,ok,1,0,{}'
    per_user = ",undefined,no_negative,1,0" if undefined else "0,ok,,1,2"
    files = {
        "run_config": json.dumps(cfg),
        "summary": header + "status,num_evaluated_users,num_skipped_users,Recall@5\nBPR small,test,ok,1,0,0.5",
        "per_user": header + "user_id,Recall@5\nBPR small,test,0,0.5",
        "skipped_users": header + "user_id,reason\n",
        "score_per_user": header + "user_id,metric_name,value,status,undefined_reason,positive_count,negative_count\n"
                          + "BPR small,test,0,AUC," + per_user,
        "score_summary": header + "metric_name,value,status,num_defined_users,num_undefined_users,undefined_reasons,"
                         + "cohort_fingerprint,defined_user_fingerprint\nBPR small,test,AUC," + value + f",{cohort},{defined}",
        "cohorts": header + "cohort_id,metric_name,value,status,num_defined_users,num_undefined_users,"
                   + "undefined_reasons,num_users,positive_train_min,positive_train_max_exclusive\n"
                   + "BPR small,test,group1,AUC," + value + ",1,1,",
    }
    manifest = {"status": "completed", "schema_version": SCHEMA, "run_id": folder.name,
                "created_at_utc": cfg["created_at_utc"], "files": {}}
    for key, filename in PAYLOADS.items():
        data = files[key].encode()
        (folder / filename).write_bytes(data)
        manifest["files"][key] = {"path": filename, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (folder / "result_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return identity


@pytest.mark.parametrize("undefined", [True, False])
def test_v2_roundtrip_scope_and_checkpoint_are_separate(tmp_path, undefined):
    folder = tmp_path / "valid"
    identity = publish(folder, undefined=undefined)
    reader = BenchmarkReportReader(tmp_path)
    assert [r.run_id for r in reader.list_runs()] == ["valid"]
    view = reader.load_run("valid")
    assert isinstance(view, BenchmarkRunView)
    assert view.info.comparison_key == view.run_config["comparison_key"] and view.metric_definitions[0].k is None
    assert view.cohort_rows[0]["num_defined_users"] == int(not undefined)
    assert view.score_rows[0]["value"] == (None if undefined else 0.)
    result = audit_report(folder / "summary.csv", [], {"bpr": identity})
    assert result["models"][0]["status"] == "matched"
    assert result["models"][0]["variant_id"] == "small"
    assert audit_view(view, {})["models"][0]["status"] == "unknown"
    assert audit_view(view, {"bpr": {"weights_sha256": "changed"}})["models"][0]["status"] == "mismatch"


@pytest.mark.parametrize("filename", [*PAYLOADS.values(), "result_manifest.json"])
def test_tampered_payload_or_missing_manifest_cannot_fall_back_to_legacy(tmp_path, filename):
    folder = tmp_path / "run"
    publish(folder)
    reader = BenchmarkReportReader(tmp_path)
    assert reader.list_runs()
    path = folder / filename
    if filename == "result_manifest.json":
        path.unlink()
    else:
        data = path.read_bytes()
        path.write_bytes(b"!" + data[1:])
    with pytest.raises(DataValidationError):
        reader.load_run("run")
    assert not reader.list_runs() and "run" in reader.errors


def test_run_discovery_legacy_incomplete_and_unknown_id(tmp_path):
    publish(tmp_path / "verified")
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "summary.csv").write_text("model_name,split_name,Recall@5\nBPR,test,0.5", encoding="utf8")
    publish(tmp_path / "incomplete")
    manifest = tmp_path / "incomplete" / "result_manifest.json"
    data = json.loads(manifest.read_text(encoding="utf8"))
    data["status"] = "partial"
    manifest.write_text(json.dumps(data), encoding="utf8")
    reader = BenchmarkReportReader(tmp_path)
    assert [r.run_id for r in reader.list_runs()] == ["verified", "legacy"]
    assert reader.load_run("legacy").info.recomputed is None
    assert not reader.load_run("legacy").score_rows
    for run_id in ("..", "../verified", str(tmp_path / "verified"), "missing"):
        with pytest.raises(InvalidParameterError):
            reader.load_run(run_id)


def test_streaming_sha256_on_python_without_file_digest(monkeypatch, tmp_path):
    monkeypatch.delattr(hashlib, "file_digest", raising=False)
    data = b"block" * 500000
    path = tmp_path / "data"
    path.write_bytes(data)
    assert file_digest(path) == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize(("key", "old", "new"), [
    ("run_config", "train_validation", "train_only"),
    ("score_per_user", "test,0,AUC", "test,1,AUC"),
    ("score_per_user", "ok,,1,2", "ok,,1,0"),
    ("cohorts", "0.0,ok,1,0,{}", '0.0,ok,1,0,"{""no_negative"":1}"'),
])
def test_rehashed_but_contradictory_report_is_rejected(tmp_path, key, old, new):
    folder = tmp_path / "invalid"
    publish(folder)
    path = folder / PAYLOADS[key]
    data = path.read_bytes()
    assert old.encode() in data
    path.write_bytes(data.replace(old.encode(), new.encode()))
    manifest_path = folder / "result_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    manifest["files"][key].update(sha256=file_digest(path), size_bytes=path.stat().st_size)
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")
    with pytest.raises(DataValidationError):
        BenchmarkReportReader(tmp_path).load_run(folder.name)


@pytest.mark.parametrize(("key", "old", "new"), [
    ("score_per_user", "AUC,0,ok", "AUC,1,ok"),
    ("cohorts", "group1,AUC", "group1,InventedMetric"),
    ("cohorts", "0.0,ok,1,0,{}", "1.0,ok,1,0,{}"),
    ("per_user", "test,0,0.5", "test,99,0.5"),
    ("summary", "1,0,0.5", "1,0,5.0"),
])
def test_rehashed_payload_must_agree_with_metric_and_user_data(tmp_path, key, old, new):
    folder = tmp_path / "contradictory"
    publish(folder)
    path = folder / PAYLOADS[key]
    data = path.read_bytes()
    assert old.encode() in data
    path.write_bytes(data.replace(old.encode(), new.encode()))
    manifest_path = folder / "result_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    manifest["files"][key].update(sha256=file_digest(path), size_bytes=path.stat().st_size)
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")
    reader = BenchmarkReportReader(tmp_path)
    with pytest.raises(DataValidationError):
        reader.load_run(folder.name)
    assert not reader.list_runs()


def test_custom_ranking_metric_uses_definition_instead_of_name_format(tmp_path):
    folder = tmp_path / "custom_metric"
    publish(folder)
    config_path = folder / PAYLOADS["run_config"]
    cfg = json.loads(config_path.read_text(encoding="utf8"))
    cfg["metric_definitions"][1]["name"] = "CustomQuality"
    context = {key: cfg[key] for key in (
        "candidate_context_fingerprint", "cohort_fingerprint", "protocol", "history_policy", "metric_definitions",
    )}
    cfg["comparison_key"] = canonical_sha256(context)
    config_path.write_text(json.dumps(cfg), encoding="utf8")
    for key in ("summary", "per_user"):
        path = folder / PAYLOADS[key]
        path.write_text(path.read_text(encoding="utf8").replace("Recall@5", "CustomQuality"), encoding="utf8")
    manifest_path = folder / "result_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    for key in ("run_config", "summary", "per_user"):
        path = folder / PAYLOADS[key]
        manifest["files"][key].update(sha256=file_digest(path), size_bytes=path.stat().st_size)
    manifest_path.write_text(json.dumps(manifest), encoding="utf8")
    view = BenchmarkReportReader(tmp_path).load_run(folder.name)
    assert view.ranking_rows[0]["CustomQuality"] == 0.5


def test_ui_discovers_both_default_output_directories(tmp_path, monkeypatch):
    from src.ui.views import benchmark_view
    monkeypatch.delenv("RECSYS_BENCHMARK_SUMMARY", raising=False)
    monkeypatch.setattr(benchmark_view, "__file__", str(tmp_path / "src/ui/views/benchmark_view.py"))
    legacy = tmp_path / "results/benchmark/old"
    legacy.mkdir(parents=True)
    (legacy / "summary.csv").write_text("model_name,split_name,Recall@5\nBPR,test,0.5", encoding="utf8")
    extended = tmp_path / "results/benchmark_extended"
    extended.mkdir()
    publish(extended / "new")
    reader = benchmark_view._report_reader()
    assert [info.run_id for info in reader.list_runs()] == ["new", "old"]
    assert reader.summary_path("old") == legacy / "summary.csv"
    assert reader.load_run("new").info.status == "completed"
    publish(legacy.parent / "new")
    assert [info.run_id for info in reader.list_runs()] == ["old"]
    assert "new" in reader.errors
