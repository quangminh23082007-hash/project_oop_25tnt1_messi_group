import hashlib
import json

from src.service.benchmark_audit import audit_report, bundle_identity


def report_fixture(tmp_path):
    summary = tmp_path / "summary.csv"
    summary.write_text("model_name,split_name\nBPR,test\n", encoding="utf-8")
    identity = {"weights_sha256": "weights", "model_info_sha256": "info", "data_fingerprint": "data"}
    metadata = {
        "created_at_utc": "2026-12-08T00:00:00+00:00", "recomputed_metrics": True,
        "artifacts": {"summary_sha256": hashlib.sha256(summary.read_bytes()).hexdigest()},
        "evaluation": {"split": "test", "evaluated_user_count": 100, "cohort_sha256": "cohort",
                       "candidate_policy": "full catalog", "history": "validation_seen", "ks": [5],
                       "aggregation": "macro"},
        "models": [{"name": "BPR", "source": identity.copy()}],
    }
    rows = [{"model_name": "BPR", "split_name": "test", "status": "ok", "num_evaluated_users": 100}]
    (tmp_path / "run_config.json").write_text(json.dumps(metadata), encoding="utf-8")
    return summary, rows, metadata, {"BPR": identity}


def test_verified_report_and_changed_weights(tmp_path):
    summary, rows, metadata, installed = report_fixture(tmp_path)
    audit = audit_report(summary, rows, installed)
    assert audit["comparable"] and audit["models"][0]["status"] == "matched"
    installed["BPR"]["weights_sha256"] = "different-checkpoint"
    audit = audit_report(summary, rows, installed)
    assert not audit["comparable"]
    assert audit["models"][0]["status"] == "mismatch"


def test_missing_identity_context_or_integrity_never_verifies(tmp_path):
    summary, rows, metadata, installed = report_fixture(tmp_path)
    assert not audit_report(summary, rows, {})["comparable"]
    assert audit_report(summary, rows, {})["models"][0]["status"] == "unknown"
    metadata["evaluation"].pop("cohort_sha256")
    (tmp_path / "run_config.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert not audit_report(summary, rows, installed)["comparable"]
    summary.write_text("tampered summary", encoding="utf-8")
    assert audit_report(summary, rows, installed)["summary_integrity"] == "mismatch"
    (tmp_path / "run_config.json").unlink()
    assert not audit_report(summary, rows, installed)["comparable"]


def test_old_report_has_context_but_no_verified_integrity(tmp_path):
    summary, rows, metadata, installed = report_fixture(tmp_path)
    metadata.pop("artifacts")
    (tmp_path / "run_config.json").write_text(json.dumps(metadata), encoding="utf-8")
    audit = audit_report(summary, rows, installed)
    assert audit["models"][0]["status"] == "matched"
    assert audit["summary_integrity"] == "unknown" and not audit["comparable"]
    assert audit["evaluated_users"] == 100 and audit["split"] == "test"


def test_identity_hashes_actual_bytes_and_rejects_changed_weights(tmp_path):
    import pytest
    weights = tmp_path / "weights.npz"
    weights.write_bytes(b"original")
    info = {"data_fingerprint": "dataset", "weights_sha256": hashlib.sha256(b"original").hexdigest()}
    (tmp_path / "model_info.json").write_text(json.dumps(info), encoding="utf-8")
    assert bundle_identity(tmp_path)["weights_sha256"] == info["weights_sha256"]
    weights.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="checksum"):
        bundle_identity(tmp_path)
