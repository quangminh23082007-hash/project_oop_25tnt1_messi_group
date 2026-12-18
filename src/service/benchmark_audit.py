"""Link offline reports to the installed bundle bytes, without running evaluation."""
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path

from src.contracts.exceptions import DataValidationError
from src.service.benchmark_reader import MANIFEST, SCHEMA, file_digest, read_run


def _signature(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=8)
def _bundle_identity(folder, signature):
    info_path, weights_path = folder / "model_info.json", folder / "weights.npz"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    identity = {
        "weights_sha256": file_digest(weights_path),
        "model_info_sha256": file_digest(info_path),
        "data_fingerprint": info["data_fingerprint"],
    }
    if signature != (_signature(info_path), _signature(weights_path)):
        raise ValueError("Bundle changed during benchmark verification.")
    if info.get("weights_sha256") != identity["weights_sha256"]:
        raise ValueError("Bundle weight checksum differs from model metadata.")
    return identity


def bundle_identity(folder):
    folder = Path(folder).resolve()
    signature = (_signature(folder / "model_info.json"), _signature(folder / "weights.npz"))
    return dict(_bundle_identity(folder, signature))


def _checkpoint(source, current):
    fields = ("weights_sha256", "model_info_sha256", "data_fingerprint")
    if any(source.get(k) and current.get(k) and source[k] != current[k] for k in fields):
        return "mismatch"
    if all(source.get(k) and source[k] == current.get(k) for k in fields):
        return "matched"
    return "unknown"


def audit_view(view, installed):
    """Separate validity of an offline run from identity of today's installed models."""
    info = view.info
    metadata = view.run_config
    if info.schema_version != SCHEMA:
        raise DataValidationError("Expected a verified Phase 2 report.")
    entries = []
    for name in info.model_names:
        model = metadata["models"][name]
        spec = model["model_spec"]
        source = model.get("source", {})
        checksums = model.get("artifact_checksums", {})
        if not isinstance(source, Mapping) or not isinstance(checksums, Mapping):
            raise DataValidationError("Invalid benchmark provenance.")
        identity = {
            "weights_sha256": checksums.get("weights.npz"),
            "model_info_sha256": checksums.get("model_info.json"),
            "data_fingerprint": source.get("data_fingerprint"),
        }
        current = installed.get(spec["model_id"].replace("-", "_"), installed.get(name, {}))
        status = "unknown"
        if spec.get("mode") == "pretrained" and model.get("fit_performed") is False:
            status = _checkpoint(identity, current)
            if any(v and source.get(k) and source[k] != v for k, v in identity.items()):
                status = "mismatch"
        entries.append({
            "model": name, "status": status, "model_id": spec.get("model_id"),
            "variant_id": model.get("variant_id"), "fit_performed": model.get("fit_performed"),
            "reported_weights": identity["weights_sha256"], "installed_weights": current.get("weights_sha256"),
            "data_fingerprint": identity["data_fingerprint"], "coverage": model["coverage"],
        })
    counts = {r["num_evaluated_users"] for r in view.ranking_rows}
    common = bool(info.recomputed and info.comparison_key and len(counts) == 1 and len(entries) >= 2
                  and metadata.get("history_policy") and metadata.get("candidate_policy")
                  and metadata.get("cohort_fingerprint") and metadata.get("candidate_context_fingerprint")
                  and all(r["status"] == "ok" and r["num_evaluated_users"] > 0 for r in view.ranking_rows))
    return {
        "run_id": info.run_id, "schema_version": SCHEMA, "summary_integrity": "matched",
        "manifest_integrity": "matched", "created_at_utc": info.created_at_utc, "split": info.split_name,
        "history": metadata.get("history_policy"), "candidate_policy": metadata.get("candidate_policy"),
        "ks": metadata.get("ks"), "cohort_sha256": metadata.get("cohort_fingerprint"),
        "selected_users": metadata.get("selected_user_count"), "comparison_key": info.comparison_key,
        "evaluated_users": next(iter(counts)) if len(counts) == 1 else None,
        "skipped_users": view.ranking_rows[0]["num_skipped_users"] if common else None,
        "models": entries, "recomputed": info.recomputed, "common_context": common,
        "comparable": common and sum(m["status"] == "matched" for m in entries) >= 2,
    }


def audit_report(summary_path, rows, installed):
    """Missing evidence is unknown, never a successful model match."""
    path = Path(summary_path)
    report = {"run_id": path.parent.name, "source": str(path), "models": [], "comparable": False}
    if any(path.with_name(f).exists() for f in (MANIFEST, "score_summary.csv", "score_per_user.csv", "cohorts.csv")):
        return audit_view(read_run(path.parent), installed)
    try:
        metadata = json.loads(path.with_name("run_config.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("run_config must be an object")
    except (OSError, ValueError) as exc:
        report["reason"] = f"Missing or invalid run_config.json: {exc}"
        return report
    if isinstance(metadata.get("models"), dict) or str(metadata.get("schema_version", "")).startswith("evaluation_report/"):
        raise DataValidationError("Missing Phase 2 result manifest.")
    evaluation = metadata.get("evaluation", {})
    if not isinstance(evaluation, dict):
        evaluation = {}
    report.update({
        "created_at_utc": metadata.get("created_at_utc"),
        "split": evaluation.get("split", metadata.get("effective_split")),
        "evaluated_users": evaluation.get("evaluated_user_count"),
        "selected_users": evaluation.get("selected_user_count"),
        "skipped_users": evaluation.get("skipped_user_count"),
        "history": evaluation.get("history", metadata.get("effective_history")),
        "cohort_sha256": evaluation.get("cohort_sha256"),
        "candidate_policy": evaluation.get("candidate_policy"),
        "ks": evaluation.get("ks"),
        "aggregation": evaluation.get("aggregation"),
    })
    artifacts = metadata.get("artifacts", {})
    expected_digest = artifacts.get("summary_sha256") if isinstance(artifacts, dict) else None
    integrity = bool(expected_digest and expected_digest == file_digest(path))
    report["summary_integrity"] = "matched" if integrity else ("mismatch" if expected_digest else "unknown")
    models = metadata.get("models", [])
    models = models if isinstance(models, list) else []
    candidates = {}
    for model in models:
        if isinstance(model, dict) and isinstance(model.get("name"), str):
            candidates.setdefault(model["name"], []).append(model)
    for row in rows:
        name = str(row.get("model_name", row.get("model", "")))
        entries = candidates.get(name, [])
        source = entries[0].get("source", {}) if len(entries) == 1 else {}
        source = source if isinstance(source, dict) else {}
        current = installed.get(name, {})
        status = _checkpoint(source, current)
        report["models"].append({
            "model": name, "status": status,
            "reported_weights": source.get("weights_sha256"),
            "installed_weights": current.get("weights_sha256"),
            "data_fingerprint": source.get("data_fingerprint"),
        })
    matching_rows = [row for row, model in zip(rows, report["models"]) if model["status"] == "matched"]
    report["comparable"] = bool(
        integrity and metadata.get("recomputed_metrics") is True
        and report["created_at_utc"] and report["cohort_sha256"]
        and report["candidate_policy"] and report["history"] and report["ks"]
        and report["aggregation"] and matching_rows
        and type(report["evaluated_users"]) is int and report["evaluated_users"] > 0
        and report["split"] in ("test", "validation")
        and len({row.get("model_name") for row in matching_rows}) == len(matching_rows)
        and all(row.get("status") == "ok" and row.get("split_name") == report["split"]
                and row.get("num_evaluated_users") == report["evaluated_users"]
                for row in matching_rows)
    )
    report["reason"] = (
        "Verified current checkpoints and a common evaluation context."
        if report["comparable"] else
        "Historical report: checkpoint, summary integrity or evaluation context is not fully verified."
    )
    return report
