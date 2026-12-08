"""Link offline reports to the installed bundle bytes, without running evaluation."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


def file_digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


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


def audit_report(summary_path, rows, installed):
    """Missing evidence is unknown, never a successful model match."""
    path = Path(summary_path)
    report = {"run_id": path.parent.name, "source": str(path), "models": [], "comparable": False}
    try:
        metadata = json.loads(path.with_name("run_config.json").read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise ValueError("run_config must be an object")
    except (OSError, ValueError) as exc:
        report["reason"] = f"Missing or invalid run_config.json: {exc}"
        return report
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
        fields = ("weights_sha256", "model_info_sha256", "data_fingerprint")
        status = "unknown"
        if any(source.get(key) and current.get(key) and source[key] != current[key] for key in fields):
            status = "mismatch"
        elif all(source.get(key) and current.get(key) == source[key] for key in fields):
            status = "matched"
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
