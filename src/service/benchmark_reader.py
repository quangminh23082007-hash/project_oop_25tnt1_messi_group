"""Read completed Phase 2 runs and clearly labelled historical ranking exports."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from src.contracts.exceptions import DataValidationError, InvalidParameterError
from src.contracts.extensions import (
    BenchmarkRunInfo, BenchmarkRunView, CohortSummary, MetricDefinition, MetricSummary,
    ScoreMetricValue, canonical_sha256,
)

SCHEMA = "evaluation_report/2.0"
PAYLOADS = {
    "summary": "summary.csv", "per_user": "per_user.csv", "skipped_users": "skipped_users.csv",
    "run_config": "run_config.json", "score_summary": "score_summary.csv",
    "score_per_user": "score_per_user.csv", "cohorts": "cohorts.csv",
}
MANIFEST = "result_manifest.json"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require(condition, message):
    if not condition:
        raise DataValidationError(message)


def _unique(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "Duplicate JSON key.")
    return result


def _json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    _require(isinstance(value, dict), f"Expected object in {path.name}.")
    return value


def _verify(folder, manifest):
    _require(manifest.get("schema_version") == SCHEMA and manifest.get("status") == "completed"
             and manifest.get("run_id") == folder.name, "Invalid or incomplete result manifest.")
    files = manifest["files"]
    _require(isinstance(files, dict) and files.keys() == PAYLOADS.keys(),
             "Manifest must bind all seven payloads.")
    for key, filename in PAYLOADS.items():
        path = folder / filename
        record = files[key]
        _require(record["path"] == filename and path.is_file() and not path.is_symlink()
                 and type(record["size_bytes"]) is int and record["size_bytes"] == path.stat().st_size
                 and record["sha256"] == file_digest(path), f"Invalid payload or checksum for {filename}.")


_COUNTS = {"num_evaluated_users", "num_skipped_users", "num_defined_users", "num_undefined_users",
           "num_users", "positive_train_min", "positive_train_max_exclusive",
           "user_id", "positive_count", "negative_count"}


def _rows(path, metrics=()):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames
        _require(header and len(header) == len(set(header)), f"Invalid header in {path.name}.")
        for row in reader:
            _require(None not in row and None not in row.values(), f"Malformed row in {path.name}.")
            for key, value in row.items():
                if key in _COUNTS:
                    row[key] = int(value) if value else None
                    _require(row[key] is None or row[key] >= 0, f"Negative {key}.")
                elif key in {"value", "evaluate_seconds", "fit_seconds"} or key in metrics or "@" in key:
                    row[key] = float(value) if value else None
                    _require(row[key] is None or math.isfinite(row[key]), f"Non-finite {key}.")
                elif key == "undefined_reasons":
                    row[key] = json.loads(value, object_pairs_hook=_unique)
            yield row


def _mean_matches(value, total, count):
    return (value is None if count == 0 else
            isinstance(value, (int, float)) and math.isclose(value, total / count, rel_tol=1e-9, abs_tol=1e-12))


def _check_rankings(folder, config, rankings, definitions):
    metrics = {d.name for d in definitions if d.family == "ranking"}
    _require(metrics and all(
        (not row["num_evaluated_users"] or metrics <= row.keys())
        and {key for key in row if "@" in key} <= metrics for row in rankings),
        "Ranking columns differ from the metric definitions.")
    evaluated, skipped = defaultdict(set), defaultdict(set)
    totals, reasons = defaultdict(float), defaultdict(Counter)
    for row in _rows(folder / "per_user.csv", metrics):
        name, uid = row["model_name"], row["user_id"]
        _require(name in config["models"] and row["split_name"] == config["split"]
                 and type(uid) is int and uid not in evaluated[name], "Invalid or duplicate ranking user.")
        evaluated[name].add(uid)
        for metric in metrics:
            value = row[metric]
            _require(value is not None and 0 <= value <= 1, "Invalid per-user ranking value.")
            totals[name, metric] += value
    for row in _rows(folder / "skipped_users.csv"):
        name, uid = row["model_name"], row["user_id"]
        _require(name in config["models"] and row["split_name"] == config["split"]
                 and type(uid) is int and uid not in skipped[name] and uid not in evaluated[name]
                 and row["reason"].strip(), "Invalid or duplicate skipped user.")
        skipped[name].add(uid)
        reasons[name][row["reason"]] += 1
    for row in rankings:
        name = row["model_name"]
        count = len(evaluated[name])
        _require(row["num_evaluated_users"] == count and row["num_skipped_users"] == len(skipped[name])
                 and row["status"] == ("ok" if count else "no_eligible_users")
                 and canonical_sha256(sorted(evaluated[name])) == config["cohort_fingerprint"],
                 "Ranking users differ from the declared coverage or cohort.")
        if "selected_user_fingerprint" in config:
            _require(canonical_sha256(sorted(evaluated[name] | skipped[name]))
                     == config["selected_user_fingerprint"], "Selected user fingerprint mismatch.")
        if "skipped_reasons" in row:
            _require(json.loads(row["skipped_reasons"]) == dict(reasons[name]), "Skip reason counts mismatch.")
        for metric in metrics:
            _require(_mean_matches(row.get(metric), totals[name, metric], count),
                     "Ranking summary differs from per-user values.")


def _check_cohorts(config, rankings, scores, cohorts):
    expected = {}
    for name, model in config["models"].items():
        for group in model.get("cohort_summaries", ()):
            summary = CohortSummary(
                group["cohort_id"], group["positive_train_min"], group["positive_train_max_exclusive"],
                group["num_users"], tuple(MetricSummary(**metric) for metric in group["metrics"]),
            )
            for metric in summary.metrics:
                key = name, summary.cohort_id, metric.metric_name
                _require(key not in expected, "Duplicate declared cohort metric.")
                expected[key] = (summary, metric)
    found, defined, undefined = set(), defaultdict(int), defaultdict(int)
    totals, reasons = defaultdict(float), defaultdict(Counter)
    metrics = {d["name"] for d in config["metric_definitions"]}
    for row in cohorts:
        key = row["model_name"], row["cohort_id"], row["metric_name"]
        _require(key in expected and key not in found and row["metric_name"] in metrics,
                 "Unknown, missing or duplicate cohort metric.")
        found.add(key)
        group, metric = expected[key]
        _require(row["num_users"] == group.num_users
                 and row["positive_train_min"] == group.positive_train_min
                 and row["positive_train_max_exclusive"] == group.positive_train_max_exclusive
                 and all(row[k] == getattr(metric, k) for k in (
                     "value", "num_defined_users", "num_undefined_users", "undefined_reasons")),
                 "Cohort sidecar differs from the declared summary.")
        overall = row["model_name"], row["metric_name"]
        defined[overall] += metric.num_defined_users
        undefined[overall] += metric.num_undefined_users
        totals[overall] += (metric.value or 0) * metric.num_defined_users
        reasons[overall].update(metric.undefined_reasons)
    _require(found == expected.keys(), "Missing cohort rows.")
    scores = {(r["model_name"], r["metric_name"]): r for r in scores}
    rankings = {r["model_name"]: r for r in rankings}
    for key, count in defined.items():
        name, metric = key
        total = config["models"][name]["coverage"]["num_evaluated_users"]
        score = scores.get(key)
        value = score["value"] if score else rankings[name].get(metric)
        _require(count + undefined[key] == total and _mean_matches(value, totals[key], count),
                 "Cohort aggregate differs from the run summary.")
        if score:
            _require(count == score["num_defined_users"]
                     and dict(reasons[key]) == score["undefined_reasons"], "Cohort score coverage mismatch.")
        else:
            _require(undefined[key] == 0, "Ranking cohort cannot have undefined users.")


def _check_scores(folder, config, scores, cohorts):
    models = config["models"]
    split = config["split"]
    expected = {(name, metric) for name, model in models.items()
                for metric in model["coverage"]["score_metrics"]}
    # Only user IDs are needed to verify the writer's cohort and defined-user hashes.
    users = defaultdict(set)
    defined_users = defaultdict(list)
    totals = defaultdict(float)
    reasons = defaultdict(Counter)
    for row in _rows(folder / "score_per_user.csv"):
        key = row["model_name"], row["metric_name"]
        _require(key in expected and row["split_name"] == split, "Unexpected score row.")
        score = ScoreMetricValue(row["user_id"], row["metric_name"], row["value"],
                                 row["undefined_reason"] or None, row["positive_count"], row["negative_count"])
        _require(score.user_id not in users[key], "Duplicate score for the same user and metric.")
        users[key].add(score.user_id)
        _require(row["status"] == ("ok" if score.value is not None else "undefined"), "Invalid score status.")
        if score.value is not None:
            defined_users[key].append(score.user_id)
            totals[key] += score.value
        else:
            reasons[key][score.undefined_reason] += 1

    found = set()
    groups = set()
    for row in (*scores, *cohorts):
        name, metric = row["model_name"], row["metric_name"]
        key = (name, metric)
        _require(name in models and row["split_name"] == split, "Invalid model or split in sidecar.")
        defined, undefined = row["num_defined_users"], row["num_undefined_users"]
        MetricSummary(metric, row["value"], defined, undefined, row["undefined_reasons"])
        _require(row["status"] == ("ok" if defined else "no_defined_users"), "Invalid metric status.")
        if "cohort_id" in row:
            group = name, metric, row["cohort_id"]
            _require(row["cohort_id"] and group not in groups and defined + undefined == row["num_users"],
                     "Duplicate cohort or inconsistent coverage.")
            groups.add(group)
            continue
        _require(key in expected and key not in found, "Unexpected or repeated score summary.")
        found.add(key)
        coverage = models[name]["coverage"]
        summary = coverage["score_metrics"][metric]
        _require(defined == len(defined_users[key]) and undefined == sum(reasons[key].values())
                 and _mean_matches(row["value"], totals[key], defined)
                 and canonical_sha256(sorted(users[key])) == config["cohort_fingerprint"]
                 and canonical_sha256(sorted(defined_users[key])) == row["defined_user_fingerprint"]
                 and row["undefined_reasons"] == dict(reasons[key])
                 and row["cohort_fingerprint"] == config["cohort_fingerprint"]
                 and defined + undefined == coverage["num_evaluated_users"]
                 and all(row[k] == summary[k] for k in (
                     "value", "num_defined_users", "num_undefined_users",
                     "undefined_reasons", "defined_user_fingerprint")),
                 "Score coverage differs from the declared evaluation context.")
    _require(found == expected, "Missing score summaries.")


def _read(folder):
    for name in (*PAYLOADS.values(), MANIFEST):
        _require(not (folder / name).is_symlink(), f"Symbolic link in report: {name}.")
    manifest_path = folder / MANIFEST
    phase2 = manifest_path.exists()
    if phase2:
        manifest = _json(manifest_path)
        _verify(folder, manifest)
    config_path = folder / "run_config.json"
    config = _json(config_path) if config_path.exists() else {}
    rank_metrics = tuple(d["name"] for d in config.get("metric_definitions", ()) if d["family"] == "ranking")
    rankings = tuple(_rows(folder / "summary.csv", rank_metrics))
    _require(rankings, "Empty ranking summary.")
    names = tuple(row["model_name"] for row in rankings)
    split = rankings[0]["split_name"]
    _require(all(row["split_name"] == split for row in rankings), "Inconsistent ranking splits.")
    if not phase2:
        _require(not str(config.get("schema_version", "")).startswith("evaluation_report/")
                 and not isinstance(config.get("models"), dict)
                 and not any((folder / f).exists() for f in ("cohorts.csv", "score_summary.csv", "score_per_user.csv")),
                 "Missing result_manifest.json for extended report.")
        info = BenchmarkRunInfo(folder.name, "legacy", "legacy", split, names,
                                config.get("created_at_utc"), None, config.get("recomputed_metrics"))
        return BenchmarkRunView(info, (), rankings, (), (), config)

    models = config["models"]
    _require(config["schema_version"] == SCHEMA and config["run_id"] == folder.name
             and config["split"] == split and config["created_at_utc"] == manifest["created_at_utc"]
             and isinstance(models, dict) and set(models) == set(names), "Inconsistent run identity.")
    # Use the same context as evaluation.reporting._report_context. File digests
    # alone cannot detect a writer that combined two inconsistent contexts.
    context = {key: config[key] for key in ("candidate_context_fingerprint", "cohort_fingerprint",
                                           "protocol", "history_policy", "metric_definitions")}
    _require(config["comparison_key"] == canonical_sha256(context), "Inconsistent comparison key.")
    variants = config.get("variant_models")
    if variants is not None:
        _require(isinstance(variants, dict) and len(variants) == len(names)
                 and set(variants.values()) == set(names)
                 and all(models[name].get("variant_id") == key for key, name in variants.items()),
                 "Inconsistent variant mapping.")
    definitions = tuple(MetricDefinition(**entry) for entry in config["metric_definitions"])
    score_metrics = {d.name for d in definitions if d.family == "score"}
    for row in rankings:
        model = models[row["model_name"]]
        _require(isinstance(model["model_spec"]["model_id"], str)
                 and model["model_spec"]["display_name"] == row["model_name"]
                 and set(model["coverage"]["score_metrics"]) == score_metrics
                 and all(row[k] == model["coverage"][k] for k in ("num_evaluated_users", "num_skipped_users")),
                 "Ranking coverage or model identity mismatch.")
    scores = tuple(_rows(folder / "score_summary.csv"))
    cohorts = tuple(_rows(folder / "cohorts.csv"))
    _check_rankings(folder, config, rankings, definitions)
    _check_scores(folder, config, scores, cohorts)
    _check_cohorts(config, rankings, scores, cohorts)
    info = BenchmarkRunInfo(folder.name, SCHEMA, "completed", split, names, config["created_at_utc"],
                            config["comparison_key"], config["recomputed"])
    return BenchmarkRunView(info, definitions, rankings, scores, cohorts, config)


def _signature(folder):
    result = []
    for filename in (*PAYLOADS.values(), MANIFEST):
        path = folder / filename
        try:
            stat = path.lstat()
            result.append((stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except FileNotFoundError:
            result.append(None)
    return tuple(result)


def read_run(folder: Path) -> BenchmarkRunView:
    """Read a trusted directory supplied by the application, never a UI path."""
    try:
        before = _signature(folder)
        view = _read(folder)
        _require(before == _signature(folder), "Report changed during verification.")
        return view
    except DataValidationError:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, csv.Error) as exc:
        raise DataValidationError(f"Invalid report {folder.name}: {exc}") from exc


class BenchmarkReportReader:
    """Discover only direct children of a fixed root, or the root itself for a single run."""

    def __init__(self, root, *, include_benchmark_directories=False):
        self.root = Path(root).resolve()
        self.include_benchmark_directories = include_benchmark_directories
        self.errors = {}
        self._runs = {}

    @staticmethod
    def _children(root):
        return {p.name: p for p in root.iterdir()
                   if not p.name.startswith(".") and p.is_dir() and not p.is_symlink()
                   and p.resolve().parent == root
                   and ((p / "summary.csv").is_file() or (p / MANIFEST).is_file())}

    def _folders(self):
        if not self.root.is_dir():
            return {}
        folders = self._children(self.root)
        if (self.root / "summary.csv").is_file():
            folders[self.root.name] = self.root
        if self.include_benchmark_directories:
            duplicates = set()
            for name in ("benchmark", "benchmark_extended"):
                subdir = self.root / name
                if subdir.is_dir() and not subdir.is_symlink() and subdir.resolve().parent == self.root:
                    for run_id, path in self._children(subdir).items():
                        if run_id in folders:
                            duplicates.add(run_id)
                        folders[run_id] = path
            for run_id in duplicates:
                del folders[run_id]
                self.errors[run_id] = "Ambiguous run ID across benchmark directories."
        return folders

    def summary_path(self, run_id):
        folders = self._folders()
        if not isinstance(run_id, str) or run_id not in folders:
            raise InvalidParameterError("Unknown benchmark run ID.")
        return folders[run_id] / "summary.csv"

    def list_runs(self) -> tuple[BenchmarkRunInfo, ...]:
        self.errors.clear()
        self._runs.clear()
        for name, folder in self._folders().items():
            try:
                self._runs[name] = (folder, _signature(folder), read_run(folder))
            except (DataValidationError, OSError) as exc:
                self.errors[name] = str(exc)
        return tuple(sorted((view.info for _, _, view in self._runs.values()),
                            key=lambda i: (i.status == "completed", i.created_at_utc or "", i.run_id),
                            reverse=True))

    def load_run(self, run_id: str) -> BenchmarkRunView:
        folder = self.summary_path(run_id).parent
        cached = self._runs.get(run_id)
        if cached and cached[:2] == (folder, _signature(folder)):
            return cached[2]
        return read_run(folder)
