"""Export EvaluationReport envelopes without changing the legacy CSV schema.

Place this file at src/evaluation/reporting.py. The public API writes a NEW run
directory: seven payloads, then a completed manifest, then an exclusive rename.
It does not train models or verify model/dataset files; their already verified
identities and resolved model settings must be supplied by the benchmark runner.

Required run_config inputs:
  producer_revision: full Git revision (40 or 64 lowercase hex characters)
  data_identity: profile 'native_bundle' with bundle/mapping/train fingerprints,
      or profile 'legacy_prepared' with data_fingerprint/prepared_checksums
  selection: {max_users: int >= 0, user_selection_seed: int >= 0}
  models: mapping keyed by ranking_result.model_name. Each value contains
      model_spec (shared ModelSpec fields), resolved_config, capabilities,
      artifact_checksums, fit_performed and fit_seconds (None when not fitted).

Model capabilities use the shared ModelCapabilities fields: can_fit,
can_score_items, can_rank_items, can_score_global, requires_item_features.
Pretrained models require at least one verified artifact checksum. Paths used
as checksum keys are relative artifact names, never absolute machine paths.
Additional JSON fields, including variant/feature/graph provenance, are retained.
The exporter derives coverage, definitions, policy and per-user cohort counts
from the reports; conflicting caller-supplied derived values are rejected.
"""
from __future__ import annotations

import csv
import ctypes
from dataclasses import replace
from datetime import datetime, timezone
import errno
from hashlib import sha256
from importlib import metadata as package_metadata
import json
from math import isfinite
from numbers import Integral, Real
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence, Set

from src.contracts.exceptions import DataValidationError, InvalidParameterError
from src.contracts.extensions import (
    EvaluationReport, ModelCapabilities, ModelSpec, canonical_sha256, to_jsonable,
)

from .protocol import EvaluationProtocol
from .result import save_results, summarize_result


__all__ = ['save_evaluation_reports']

_SCHEMA = 'evaluation_report/2.0'
_PAYLOADS = {
    'summary': 'summary.csv',
    'per_user': 'per_user.csv',
    'skipped_users': 'skipped_users.csv',
    'run_config': 'run_config.json',
    'score_summary': 'score_summary.csv',
    'score_per_user': 'score_per_user.csv',
    'cohorts': 'cohorts.csv',
}
_SCORE_SUMMARY_COLUMNS = (
    'model_name', 'split_name', 'metric_name', 'value', 'status',
    'num_defined_users', 'num_undefined_users', 'undefined_reasons',
    'cohort_fingerprint', 'defined_user_fingerprint',
)
_SCORE_USER_COLUMNS = (
    'model_name', 'split_name', 'user_id', 'metric_name', 'value', 'status',
    'undefined_reason', 'positive_count', 'negative_count',
)
_COHORT_COLUMNS = (
    'model_name', 'split_name', 'cohort_id', 'positive_train_min',
    'positive_train_max_exclusive', 'metric_name', 'value', 'status',
    'num_users', 'num_defined_users', 'num_undefined_users', 'undefined_reasons',
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataValidationError(message)


def _text(value, label):
    _require(isinstance(value, str) and bool(value.strip()), f'{label} must be nonblank text.')
    return value


def _digest(value, label):
    _require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
             f'{label} must be a lowercase SHA256 digest.')
    return value


def _count(value, label):
    _require(not isinstance(value, bool) and isinstance(value, Integral) and value >= 0,
             f'{label} must be a nonnegative integer excluding bool.')
    return int(value)


def _duration(value, label):
    _require(not isinstance(value, bool) and isinstance(value, Real), f'{label} must be a duration.')
    number = float(value)
    _require(isfinite(number) and number >= 0, f'{label} must be finite and nonnegative.')
    return number


def _json(value):
    return json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False)


def _config_snapshot(value, active=None):
    """Copy JSON metadata without accepting arbitrary dataclasses/payloads."""
    active = set() if active is None else active
    if value is None or isinstance(value, str) or type(value) is bool:
        return value
    if isinstance(value, Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, Real) and not isinstance(value, bool):
        number = float(value)
        _require(isfinite(number), 'run_config numbers must be finite.')
        return number
    _require(id(value) not in active, 'run_config must not contain cycles.')
    if isinstance(value, Mapping):
        _require(all(isinstance(key, str) for key in value), 'run_config JSON keys must be strings.')
        active.add(id(value))
        try:
            return {key: _config_snapshot(entry, active) for key, entry in value.items()}
        finally:
            active.remove(id(value))
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        active.add(id(value))
        try:
            return [_config_snapshot(entry, active) for entry in value]
        finally:
            active.remove(id(value))
    raise DataValidationError(f'{type(value).__name__} is not run_config JSON metadata.')


def _checksum_map(values, label, *, required=False):
    _require(isinstance(values, dict), f'{label} must be a mapping of relative names to SHA256.')
    _require(not required or bool(values), f'{label} requires verified artifact checksums.')
    for name, digest in values.items():
        _text(name, f'{label} name')
        path = PurePosixPath(name)
        _require(not path.is_absolute() and path.as_posix() == name and name != '.'
                 and '\\' not in name and ':' not in name
                 and all(part not in ('', '.', '..') for part in path.parts),
                 f'{label} names must be normalized relative paths without traversal.')
        _digest(digest, f'{label}[{name}]')
    return values


def _snapshot_report(report):
    _require(type(report) is EvaluationReport, 'reports must contain shared EvaluationReport objects.')
    # Reconstruct nested DTOs instead of trusting frozen=True as validation.
    # This also snapshots the mutable legacy EvaluationResult embedded inside.
    return replace(
        report,
        metric_definitions=tuple(replace(d) for d in report.metric_definitions),
        score_values=tuple(replace(v) for v in report.score_values),
        score_summaries=tuple(replace(s) for s in report.score_summaries),
        cohort_summaries=tuple(replace(g, metrics=tuple(replace(s) for s in g.metrics))
                               for g in report.cohort_summaries),
        cohort_members=tuple(replace(m) for m in report.cohort_members),
    )


def _report_context(report):
    result, meta = report.ranking_result, to_jsonable(report.metadata)
    _require(meta.get('source_kind') == 'recomputed_benchmark' and meta.get('recomputed') is True,
             'This exporter accepts recomputed evaluations, not imported historical metrics.')
    protocol_values = meta.get('protocol')
    _require(isinstance(protocol_values, dict), 'Report metadata must declare the resolved protocol.')
    try:
        protocol = EvaluationProtocol(**protocol_values)
    except (TypeError, ValueError) as error:
        raise DataValidationError('Invalid report protocol metadata.') from error
    _require(protocol.to_dict() == protocol_values, 'Report protocol must be fully resolved.')
    cutoffs = sorted({d.k for d in report.metric_definitions if d.family == 'ranking'})
    _require(bool(cutoffs) and set(cutoffs).issubset(protocol.ks), 'Metric cutoffs disagree with protocol.')
    _require(meta.get('ranking_cutoffs') == cutoffs, 'Report ranking_cutoffs mismatch.')
    candidate_policy = ('full_train_catalog_minus_history' if protocol.exclude_seen else 'full_train_catalog')
    _require(meta.get('candidate_policy') == candidate_policy, 'Report candidate policy mismatch.')
    history = meta.get('history_policy')
    _require(history in ('train_only', 'train_validation', 'provided_context'), 'Unknown history policy.')
    _require(result.split_name != 'validation' or history != 'train_validation',
             'Validation evaluation cannot use validation history.')
    _require(meta.get('ranking_tie_policy') == 'score_desc_item_index_asc', 'Invalid ranking tie policy.')
    score_names = [d.name for d in report.metric_definitions if d.family == 'score']
    if 'AUC' in score_names:
        _require(meta.get('auc_negative_policy') == 'catalog_complement', 'AUC negative policy mismatch.')
        _require(meta.get('auc_tie_policy') == 'exact_score_equal_half_credit', 'AUC tie policy mismatch.')
    eligible = tuple(sorted(r.user_id for r in result.per_user))
    selected = tuple(sorted((*eligible, *(r.user_id for r in result.skipped_users))))
    selected_hash, cohort_hash = canonical_sha256(selected), canonical_sha256(eligible)
    _require(_count(meta.get('selected_user_count'), 'selected_user_count') == len(selected),
             'Selected user count mismatch.')
    _require(_count(meta.get('num_evaluated_users'), 'num_evaluated_users') == len(eligible),
             'Evaluated user count mismatch.')
    _require(_count(meta.get('num_skipped_users'), 'num_skipped_users') == len(result.skipped_users),
             'Skipped user count mismatch.')
    _require(meta.get('selected_user_fingerprint') == selected_hash, 'Selected user fingerprint mismatch.')
    _require(meta.get('cohort_fingerprint') == cohort_hash, 'Eligible cohort fingerprint mismatch.')
    candidate_hash = _digest(meta.get('candidate_context_fingerprint'), 'candidate_context_fingerprint')
    _text(meta.get('candidate_context_definition'), 'candidate_context_definition')
    _digest(meta.get('data_fingerprint'), 'report.data_fingerprint')
    defined_hashes = {
        name: canonical_sha256(tuple(sorted(v.user_id for v in report.score_values
                                            if v.metric_name == name and v.value is not None)))
        for name in score_names
    }
    _require(meta.get('defined_user_fingerprints') == defined_hashes, 'Defined-user fingerprints mismatch.')
    comparison = canonical_sha256({
        'candidate_context_fingerprint': candidate_hash,
        'cohort_fingerprint': cohort_hash,
        'protocol': protocol.to_dict(), 'history_policy': history,
        'metric_definitions': report.metric_definitions,
    })
    _require(meta.get('comparison_key') == comparison, 'Comparison key does not match report context.')
    boundaries = ([g.positive_train_max_exclusive for g in report.cohort_summaries[:-1]]
                  if report.cohort_summaries else None)
    _require(meta.get('cohort_boundaries') == boundaries, 'Cohort boundaries metadata mismatch.')
    members = tuple(sorted((m.user_id, m.positive_train_count) for m in report.cohort_members))
    if 'positive_train_count_fingerprint' in meta:
        expected = canonical_sha256(members) if boundaries is not None else None
        _require(meta['positive_train_count_fingerprint'] == expected, 'Positive train count fingerprint mismatch.')
    group_key = (canonical_sha256({'comparison_key': comparison, 'boundaries': boundaries,
                                 'positive_train_count_fingerprint': canonical_sha256(members)})
                 if boundaries is not None else None)
    if 'cohort_comparison_key' in meta:
        _require(meta['cohort_comparison_key'] == group_key, 'Cohort comparison key mismatch.')
    strict = (protocol.exclude_seen and protocol.empty_ground_truth_policy == 'skip'
              and protocol.cold_start_policy == 'skip'
              and history == ('train_only' if result.split_name == 'validation' else 'train_validation'))
    expected_profile = 'topk_binary/2.0' if strict else 'custom'
    _require(meta.get('protocol_profile') == expected_profile, 'Report protocol_profile mismatch.')
    return {
        'task': 'personalized_topk_binary', 'split': result.split_name,
        'protocol': protocol.to_dict(), 'protocol_profile': expected_profile,
        'ks': cutoffs, 'history_policy': history, 'candidate_policy': candidate_policy,
        'metric_definitions': to_jsonable(report.metric_definitions),
        'ranking_tie_policy': meta['ranking_tie_policy'],
        'auc_negative_policy': meta.get('auc_negative_policy'), 'auc_tie_policy': meta.get('auc_tie_policy'),
        'selected_user_count': len(selected), 'selected_user_fingerprint': selected_hash,
        'cohort_fingerprint': cohort_hash, 'candidate_context_fingerprint': candidate_hash,
        'candidate_context_definition': meta['candidate_context_definition'],
        'comparison_key': comparison, 'cohort_boundaries': boundaries,
        'cohort_comparison_key': group_key,
        'source_kind': 'recomputed_benchmark', 'recomputed': True,
    }


def _validate_identity(identity, reports):
    _require(isinstance(identity, dict), 'run_config.data_identity is required.')
    profile = identity.get('profile')
    _require(profile in ('native_bundle', 'legacy_prepared'), 'Unknown data identity profile.')
    if profile == 'native_bundle':
        _digest(identity.get('bundle_fingerprint'), 'data_identity.bundle_fingerprint')
        for key in ('mapping_fingerprint', 'train_fingerprint'):
            _text(identity.get(key), f'data_identity.{key}')
        for report in reports:
            meta = report.metadata
            if meta.get('identity_profile') == 'native_dataset_v1':
                for key in ('mapping_fingerprint', 'train_fingerprint'):
                    _require(meta.get(key) == identity[key], f'Native {key} mismatch.')
            else:
                _require(meta.get('identity_profile') == 'ranking_provider_context_v1',
                         'A native bundle requires native dataset or native bundle-provider identity.')
                _require(meta.get('data_fingerprint') == identity['bundle_fingerprint'],
                         'Native provider identity must equal its verified bundle fingerprint.')
                for key in ('mapping_fingerprint', 'train_fingerprint'):
                    if key in meta:
                        _require(meta[key] == identity[key], f'Native provider {key} mismatch.')
    else:
        _digest(identity.get('data_fingerprint'), 'data_identity.data_fingerprint')
        _checksum_map(identity.get('prepared_checksums'), 'prepared_checksums', required=True)
        for report in reports:
            _require(report.metadata.get('identity_profile') == 'ranking_provider_context_v1',
                     'A legacy prepared source requires a verified ranking-provider context.')
            _require(report.metadata.get('data_fingerprint') == identity['data_fingerprint'],
                     'Legacy prepared identity does not match report context.')
    return identity


def _resolved_models(values, reports):
    _require(isinstance(values, dict), 'run_config.models must be keyed by model display name.')
    names = {report.ranking_result.model_name for report in reports}
    _require(set(values) == names, 'Resolved model settings must match every report exactly.')
    resolved = {}
    for report in reports:
        name, result = report.ranking_result.model_name, report.ranking_result
        entry = values[name]
        _require(isinstance(entry, dict), f'Model {name} metadata must be a mapping.')
        spec_values = entry.get('model_spec')
        _require(isinstance(spec_values, dict), f'Model {name} requires model_spec.')
        try:
            spec = ModelSpec(**spec_values)
        except TypeError as error:
            raise DataValidationError(f'Model {name} model_spec is malformed.') from error
        _require(spec.display_name == name, f'ModelSpec.display_name mismatch for {name}.')
        _require(isinstance(entry.get('resolved_config'), dict), f'Model {name} requires resolved_config.')
        caps_values = entry.get('capabilities')
        _require(isinstance(caps_values, dict), f'Model {name} requires shared ModelCapabilities fields.')
        try:
            caps = ModelCapabilities(**caps_values)
        except TypeError as error:
            raise DataValidationError(f'Model {name} capabilities are malformed.') from error
        _require(caps.can_score_items or caps.can_rank_items, f'Model {name} cannot provide rankings.')
        if report.score_summaries:
            _require(caps.can_score_items, f'Model {name} cannot declare score metrics without full scoring.')
        _checksum_map(entry.get('artifact_checksums'), f'{name}.artifact_checksums', required=spec.mode == 'pretrained')
        fit = entry.get('fit_performed')
        _require(type(fit) is bool, f'Model {name} requires fit_performed bool.')
        _require('fit_seconds' in entry, f'Model {name} requires fit_seconds (null when not fitted).')
        _require(fit == (spec.mode == 'train'), f'Model {name} fit flag disagrees with ModelSpec.mode.')
        if fit:
            _require(caps.can_fit, f'Model {name} was fitted but declares can_fit=False.')
            fit_seconds = _duration(entry['fit_seconds'], f'{name}.fit_seconds')
        else:
            _require(entry['fit_seconds'] is None, f'{name}.fit_seconds must be null without a fit.')
            fit_seconds = None
        derived = {
            'model_spec': to_jsonable(spec), 'fit_performed': fit, 'fit_seconds': fit_seconds,
            'evaluate_seconds': result.evaluate_seconds,
            'metric_definitions': to_jsonable(report.metric_definitions),
            'report_metadata': to_jsonable(report.metadata),
            'cohort_members': to_jsonable(report.cohort_members),
            'cohort_summaries': to_jsonable(report.cohort_summaries),
            'coverage': {
                'num_evaluated_users': len(result.per_user), 'num_skipped_users': len(result.skipped_users),
                'score_metrics': {
                    summary.metric_name: {
                        **to_jsonable(summary),
                        'defined_user_fingerprint': report.metadata['defined_user_fingerprints'][summary.metric_name],
                    } for summary in report.score_summaries
                },
            },
        }
        for key, value in derived.items():
            if key in entry:
                _require(entry[key] == value, f'Model {name} supplied conflicting {key}.')
        resolved[name] = {**entry, **derived, 'capabilities': to_jsonable(caps)}
    return resolved


def _versions():
    values = {'python': platform.python_version()}
    for name in ('numpy', 'scipy', 'cornac', 'torch'):
        try:
            values[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            values[name] = None
    return values


def _utc_timestamp(value=None):
    if value is None:
        return datetime.now(timezone.utc).isoformat(timespec='microseconds').replace('+00:00', 'Z')
    _text(value, 'created_at_utc')
    try:
        parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        _require(parsed.tzinfo is not None and parsed.utcoffset().total_seconds() == 0,
                 'created_at_utc must carry UTC timezone information.')
    except ValueError as error:
        raise DataValidationError('Invalid created_at_utc.') from error
    _require(parsed <= datetime.now(timezone.utc), 'created_at_utc cannot be in the future.')
    return parsed.isoformat(timespec='microseconds').replace('+00:00', 'Z')


def _resolved_config(run_config, reports, run_id):
    if not isinstance(run_config, Mapping):
        raise InvalidParameterError('run_config must be a mapping.')
    # ModelSpec/ModelCapabilities may be serialized by the runner with the
    # shared to_jsonable API, but arbitrary DTOs inside JSON metadata are errors.
    plain = _config_snapshot(run_config)
    _require(isinstance(plain, dict), 'run_config must be a JSON mapping.')
    revision = plain.get('producer_revision')
    _require(isinstance(revision, str) and re.fullmatch(r'(?:[0-9a-f]{40}|[0-9a-f]{64})', revision) is not None,
             'producer_revision must be the full producer Git revision.')
    contexts = [_report_context(report) for report in reports]
    _require(all(context == contexts[0] for context in contexts[1:]),
             'Reports differ in comparison context, metric definitions or cohort partition; export separate runs.')
    reference = reports[0].ranking_result
    reference_rows = sorted(reference.per_user, key=lambda row: row.user_id)
    reference_skips = sorted((row.user_id, row.reason) for row in reference.skipped_users)
    for report in reports[1:]:
        rows = sorted(report.ranking_result.per_user, key=lambda row: row.user_id)
        _require(len(rows) == len(reference_rows) and all(
            (left.user_id, left.candidate_count, left.relevant_items)
            == (right.user_id, right.candidate_count, right.relevant_items)
            for left, right in zip(reference_rows, rows)),
            'Compared reports disagree on actual eligible users, candidate counts or ground truth.')
        _require(sorted((row.user_id, row.reason) for row in report.ranking_result.skipped_users)
                 == reference_skips, 'Compared reports disagree on skipped users/reasons.')
    common = contexts[0]
    identity = _validate_identity(plain.get('data_identity'), reports)
    selection = plain.get('selection')
    _require(isinstance(selection, dict), 'run_config.selection is required.')
    limit = _count(selection.get('max_users'), 'selection.max_users')
    _count(selection.get('user_selection_seed'), 'selection.user_selection_seed')
    _require(limit == 0 or common['selected_user_count'] <= limit, 'Selected cohort exceeds max_users.')
    models = _resolved_models(plain.get('models'), reports)
    created = _utc_timestamp(plain.get('created_at_utc'))
    versions = _versions()
    if 'versions' in plain:
        _require(isinstance(plain['versions'], dict), 'versions must be a mapping.')
        for key, value in versions.items():
            if key in plain['versions']:
                _require(plain['versions'][key] == value, f'Runtime dependency version mismatch for {key}.')
        versions = {**plain['versions'], **versions}
    derived = {
        **common, 'schema_version': _SCHEMA, 'run_id': run_id,
        'created_at_utc': created, 'versions': versions, 'data_identity': identity,
        'defined_user_fingerprints': {
            report.ranking_result.model_name: to_jsonable(report.metadata['defined_user_fingerprints'])
            for report in reports
        },
    }
    for key, value in derived.items():
        if key in ('created_at_utc', 'versions'):
            continue
        if key in plain:
            _require(plain[key] == value, f'run_config supplied conflicting {key}.')
    return {**plain, **derived, 'models': models}


def _sidecar_rows(reports, logical):
    for report in reports:
        result = report.ranking_result
        base = {'model_name': result.model_name, 'split_name': result.split_name}
        if logical == 'score_summary':
            for summary in report.score_summaries:
                yield {
                    **base, 'metric_name': summary.metric_name, 'value': summary.value,
                    'status': 'ok' if summary.num_defined_users else 'no_defined_users',
                    'num_defined_users': summary.num_defined_users, 'num_undefined_users': summary.num_undefined_users,
                    'undefined_reasons': _json(summary.undefined_reasons),
                    'cohort_fingerprint': report.metadata['cohort_fingerprint'],
                    'defined_user_fingerprint': report.metadata['defined_user_fingerprints'][summary.metric_name],
                }
        elif logical == 'score_per_user':
            for row in report.score_values:
                yield {
                    **base, 'user_id': row.user_id, 'metric_name': row.metric_name, 'value': row.value,
                    'status': 'ok' if row.value is not None else 'undefined', 'undefined_reason': row.undefined_reason,
                    'positive_count': row.positive_count, 'negative_count': row.negative_count,
                }
        elif logical == 'cohorts':
            for group in report.cohort_summaries:
                for summary in group.metrics:
                    yield {
                        **base, 'cohort_id': group.cohort_id,
                        'positive_train_min': group.positive_train_min,
                        'positive_train_max_exclusive': group.positive_train_max_exclusive,
                        'metric_name': summary.metric_name, 'value': summary.value,
                        'status': 'ok' if summary.num_defined_users else 'no_defined_users',
                        'num_users': group.num_users, 'num_defined_users': summary.num_defined_users,
                        'num_undefined_users': summary.num_undefined_users,
                        'undefined_reasons': _json(summary.undefined_reasons),
                    }


def _write_csv(path, columns, rows):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        stream.flush()
        os.fsync(stream.fileno())


def _write_json(path, value):
    with path.open('x', encoding='utf-8', newline='') as stream:
        json.dump(to_jsonable(value), stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def _file_info(path):
    digest, size = sha256(), 0
    _require(path.is_file() and not path.is_symlink(), f'Invalid report payload {path.name}.')
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return {'path': path.name, 'sha256': digest.hexdigest(), 'size_bytes': size}


def _verify_payloads(staging, files):
    _require(set(files) == set(_PAYLOADS), 'Manifest must cover exactly seven payloads.')
    for logical, filename in _PAYLOADS.items():
        _require(files[logical] == _file_info(staging / filename), f'Payload verification failed: {filename}.')


def _publish(staging, destination):
    """Atomically rename the owned sibling directory, refusing replacements.

    os.rename refuses existing destinations on Windows. On Linux use the
    equivalent RENAME_NOREPLACE operation: ordinary POSIX rename can silently
    replace an existing empty directory between a check and the rename.
    """
    _require(staging.parent.resolve() == destination.parent.resolve(), 'Staging must be a sibling directory.')
    if os.path.lexists(destination):
        raise FileExistsError(f'Result directory already exists: {destination}')
    if os.name == 'nt':
        os.rename(staging, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith('linux') and hasattr(libc, 'renameat2'):
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        code = rename(-100, os.fsencode(staging), -100, os.fsencode(destination), 1)
    elif sys.platform == 'darwin' and hasattr(libc, 'renamex_np'):
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        code = rename(os.fsencode(staging), os.fsencode(destination), 4)
    else:
        raise OSError(errno.ENOTSUP, 'Exclusive atomic directory publication is unsupported on this platform.')
    if code != 0:
        number = ctypes.get_errno()
        raise OSError(number, os.strerror(number), str(destination))


def _cleanup_staging(staging, parent, owned_stat):
    # Delete only our original temporary directory. Never resolve/delete a
    # replacement symlink, user output, or another invocation's staging path.
    if not os.path.lexists(staging):
        return
    current = staging.lstat()
    if (staging.is_symlink() or staging.parent.resolve() != parent.resolve()
            or (current.st_dev, current.st_ino) != (owned_stat.st_dev, owned_stat.st_ino)):
        return
    (staging / 'result_manifest.json').unlink(missing_ok=True)
    shutil.rmtree(staging)


def save_evaluation_reports(
    reports: Iterable[EvaluationReport],
    output_dir: str | Path,
    run_config: Mapping[str, object],
) -> dict[str, Path]:
    """Validate and publish one complete, comparable evaluation run.

    The caller supplies resolved provenance, not the original CLI config.
    Unsupported/missing provenance is an error, not an invented identity.
    Every returned path points into the final directory after publication.
    """
    if isinstance(reports, (str, bytes, bytearray, Mapping, Set)):
        raise InvalidParameterError('reports must be a nonempty ordered iterable.')
    try:
        reports = tuple(reports)
    except TypeError as error:
        raise InvalidParameterError('reports must be an ordered iterable.') from error
    if not reports:
        raise InvalidParameterError('At least one EvaluationReport is required.')
    if isinstance(output_dir, str) and not output_dir.strip():
        raise InvalidParameterError('output_dir must not be empty.')
    try:
        destination = Path(os.path.abspath(Path(output_dir)))
    except (TypeError, ValueError) as error:
        raise InvalidParameterError('output_dir must be a valid path.') from error
    if os.path.lexists(destination):
        raise FileExistsError(f'Result directory must be new: {destination}')
    reports = tuple(_snapshot_report(report) for report in reports)
    names = [report.ranking_result.model_name for report in reports]
    _require(len(names) == len(set(names)), 'Model display names must be unique within a run.')
    # Public legacy validation catches reserved CSV-column collisions before
    # any directory is created. Do not import its private serializer helpers.
    for report in reports:
        summarize_result(report.ranking_result)
    config = _resolved_config(run_config, reports, destination.name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination = destination.parent.resolve() / destination.name
    if os.path.lexists(destination):
        raise FileExistsError(f'Result directory must be new: {destination}')
    staging = Path(tempfile.mkdtemp(prefix=f'.{destination.name}.staging-', dir=destination.parent)).resolve()
    _require(staging.parent == destination.parent, 'Temporary directory escaped the requested parent.')
    owned_stat = staging.lstat()
    published = False
    try:
        ranking_results = tuple(replace(
            report.ranking_result,
            fit_seconds=(config['models'][report.ranking_result.model_name]['fit_seconds']
                         if config['models'][report.ranking_result.model_name]['fit_performed'] else 0.0),
        ) for report in reports)
        save_results(ranking_results, staging, config)
        # Stream sidecars from one generator per file, retaining no full score
        # vectors and no duplicate list of every user metric in memory.
        for logical, columns in (
            ('score_summary', _SCORE_SUMMARY_COLUMNS),
            ('score_per_user', _SCORE_USER_COLUMNS),
            ('cohorts', _COHORT_COLUMNS),
        ):
            _write_csv(staging / _PAYLOADS[logical], columns, _sidecar_rows(reports, logical))
        # Windows fsync requires a write-capable handle. Opening r+b preserves
        # the exact bytes written by the public legacy serializer.
        for filename in _PAYLOADS.values():
            with (staging / filename).open('r+b') as stream:
                os.fsync(stream.fileno())
        files = {logical: _file_info(staging / filename) for logical, filename in _PAYLOADS.items()}
        _verify_payloads(staging, files)
        manifest = {
            'schema_version': _SCHEMA, 'run_id': config['run_id'], 'status': 'completed',
            'created_at_utc': config['created_at_utc'], 'completed_at_utc': _utc_timestamp(), 'files': files,
        }
        _write_json(staging / 'result_manifest.json', manifest)
        _publish(staging, destination)
        published = True
    finally:
        if not published:
            _cleanup_staging(staging, destination.parent, owned_stat)
    return {**{logical: destination / filename for logical, filename in _PAYLOADS.items()},
            'result_manifest': destination / 'result_manifest.json'}
