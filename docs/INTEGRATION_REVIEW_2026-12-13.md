# Model publication and integration review — 2026-12-13

## Publication scope

The model update is based on current `main` (`3c7438b`) and preserves its history. Only the `models` remote branch is a publication target; `main`, `data`, UI and Evaluation feature branches are not modified. The publication includes model code, CPU deployment, new-model UI adapters, notebook/source packaging, matching tests and documentation. Datasets, weights, virtual environments, ZIP archives and the local OOP study guide are excluded. Existing legacy release assets and `TRAINED_RUN_REFERENCE.json` remain intact.

The default fresh recipe uses `min_user=3`, `min_item=2`, `coverage_policy=positive_core` and `split_source=provided`. Three means positive TRAIN interactions after iterative core filtering. Retained interactions keep their supplied split labels; retained IDs keep relative source order in a new compact mapping. The run records source versus retained counts. This restores the minimum-count policy, not exact legacy weights/metrics. Memory use still requires a full-data capacity check.

## Unmerged Evaluation branch: integration work remains

Inspected `feature/evaluation` at `59d1e96`. Do not replace the runnable main-based tree with that branch's entire snapshot: it omits UI/integration/pretrained-service files and narrows package discovery to contracts/models.

- Its service imports `EvaluationReport` from `src.contracts.dto`, but that DTO is absent there. Reconcile the service with the actual shared DTOs before merging.
- Extended native benchmarking expects `src.models.registry.build_model/get_model_capabilities`, new selected-feature builder/persistence/validation APIs, and an `ItemFeatureBundle` contract. These are not implemented by the current model extension. The existing `build_item_features` returns `(ItemFeatures, report)`.
- The extended legacy provider currently supports BPR/TextBPR only. The current model update enables LightGCN in `benchmarks.run_pretrained`, not automatically in that branch's separate extended benchmark.

## Data/Evaluation quality-filter contract differs

Inspected Data at `60980bc`. Its opt-in filter defaults do not break the shared model API, but `src.data.review_quality.ReviewQualityConfig` uses `min_chars/min_words/min_playtime`, while the Evaluation extensions use fields including `min_text_chars/spam_rule_id/min_playtime_minutes/missing_playtime_policy`. Agree on one contract or explicit adapters. Required review-selection persistence functions and `src.data.artifacts` are also missing from the proposed combined native benchmark path.

These branch changes are not merged into this model publication. Coordinate the shared contract and implement/test those APIs in a separate integration change.

## Existing UI limitation

Pretrained UI modes still advertise `supports_catalog_filters=False`. Model runtime supports metadata filtering, but the UI does not automatically expose those controls. Verified catalog lookup and currency metadata must be wired through Service/UI before presenting price/genre filtering as complete. This preserves the previous legacy UI behavior.

## Validation limits

Local tests exercise small CPU fixtures, including fresh trainers, filtered supplied splits, CPU export/reload and integration contracts. They do not prove that full Qwen/LightGCN workloads fit in Kaggle GPU memory. The scheduler fails fast when a job fails; preserve completed checkpoints and the whole RUN folder after a failure. Test-set evaluation remains disabled by default; trainer validation is only for checkpoint/model selection.
