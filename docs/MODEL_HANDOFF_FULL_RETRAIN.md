# New model handoff from processed-gamedata

## Upload and run

1. Upload `dist/full_retrain_code.zip` as a new version of the code input on Kaggle.
2. Attach `synnix/processed-gamedata` version 1 with both `processed/` and `artifacts/` intact. Remove ambiguous older data/code inputs from the new notebook.
3. Import `tools/kaggle/full_retrain_2gpu.ipynb`. Enable Internet and GPU T4 x2.
4. Use a fresh RUN directory (`full_retrain_core3_v3`). Do not resume the previous database2 run with this changed configuration.
5. Run the notebook in order. Import checks the supplied split/mapping checksums, source split counts, mapping integrity and retained core counts before encoding. Never use the empty source `artifacts/train_reviews.jsonl` as an embedding input.
6. Save the completed Kaggle output. For the team handoff download every file in `RUN/handoff/` below.

The importer preserves the supplied split labels of retained pairs. It filters a positive TRAIN core, then compacts the retained mapping while preserving the relative order of source IDs. It does not generate a new 70/15/15 split. The source report records 11,875,889 user IDs and 23,107 games, with users below three interactions kept entirely in TRAIN. These are source display-name IDs, not verified unique people. Source-level exclusions cannot be recovered from this dataset.

Default settings are `min_user=3`, `min_item=2`, `coverage_policy=positive_core`. The user threshold counts positive TRAIN interactions after iterative user/item filtering, not total raw reviews. The output report distinguishes the full source population from retained users/items and excluded validation/test targets. No held-out pair is promoted to TRAIN. A user omitted from the trained mapping receives automatic popularity fallback; the app must pass any available history through `extra_seen` because that user's source history is not stored in the filtered bundle.

The optional `all_users` mode remains available only with `min_user=min_item=1`. It is not the published default because it creates much larger mappings. An already trained bundle keeps its own mapping and weights; changing this recipe does not rewrite the old release.

This restores the legacy minimum-count policy, not its exact metrics or weights. The legacy release used a different split/feature selection and training configuration; consult `TRAINED_RUN_REFERENCE.json` to reproduce that experiment. A fresh run and new weights are required for this filtered supplied-split recipe.

Review text comes from `processed/reviews.csv` and joins by exact user/game ID against TRAIN pairs only. Duplicate matching text is collapsed; conflicting snapshots keep the first nonempty source-file record and are counted. The text source lacks review timestamps/labels, so matching its snapshot to the already-deduplicated interaction snapshot cannot be proven. This limitation is recorded in provenance.

## Files to hand to Service/UI and Evaluation

- `bpr_cpu.zip`, `text_bpr_cpu.zip`: separate format-3 compact CPU bundles; extract at repo root to `artifacts/models/bpr/cpu` and `artifacts/models/text_bpr/cpu`. Each bundle is reloaded and CPU-scored before packaging.
- `prepared_evaluation.zip`: the matching dataset.npz, mappings.json, report.json, catalog.json, plus original mapping/report when present. Evaluation must use these new splits and mappings, not prepared_original or old weights.
- `shared_catalog.json`, `catalog_metadata.json`: original game IDs, names, numeric prices/nulls, USD currency, source genres, separate categories/tags, source checksums, mapping binding and missing-data counts.
- `text_provenance.json`: review source/join/dedup rules, TRAIN-only restriction, encoder configuration and feature checksum.
- `acceptance_examples.json`: up to three original IDs, TRAIN histories and direct Top-5 results from each bundle. The manifest flags insufficient examples instead of claiming acceptance.
- `bpr_validation.json`, `text_bpr_validation.json`: checkpoint-selection validation, with K; these are not the final independent benchmark.
- `handoff_manifest.json`: checksums, CPU smoke status and unresolved handoff fields.

Price currency is USD as requested and as declared in the source data report. The price observation date remains unknown: do not substitute Kaggle's upload date. Enter a verified ISO date/time in `data.price_observed_at` when available. `zero_price_is_free=True` is enabled in `configs/full_retrain_2gpu.json`, so `price == 0` in `games.parquet` (as well as explicit `is_free`) is recorded as free (`0.0`), while invalid/missing prices become `null`. Categories are never silently treated as genres. The manifest cannot say the handoff is fully complete until required price metadata is known.

For repeat export from a completed compatible run:

```powershell
.\.venv\Scripts\python.exe scripts/export_handoff.py --run "PATH_TO_COMPLETE_RUN" --out "NEW_HANDOFF_FOLDER"
```

The full CPU ZIP remains available for all three models and the selected hybrid. For training reproduction, also preserve `prepared/train_reviews.jsonl.gz`, `review_features/`, run_config.json, run_manifest.json and logs. They are not required to serve the exported models.

## Capacity and validation

The filtered mapping requires new weights. Defaults use 32 factors and BPR/TextBPR batches of 8192 to reduce memory/update overhead; this changes the optimization trajectory and must be judged on validation. No metric improvement is guaranteed. Two GPUs run independent jobs, one model per GPU, rather than splitting each BPR model across GPUs. A larger mapping makes the files and CPU memory requirements larger even without the text encoder. Load only the model needed for serving.

The scheduler currently fails fast: a failed model job cancels other jobs that it owns, and the final full-run export is not produced. Preserve the whole RUN directory and completed checkpoints after a failure. Portable checkpoints are inference assets, not optimizer-resume checkpoints.

The threshold reduces memory use but does not guarantee no CUDA out-of-memory errors. First run a one-epoch-per-model capacity check using the full retained dataset and a fresh output directory. Reducing LightGCN microbatch alone does not remove its full-graph allocations.

Local tests use tiny CPU data and a deterministic fixture encoder, not the full Qwen model or the full 31-million-interaction workload. Check available Kaggle disk/RAM before the full run, preserve outputs, and stop the interactive GPU session after saving. Final test and team benchmark remain disabled by default.

For current runs, TRAIN text uses streaming gzip. On successful training the final compact CPU bundle replaces redundant intermediate checkpoints; the model-root compatibility path is a hard link to the same files. Failed runs retain their completed checkpoints. The prepared ZIP is for evaluation and does not contain review text.
