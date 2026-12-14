# Model PR #22 and Service/UI integration

This branch merges both histories without replacing the existing Service/UI application.

- Service/UI input: `4dbbcb7a0cff68bc81e218861617e77c1828e814` (`handoff/service-ui-pr22`).
- Model input: `2a7d652dd318a16a1317bc4b12e85a1aeaf14a6f` (PR #22, `models`).
- Review target: `handoff/service-ui-pr22`; merge into `integration` only after Service/UI review.
- Active Model source: the existing `models` branch and PR #22. PR #23 is
  superseded by this consolidated workflow. Keep subsequent Model commits on
  `models`; do not create additional remote Model branches.

## Install the artifacts

Keep the existing `artifacts/models/{bpr,text_bpr,lightgcn}/cpu/` bundles. These remain the three independently selectable comparison checkpoints. No weights or prepared data are committed to Git.

Download the team's [full_retrain_v1 CPU export](https://drive.google.com/drive/folders/1gtFUxioaRYDMDV7nUxFanfQLdXrMpMIf). Extract `full_retrain_cpu.zip` into a temporary folder, then copy its **entire** `artifacts/models/` directory to `artifacts/full_retrain_v1/models/` in this checkout. Do not extract it over the existing `artifacts/models/` comparison bundles. Retain `FULL_RETRAIN_SHA256.json` and the export README alongside the retrain directory.

```text
artifacts/
  models/                         # existing comparison bundles
    bpr/cpu/{model_info.json,weights.npz}
    text_bpr/cpu/{model_info.json,weights.npz}
    lightgcn/cpu/{model_info.json,weights.npz}
  full_retrain_v1/
    models/                       # whole models/ from one retrain CPU export
      best_model.json
      bpr/cpu/{model_info.json,weights.npz}
      text_bpr/cpu/{model_info.json,weights.npz}
      lightgcn/cpu/{model_info.json,weights.npz}
      content/{content_info.json,content.npz}
      hybrids/{bpr.json,text_bpr.json,lightgcn.json}
```

Keep relative paths inside the export unchanged. Hybrid uses the retrained BPR, content sidecar and `hybrids/bpr.json` together. Best uses only the target in `best_model.json`; an invalid selected bundle causes an error rather than a silent switch to another model. Both UI and CLI use `load_recommendation_model` for this routing and the existing fingerprint, checksum and mapping validation.

## Run

From the repository root, install CPU serving/UI dependencies and launch:

```powershell
python -m pip install -e ".[ui]"
python -m streamlit run src/ui/app.py
```

Select **Hybrid BPR** or **Best theo validation** in the sidebar. The latter displays the actual selected checkpoint and its source. Missing artifacts disable only the selected single-model mode; the comparison tab and other installed modes remain available. Install or change bundles before starting the app; restart after artifact changes.

```powershell
python scripts/recommend.py --model hybrid --user 'RAW_USER_ID' --k 5
python scripts/recommend.py --model best --user 'RAW_USER_ID' --k 5
python scripts/recommend.py --model hybrid --user 'app:new' --favorite-games 'RAW_GAME_ID' --no-fallback --k 5
```

Use exact raw IDs from the bundle. `--model-dir` overrides a CPU bundle for a base/Hybrid model, or the complete retrain `models/` root for Best. For an explicitly supplied Hybrid CPU bundle, the default sidecars are its sibling `content/` and `hybrids/bpr.json`; `--content-dir`, `--selection`, and experimental `--content-weight` remain available. Best never accepts weight/sidecar overrides. `--favorite-games` works only when the loaded model is Hybrid, including a Hybrid selected by Best.

Cold users receive Popularity if fallback is enabled; a valid explicit Hybrid favorite profile can produce Content even with popularity fallback disabled. A mapped user without a trained positive profile is also cold. Result `model_name` and `is_fallback` describe the actual scoring source. Session-recorded games pass through `extra_seen`; they are never inferred to be explicit favorites. Browser sessions own separate history and fallback settings while sharing fitted arrays.

The current retrain catalog lacks verified prices/currency. Hybrid/Best therefore keep price filtering disabled. Legacy comparison bundles retain their USD lookup at `artifacts/catalog/game_prices.json`, including worker execution; zero means free and missing price is unknown. Genre filtering is enabled only with usable `genres`; `categories` and `tags` remain separate metadata.

## Benchmarks and reproducibility

`configs/benchmark_lightgcn.json` remains the existing **test** benchmark on `prepared_original`, with BPR, TextBPR, LightGCN and CornacMostPop. The separate `configs/benchmark_lightgcn_validation.json` is for the matching `full_retrain_v1/prepared` and retrained BPR/LightGCN bundles. CPU serving exports alone do not contain that prepared dataset; obtain the matching Kaggle output or `prepared_evaluation.zip` before running this config. Loader/provider provenance checks still apply.

Checkpoint-selection validation metrics are not new test results. No training, tuning, dataset changes or benchmark rerun is required for the two new serving modes. The published fresh-retraining recipe retains `min_user=3`, `min_item=2`, and `positive_core`.

## Acceptance evidence

All 11 Git conflicts were resolved: `.gitignore`, `benchmarks/run_pretrained.py`, `configs/benchmark_lightgcn.json`, `scripts/recommend.py`, `src/integration.py`, `src/models/_array/service.py`, `src/models/pretrained.py`, the three UI entry/view files, and `tests/ui/test_ui_contracts.py`. The merge retains both input commits as ancestors.

`PR22_CPU_ACCEPTANCE.json` records real CPU results: raw user IDs, mode, fallback policy, favorite IDs where applicable, ordered Top-5 and actual scoring sources. UI-factory and CLI output are compared for trained and unknown users. The check also verifies session isolation, `extra_seen`, strict cold-start failure, Hybrid weight 0.10, and Best selecting the manifest's LightGCN checkpoint. These are serving checks, not an evaluation benchmark.

The tested metadata/selection files exactly match the supplied `results.zip`. BPR, LightGCN and content NPZ files inside that archive were streamed through SHA-256 and matched their manifests. The evidence JSON records those hashes.

The automated regression suite covers malformed manifests, integrity/mapping failures, missing sidecars, unsupported filters, cold profiles, session isolation, comparison error isolation and in-process/hard-timeout execution. Run:

```powershell
python -m pytest -q tests/service tests/ui tests/evaluation tests/test_hybrid_integration.py tests/test_best_runtime.py tests/test_lightgcn_integration.py tests/test_pr22_loader_compatibility.py
```

Final whole-repository check on 2026-12-13: `python -m pytest -q -rs` passed **736 tests and 854 subtests**. **21 tests skipped**: 20 optional Cornac-dependent checks because Cornac was not installed, and one symlink check unavailable in the Windows test environment. No new quality benchmark or GPU training was run.
