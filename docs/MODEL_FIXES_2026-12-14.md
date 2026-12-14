# Model checklist fixes — 14 December 2026

Scope: Model-owned code and inference audit only. Based on PR #23 head
`48886834797afe6c65015a6be30d8d172408cd1c` and the supplied
`PR_FIX_CHECKLIST_2026-12-14.md`. No Data, Evaluation metric, Service/UI,
contract DTO, dataset, trained-weight or training-default changes are included.
`min_user=3` remains unchanged. The Model work is now consolidated on the
existing `models` branch and PR #22, targeting `handoff/service-ui-pr22`.
PR #23 is superseded. No changes are pushed to main, integration or the
handoff branch; keep future Model pushes on `models` without extra branches.

## Fixed checklist defects

1. **Cold mapped users in inference reports.**
   `PretrainedRecommender.has_personalized_profile(raw_user_id)` exposes the same
   validated profile policy as serving. `benchmarks/run_pretrained.py` keeps
   `known_user` as mapping membership and records profile availability separately.
   It checks source model, fallback flag and permission against the actual
   personalized profile. Mapped users without one correctly report Popularity;
   strict mode continues to reject cold requests. Checks were retained, not removed.

2. **Windows scheduler cleanup.**
   The parent releases its duplicated log writer after launch; every stream is
   closed on exceptional exits, and owned children are stopped and waited for.
   Cleanup errors remain in job diagnostics. The old failure reproduced 9 times
   in 100 Windows repetitions. Instrumentation also observed a transient sharing
   lock after all owned children and Python streams were closed; the external
   handle owner could not be established. Test cleanup retries only Windows
   sharing violation 32, for at most 0.5 seconds, and fails on persistent or other
   errors. The updated scheduler passed 200 repeated failure/cleanup cases.

## Additional Model defects and integration gaps

- **Failed engine lifecycle:** NumPy BPR/TextBPR and `fit_torch` now invalidate
  fitted state and projected-score caches when fitting or validation fails,
  including `KeyboardInterrupt` and failed refits. Partial weights cannot be
  scored or exported. Successful training math, sampling, optimizer and seeds
  are unchanged. LightGCN already had this guard.
- **Native model registry:** `src/models/registry.py` implements `build_model`
  and `get_model_capabilities`. Static entries cover Popularity, BPR, TextBPR
  and LightGCN; aliases, display names, mode, boundary, versions and parameters
  are validated. Internal-ID benchmark scoring is kept separate from raw-ID
  serving. LightGCN explicitly supports one sampled negative per positive in
  this implementation; requests for another value fail rather than being ignored.
- **Native review feature APIs:** the six v2.1 hooks are public through
  `src.models.text_features`, implemented in `src/models/feature_bundles.py`.
  They consume Data's published quality selection, verify exact TRAIN events
  and provenance, apply deterministic nested caps using raw IDs, normalize each
  review before aggregation, and preserve zero rows and original mapping order.
  Canonical little-endian float64 NPY, original selected reviews, manifests and
  checksums are verified on save/load. Immutable publication stages complete
  files first, so interruption does not poison later retries of the same ID.
  Path traversal and object/pickle matrices are rejected.
- **Frozen encoder hooks:** preflight performs no downloads; explicit loading
  supports the existing registered Qwen3 embedding family at pinned commit
  revisions. Unsupported options fail, actual batch settings must agree with
  declared settings, and the encoder callable can be closed after preparation.
  The legacy `build_item_features` API and legacy checkpoint loaders remain.

## Validation and limits

- Latest whole-repository run: **790 passed, 974 subtests passed, 21 skipped**
  (214.77 seconds). Twenty optional checks require absent Cornac; one requires
  Windows symlink privileges. Skips are not counted as passes. The environment
  has Torch CPU, pandas, PyArrow and Streamlit; no GPU training was run.
- The common checklist/lifecycle patch also applies to PR #22 head `2a7d652`
  and passes its focused regression run: **57 passed, 101 subtests passed**.
  It was generated once from the integrated fixes, then applied to a separate
  checkout; no independently maintained second implementation was written.
- A separate smoke loaded the unmodified Data artifact/review-quality modules
  from PR #17 head `4aa43eb`, selected and persisted reviews using those real
  APIs, built and reloaded the new Model feature bundle, then fitted a tiny
  TextBPR and verified finite ordered scores. The encoder was a deterministic
  test callable; this was not Qwen inference or a quality benchmark.
- This consolidated Model checkout still lacks Data's `artifacts.py` and
  `review_quality.py`. Full native
  dataset/quality-cap benchmark execution requires the Data integration; Model
  reports the missing dependency instead of substituting a different pipeline.
  The Data validator defects listed in the checklist remain Data-owned.
- Native pretrained benchmark loading remains explicitly unsupported by the
  existing Evaluation factory. These additions certify native training/feature
  preparation, not a new v2.1 served checkpoint or an improvement in ranking
  metrics. Existing format-3 bundles remain usable. Changing review quality,
  cap or encoder still requires rebuilding features and retraining TextBPR.

## Files for review

Common PR #22 / PR #23 fixes: `benchmarks/run_pretrained.py`,
`src/models/pretrained.py`, `src/models/gpu_jobs.py`,
`src/models/_array/{matrix_factorization,text_bpr,torch_training}.py`, and their
inference/profile/GPU/lifecycle regressions.

Phase 2 additions, which require the shared v2.1 DTOs in this consolidated checkout:
`src/models/registry.py`, `src/models/feature_bundles.py`, the reexports in
`src/models/text_features.py`, and `tests/test_model_registry.py` /
`tests/test_feature_bundles.py`. Older standalone Model checkouts must include
the shared contract dependency before applying these native additions.

## Follow-up: wrapped cleanup errors on Windows / Python 3.10

The review of `c9667c1` identified a remaining test-helper compatibility defect:
`TemporaryDirectory.cleanup()` can raise `NotADirectoryError` (WinError 267)
whose cause/context contains `PermissionError` (WinError 32). The original
helper caught only a direct `PermissionError`, so that wrapped case escaped
without retrying. The earlier passing Windows runs used Python 3.13 and did
not cover Python 3.10's wrapped exception form.

`tests/test_gpu_jobs.py` now accepts only a direct sharing violation or the
specific WinError 267 wrapper containing a sharing violation. It traverses
both cause and context with cycle protection. The original 0.5-second deadline
and exception are preserved; unrelated access errors, bare directory errors,
non-Windows failures and persistent locks still fail. Existing process-stop,
log-handle, scheduler-status and directory-cleanup assertions remain enabled.

The reported `267 -> 32 -> 32` chain was reproduced before the fix (one cleanup
attempt followed by failure) and succeeds afterward (two attempts). Regression
tests cover wrapped context/cause, cycles, deadlines and unrelated errors.
This follow-up changes test cleanup only, with no training or scoring changes.
Python 3.10 itself is not installed in the checked environment; its reported
exception structure is reproduced deterministically under Python 3.13.

Follow-up verification: the GPU-job file passes **17 tests and 27 subtests**.
Independent repetition passed **50 real child-failure/cleanup runs** and
**20 wrapped-exception regression runs**, with no failures or errors. The
whole-repository result above includes this follow-up's regressions.
