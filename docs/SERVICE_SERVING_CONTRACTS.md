# Service: serving contracts and regression coverage

This change concerns Service and its adapters. It does not retrain or rewrite
bundles, data preprocessing or evaluation algorithms.

## Adapter input requirements

`PretrainedServiceFacade(BaseRecommender, ...)` accepts either:

- A validated real `train_dataset`. Its mapping and positive/seen history are
  authoritative; the facade reads history lazily without copying every user.
- Explicit user/item mappers, `mapping_fingerprint`, `train_fingerprint`,
  `user_seen_items` and `user_positive_items`. Positive train history must be a
  subset of seen train history. Omitted positive history is an error. An empty
  mapping means no positive train profiles, not unknown labels treated as likes.

Runtime interactions only affect exclusion history. They never certify a user
as trained, alter fitted profiles or update positive train history.

`PretrainedDatasetProxy` no longer supplies invented mapping/train fingerprints.
When source rows are supplied, declare their real mapping/content fingerprints.
Its review iterator is empty; the default review fingerprint hashes that empty
stream. The proxy derives positives from supplied labelled source rows if the
caller omits a separate positive history. Metadata-only proxies have no dataset
fingerprints and cannot be used for training/evaluation.

## Attaching a source dataset to native pretrained inference

Native models must explicitly attest v1 `mapping_fingerprint` and
`train_fingerprint` through provenance. Service also verifies dimensions, raw ID
order and complete seen history against the supplied dataset. A legacy
`data_fingerprint` is never substituted for either v1 field. Bundles that cannot
attest these fields still serve inference and comparison normally without an
attached v1 dataset. Do not edit metadata to invent an attestation.

## Shared history, session state and comparison

The existing integration caches a template and gives each UI session a fresh
facade via `new_session()`. Model arrays remain shared; fallback flags and runtime
history remain separate. `UIServiceAdapter` freezes the facade's runtime history
once per comparison and passes that snapshot to every model. Explicit
`extra_seen` supplies a caller-owned request snapshot.

Comparison uses the v2.1 `list_models()` and `recommend_models()` API. A slot
with fallback enabled can return successful Popularity rows for an unknown user.
Invalid ranks, duplicates, excluded IDs, nonfinite scores and excess rows produce
a per-model error. Each bundle validates its own source, mappings and history.
Differences between valid sources affect the scope of successful outcomes.
An explicit expected fingerprint can reject a stale bundle independently.

The comparator reads the verified history (including explicit empty history)
from its normalized metadata. Foreign providers' mapping and history are
captured at registration and checked for changes before and after inference.
The installed bundle adapter reuses the repository loader's read-only storage
and verifies the file signature around execution. Valid game IDs are indexed
once at registration. Native user selectors with a limit read only that many
mapping keys.

The default per-model deadline in the installed app lets the remaining models
run when one request takes too long. See [Service comparison](SERVICE_COMPARISON.md)
for in-process and hard deadlines and their costs.

## Boundaries and large datasets

`backend_access.py` adapts legacy serving metadata and model invalidation. It
prefers public `serving_metadata` / `invalidate()` when supplied. The compatibility
branch necessarily knows the current legacy private fields; facade policies no
longer inspect them directly. This isolates the dependency without changing
Model code. `NativeServingMetadata` provides read-only mapping/array views of the
legacy storage. Missing required mappings or history raise a data error.

`dataset_access.py` explicitly adapts the repository's exact compact dataset
implementation. Foreign implementations are validated using their public rows;
private fields with matching names do not enable the compact fast path.

Compact validation uses chunked bounds, ordering, rating and CSR-offset checks.
It avoids per-user Python sets and interaction DTO materialization. Mapping
round-trips establish unique raw IDs without another million-ID set. Split
intersection checks use packed sorted NumPy keys and chunked search. Generic
protocols require one packed key/label buffer while validating public histories.
Split intersection can also allocate packed keys for generic splits. Lazy dataset
fingerprint calculation may allocate within the Data implementation itself.

## Verification

- Regression cases: `tests/service/test_service_hardening.py`.
- Existing history/session tests: `test_comparison_runtime.py`,
  `test_session_history.py`, `tests/ui/test_real_service_factory.py`.
- Run `python -B -m pytest tests -q` from the repository root.
- Real-bundle acceptance also checks both models at K=5, records a newly
  recommended item, confirms both single-model and comparison exclude it with
  replenishment, and verifies a second session retains independent state.

Unresolved source provenance (especially TextBPR review artifacts), catalogue
accuracy and model quality still require evidence from Data/Model owners.
