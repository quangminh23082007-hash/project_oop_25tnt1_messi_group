# Same-dataset review improvements and BPR/content hybrid

The local copy at `E:\recsys (modified)` contains the complete team repository plus two model additions: better TRAIN review selection and a BPR/content hybrid. Changes are local to this checkout; no GitHub branch or release was updated.

The original BPR CPU bundle has been installed and smoke-tested in this checkout. The original full prepared split and TRAIN review text are **not present here**, so Qwen encoding, new TextBPR training and a real hybrid validation comparison have **not run**. New recommendation-quality scores are unknown. The old BPR and TextBPR reports remain historical results, rather than results of these changes.

## What changed

- `src/models/review_selection.py`: deterministic selection, optional whitespace/placeholder cleaning, per-game text deduplication and balanced samples across available source-language/explicit-label buckets.
- `src/models/_array/text_features.py`: the offline Qwen builder supports a new review limit and separate positive/negative embedding channels. The old default remains first four reviews with mean aggregation; existing cached features and weights are unchanged.
- `src/models/text_features.py`: the team's public feature builder supports the same selection/aggregation options; its existing uncapped streaming default remains available.
- `src/models/content_features.py`: combines features from the existing catalog with cached TRAIN review embeddings. No extra dataset is downloaded or joined.
- `src/models/hybrid.py`: reuses the original BPR weights and blends comparable BPR/content scores. Positive TRAIN interactions form the content profile; negative/played history still controls exclusions.
- `scripts/tune_hybrid.py`: chooses the content weight on validation, including weight zero as the BPR baseline. It records the matching asset checksums and split fingerprint.

Mean aggregation produces one review vector per game. `sentiment-concat` concatenates separate normalized positive-review and negative-review vectors, then normalizes the result. It doubles the review-feature dimension and therefore needs a **new TextBPR fit** if used for TextBPR. The hybrid can use the new content features alongside the unchanged BPR model.

Only explicit source labels are used. The encoder does not invent positive/negative labels. Existing prepared files without a stored label recover it from the canonical positive TRAIN pairs and observed TRAIN pairs. Missing source language is reported as `unknown`; language balancing is possible only where that metadata exists. No language detector or new language labels are introduced silently.

Balanced selection validates the entire TRAIN-review stream before starting the encoder. Exact deduplication spills to a temporary SQLite database; allow temporary disk space proportional to the review corpus. With a configured cap, only the selected documents are retained for encoding. Selection reports include the seed, policy version, cleaning counts and language/label counts.

## 1. Run the original BPR locally

Open PowerShell in the new repository. If `.venv` already exists, use it directly. Otherwise create the environment and install the local package:

```powershell
cd "E:\recsys (modified)"
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

The installed original BPR can already produce CPU recommendations:

```powershell
.\.venv\Scripts\python.exe scripts/recommend.py --model bpr --user "app:demo-new-account" --k 5
```

An unknown account with no preferences receives popularity fallback automatically. An exact user ID from the source training data receives BPR recommendations; do not associate application accounts with dataset users by matching display names.

This command verifies existing serving behavior. It does not activate the new hybrid until a content sidecar and validation selection report have been produced.

## 2. Locate the original prepared artifacts

Retrieve these files from the original saved Kaggle run, keeping their contents together:

```text
prepared/
  dataset.npz
  mappings.json
  catalog.json
  report.json
  train_reviews.jsonl
bpr/cpu/
  model_info.json
  weights.npz
```

The CPU release ZIP contains the BPR serving bundle, but it does **not** include all prepared data or TRAIN review documents. That ZIP alone is insufficient to rebuild review features or measure validation improvement.

Use the original prepared split associated with the trained weights. Do not run `prepare` again or regenerate ID mappings just to make the ratio look the same. The build/tune commands reject mismatched split fingerprints or ID orderings. The downloaded prepared_original.zip may contain only the four split files, without review text. Attach the same version of synnix/database2 to Kaggle: the recovery cell rebuilds TRAIN text into a new folder using the saved settings and accepts it only after the fingerprint and mappings match exactly. This does not retrain BPR. A changed dataset version can fail this check.

## 3. Package local source for Kaggle

After all local code changes are ready, run:

```powershell
.\.venv\Scripts\python.exe scripts/package_review_hybrid.py
```

This produces `dist/review_hybrid_code.zip`, with the source under `game-recsys-oop/`. It excludes `.git`, environments, caches, datasets, model artifacts and weights. `SOURCE_PACKAGE.json` records per-file checksums. Rebuild after later source edits with:

```powershell
.\.venv\Scripts\python.exe scripts/package_review_hybrid.py --force
```

Upload this **source-only ZIP** as a private Kaggle input. Separately attach the matching original prepared files and BPR CPU weights. Also attach the original database2 dataset when TRAIN review text must be recovered. The package does not fetch private artifacts for you.

## 4. Run the supplied Kaggle notebook

Import `tools/kaggle/review_hybrid.ipynb` into Kaggle, attach the inputs above (including database2 when review text is missing), enable Internet and choose **GPU T4 x2**. Run cells in order:

1. Extract the source package and verify its manifest. Set `SOURCE_ZIP` explicitly if there is more than one matching upload.
2. Install the declared optional text/train dependencies.
3. Edit `PREPARED` and `BPR` to the exact mounted original folders. Use a fresh `RUN` output name for each experiment.
4. If TRAIN text is absent, run recovery cell 3a using database2/processed/reviews.csv and interactions.parquet. It reads all preparation settings from the saved report and verifies the recovered fingerprint and mappings against the original split and BPR. Then check the TRAIN-review and BPR checksums before encoding.
5. Confirm both selected CUDA devices exist.
6. Encode up to **16 cleaned, deduplicated, balanced TRAIN reviews per game**, using the original pinned Qwen3-Embedding-4B revision. Both GPUs encode different batches with separate encoder copies.
7. Build the content sidecar from the existing prepared catalog and new review features.
8. Compare content weights `0, 0.1, 0.25, 0.5, 0.75, 1` on the same validation users/candidate catalog at K=10.
9. Optionally enable `RUN_TEXTBPR=True` to train a new TextBPR with the improved features. It is disabled by default; this optional trainer currently uses one GPU.
10. Smoke-check existing-user recommendations and the new-account favourite-game API.
11. Export `review_hybrid_cpu.zip` for local CPU serving.

The first suggested experiment uses `AGGREGATION='mean'`. To test `sentiment-concat`, use another fresh `RUN` path and compare the new result on the same validation protocol. Keep all held-out reviews outside feature preparation. The notebook never runs a final test or stops the session automatically.

The hybrid's primary selection metric is validation NDCG@10, followed by Recall@10 for a tie. Zero content weight is a valid outcome: it preserves the BPR baseline when the content addition does not help that validation sample. New metrics must come from your executed results; larger review limits or a new model do not guarantee improvement.

After downloading and checking the deployment ZIP, save the notebook outputs and manually stop the interactive Kaggle session when finished to release its GPUs.

## 5. Equivalent explicit commands

These commands run from the source repository on Kaggle or a machine containing the original artifacts. Replace all paths with real ones. The module path deliberately targets the preserved offline training CLI.

```bash
python -m src.models._array build-text-features \
  --data /path/to/original/prepared \
  --out /path/to/new/review_features \
  --model-name Qwen/Qwen3-Embedding-4B \
  --revision 5cf2132abc99cad020ac570b19d031efec650f2b \
  --devices cuda:0 cuda:1 --batch-size 2 --max-tokens 256 \
  --max-reviews-per-item 16 --selection balanced --selection-seed 42 \
  --clean-reviews --aggregation mean

python scripts/build_hybrid.py \
  --data /path/to/original/prepared --model-dir /path/to/original/bpr/cpu \
  --features /path/to/new/review_features --out /path/to/new/hybrid/content

python scripts/tune_hybrid.py \
  --data /path/to/original/prepared --model-dir /path/to/original/bpr/cpu \
  --content-dir /path/to/new/hybrid/content --out /path/to/new/hybrid/selection.json \
  --weights 0 0.1 0.25 0.5 0.75 1 --k 10 --max-users 2000 --seed 42
```

The tuning stage uses CPU calculations and may take time. The BPR model is reused; the GPU work is review encoding and, only if enabled, new TextBPR training.

## 6. Deploy the hybrid on the CPU laptop

The deployment ZIP contains only the original BPR CPU files, the new content sidecar and its matching validation selection report. It does not include raw/prepared data, Qwen weights or the intermediate review cache. Optional new TextBPR outputs are separate from this hybrid deployment ZIP.

Extract `review_hybrid_cpu.zip` at the root of this local repository. If original files already exist, compare their recorded hashes before replacing them; the original BPR bytes in the export should match the installed baseline. The resulting layout is:

```text
artifacts/models/
  bpr/cpu/
    model_info.json
    weights.npz
  hybrid/
    selection.json
    content/
      content_info.json
      content.npz
```

Use an exact source user ID for an existing trained profile:

```powershell
.\.venv\Scripts\python.exe scripts/recommend.py --model hybrid --user "EXACT_SOURCE_USER_ID" --k 10
```

A new application account can supply explicit favourite raw game IDs from the trained catalog:

```powershell
.\.venv\Scripts\python.exe scripts/recommend.py --model hybrid --user "app:new-account" --favorite-games "RAW_GAME_ID" --k 10
```

Replace placeholders with real IDs. `--extra-seen` supplies games that should be excluded; it does not mean that the account liked those games. Keep explicit favourites separate from reviewed/played history. A new account without a usable preference profile falls back to popularity.

CPU serving needs the installed NumPy dependency and these exported files. It does not load Qwen or retrain BPR. The validation selection is checked against the actual asset checksums, so do not mix a report from one experiment with another sidecar.

Favourite-game input is implemented in the CLI/model API. A new onboarding form for choosing favourites in the frontend has not been added by this model change; the UI owner can connect the API to that flow later.

## 7. Verify code without claiming new model accuracy

Run the focused unit checks from the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_review_selection.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_hybrid.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_source_package.py -v
```

These use small fixtures and verify behavior/provenance. They do not substitute for the original-data validation experiment on Kaggle.
