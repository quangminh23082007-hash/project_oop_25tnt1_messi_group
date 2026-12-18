> Current recipe: attach `synnix/processed-gamedata`, keep its supplied split labels, filter positive TRAIN users with `min_user=3` / `min_item=2`, preserve retained ID order in a compact mapping, and use a fresh run. See [MODEL_HANDOFF_FULL_RETRAIN.md](MODEL_HANDOFF_FULL_RETRAIN.md) for the updated steps and all handoff files. The database2-only instructions below describe the earlier recipe.

# Complete retraining from database2 with two GPUs

Use `tools/kaggle/full_retrain_2gpu.ipynb` for a new full experiment. The workflow prepares genres and TRAIN review text, retrains BPR/TextBPR/LightGCN, builds content hybrids, selects on validation and exports CPU serving bundles. This replaces the need to manually recover old preparation files for the new run. Earlier saved models and notebooks remain available as historical baselines.

## Inputs

Attach the original `synnix/database2` Kaggle dataset and the current source package `dist/full_retrain_code.zip`. No old weights, `prepared_original.zip` or existing `train_reviews.jsonl` are required for fresh full retraining.

The expected dataset layout is:

```text
database2/processed/
  interactions.parquet
  games.parquet
  reviews.csv
```

The source interaction schema requires `game_id`, `recommended`, and `user_id` or `steamid`. Reviews require the same identity/game keys and `review` or `text`. Games require `game_id` and explicit `genres` or `genre`; store capabilities called `categories` are not silently treated as genre labels. JSON/Python-style label lists and Steam genre objects with `name`/`description` are normalized. Source files are never rewritten. Source hashes, schemas and available dataset version metadata are saved in the preparation report.

The complete review CSV is streamed through the existing SQLite preparation path. Text is emitted only for mapped TRAIN observations; held-out reviews never enter feature extraction. Missing source language stays `unknown`, and explicit recommendation labels come from interactions. There is no display-name-to-account identity inference. Source identity limitations remain recorded.

Default preparation uses all source users (`user_fraction=1.0`), seed 42, random pair split 70/15/15 and the existing train-only minimum-count settings. TRAIN positive, observed, validation and test counts are printed. A review cap of 16 limits encoded documents per game; it does not reduce interaction training to a small percentage. Empty TRAIN review joins, missing matching genres or missing eligible validation/test targets fail before expensive encoding.

## Create the source ZIP

From the local modified repository:

```powershell
cd "E:\recsys (modified)"
.\.venv\Scripts\python.exe scripts/package_review_hybrid.py --out dist/full_retrain_code.zip
```

For later source changes, rebuild that generated ZIP with `--force`. The ZIP includes source/configuration/notebooks and a checksum manifest, without raw data, model weights, environments or Git history.

## Run on Kaggle

1. Import `tools/kaggle/full_retrain_2gpu.ipynb`.
2. Attach `full_retrain_code.zip` and `synnix/database2`.
3. Enable Internet and select **GPU T4 x2**.
4. Run source verification and dependency installation.
5. Set the dataset path if automatic discovery is ambiguous. Choose a fresh output `RUN` name and inspect the loaded configuration.
6. Run the full workflow and wait for final validation/export completion.
7. Read `RUN/leaderboard.json` and `RUN/models/best_model.json`, download `full_retrain_cpu.zip`, and save the working outputs if retaining TRAIN text/checkpoints.

The notebook supports both raw ZIP and Kaggle-expanded source inputs. Code is copied into a writable folder before editable installation.

Qwen3-Embedding-4B uses two encoder replicas, one on each GPU. After encoding, model jobs are queued across two isolated GPU slots: TextBPR and BPR start independently, and LightGCN starts when a GPU becomes free. Each model trains on one GPU; concurrency uses both resources across models without claiming two-GPU training for each model. CPU preparation, validation, hybrid tuning and output saving remain CPU work. Overall speed depends on those stages and is not guaranteed to double.

BPR, TextBPR and LightGCN all start with fresh trainable weights and use the same prepared split/mapping. The text encoder stays frozen, and genres/review vectors contribute to content-based hybrid features. Validation uses one fixed user cohort and the same full eligible candidate catalog for fair comparisons. No existing trained result is relabelled as a new experiment.

## Running from the command line

The notebook runs the equivalent command using actual mounted paths:

```bash
python scripts/full_retrain.py \
  --dataset-dir /kaggle/input/your-database2/processed \
  --out /kaggle/working/full_retrain_v1 \
  --config configs/full_retrain_2gpu.json
```

All configuration is saved with the run. A new experiment should use a new output directory. `--resume` is restricted to compatible existing input/configuration and already completed phases; portable CPU weights are not resumable optimizer state. Partial outputs and logs remain available for inspection. If a preparation, feature-building or model stage stopped after writing partial files, choose a fresh run; `--resume` does not overwrite those files or recover an optimizer checkpoint.

## Files produced

The new derived data, including the missing text file, is created automatically:

```text
RUN/prepared/
  dataset.npz
  mappings.json
  catalog.json
  report.json
  normalized_games.jsonl
  train_reviews.jsonl
```

The run selection manifest is `RUN/models/best_model.json`; the leaderboard is `RUN/leaderboard.json`. `RUN/run_manifest.json` must report `status: complete` and a completed export before treating the run as finished.

The report contains `full_retrain_source` with hashes and schemas for all three source files, actual genre coverage and TRAIN review-text counts. The run also contains model folders, feature caches, logs/checkpoints, the validation leaderboard, selected-model manifest and `full_retrain_cpu.zip`.

Keep the working run if you want reusable TRAIN text and training evidence. In Kaggle use **Save Version > Quick Save > Advanced Settings > Save Output > Always save output when creating a Quick Save**, then verify the saved version includes `prepared/train_reviews.jsonl` before stopping the session. A CPU ZIP alone does not preserve that text. The CPU ZIP deliberately excludes raw/prepared data, intermediate Qwen caches and encoder weights because they are not needed to serve recommendations.

## Use the CPU export

Download the completed `full_retrain_cpu.zip`. Use a fresh copy of the modified repository or back up earlier `artifacts/models` files before extracting into the project root. The archive creates `artifacts/models/bpr/cpu`, `text_bpr/cpu`, `lightgcn/cpu`, shared content, hybrid selections and `best_model.json`. Run from that project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts/recommend.py --model best --user "EXACT_SOURCE_USER_ID" --k 10
```

The selected-model loader uses the validated export manifest. CPU serving requires the ordinary NumPy dependency and the exported assets, without a GPU or Qwen. Keep source dataset identities distinct from real application accounts; unknown users receive popularity fallback.

The optional final-test cell stays disabled by default. Once model settings and validation selection are accepted, enable it once, or run:

```bash
python scripts/full_retrain.py --out /kaggle/working/full_retrain_v1 --final-test-only
```

This evaluates only the frozen selected model and popularity on test, refuses to overwrite an existing test result, and refreshes the CPU archive to include `final_test.json`. Download the refreshed ZIP afterward.

Test results from fixtures do not establish an improvement on the full dataset. Real metrics appear only after the Kaggle run completes. Select using validation, keep final test held back until settings are frozen, and never tune repeatedly against test results. After saving and verifying completed outputs, stop the interactive Kaggle session to release its GPUs.
