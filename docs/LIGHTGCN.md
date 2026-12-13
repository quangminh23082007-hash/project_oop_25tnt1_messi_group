# LightGCN on the existing game-review dataset

LightGCN is an additional model. Train new LightGCN weights while keeping the current dataset, exact saved split, BPR/TextBPR weights and earlier review/hybrid changes. No GitHub branch or release needs to change for this local work.

The implementation follows the user–game graph propagation and layer averaging described in the [original LightGCN paper](https://arxiv.org/abs/2002.02126). Recommendation quality must be measured on this project's data; the paper's improvements do not guarantee an improvement here.

## What needs training

- **LightGCN:** a new fit is required. BPR weights cannot simply be renamed into LightGCN weights.
- **Existing BPR:** remains usable as the baseline without retraining.
- **Existing TextBPR:** remains usable as trained. Retrain a new TextBPR only when evaluating changed review features.
- **Content hybrid:** can retain its content features when the mapping and split match, but a blend using a different base model needs its own validation selection. A weight selected for BPR must not be presented as selected for LightGCN.

## Dataset requirements

For LightGCN, the four files already downloaded in `prepared_original.zip` are sufficient:

```text
prepared_original/
  dataset.npz
  mappings.json
  catalog.json
  report.json
```

`train_reviews.jsonl`, raw `database2` files and Qwen are not required by LightGCN. The raw dataset remains useful for the separate review-feature recovery workflow. Reuse the exact saved 70/15/15 experiment rather than creating another split with the same ratio. The trainer keeps the saved user/game mapping and data fingerprint.

Only positive **TRAIN** pairs form undirected user–game edges. Explicit dislikes never become graph edges. Negative sampling and recommendation exclude **all observed TRAIN pairs**, including dislikes. Validation/test positives do not enter the graph, sampling history or learned user profiles. Validation selects the best checkpoint; test remains held back until settings are frozen.

The existing source-ID and random-split limitations still apply. LightGCN does not verify account identities or turn random-split metrics into evidence of future chronological performance.

## Prepare the code input

From PowerShell in the modified local repository:

```powershell
cd "E:\recsys (modified)"
.\.venv\Scripts\python.exe scripts/package_review_hybrid.py --out dist/lightgcn_code.zip
```

The packager includes the current code and notebook, with per-file checksums. It excludes trained weights, datasets, environments and Git history. Use `--force` only to rebuild that generated source ZIP after later local edits.

Upload `dist/lightgcn_code.zip` as a Kaggle input. Separately attach the saved four-file prepared split. The original BPR CPU folder is an optional third input for a fresh baseline comparison. A raw or Kaggle-expanded code ZIP is supported; the notebook copies verified files into a writable folder before installation.

## Train on Kaggle

Import `tools/kaggle/train_lightgcn.ipynb` and run its cells in order:

1. Verify and copy the source input.
2. Install the training extra.
3. Set `PREPARED`, optional `COMPARE_BPR`, and a fresh `RUN` name.
4. Verify the split, mappings, TRAIN/validation separation and optional BPR checksum.
5. Confirm the requested GPU exists.
6. Train LightGCN and wait for the cell to finish saving its CPU bundle and validation report.
7. Inspect the fresh validation report and run a serving smoke check.
8. Leave the final-test cell disabled until model settings are frozen.
9. Export and download `lightgcn_cpu.zip`.

The default settings are 64 factors, 2 propagation layers, learning rate 0.01, regularization 0.0001, up to 100 epochs, patience 10, batch size 32768, seed 42 and K=10. These are starting settings, not a claim of tuned performance. The validation sample is fixed at 2000 eligible users by default; training still uses the complete prepared TRAIN set. Set `VALIDATION_MAX_USERS=0` to evaluate all eligible validation users when time permits.

This LightGCN trainer uses one selected GPU. If Kaggle exposes two T4s, the second is not used by this training path. Existing dual-GPU Qwen encoding and BPR training code remain available separately.

The graph is sparse. To avoid propagating the full million-user graph for every ordinary minibatch, the trainer accumulates the sampled BPR gradients within groups. `GRAPH_UPDATES_PER_EPOCH=4` gives four full-graph propagation/optimizer groups per epoch. It preserves the LightGCN graph model and BPR objective, but uses a project-specific optimizer schedule. Epoch counts and batch sizes therefore are not directly comparable with the old BPR trainer. The schedule is recorded in the saved training metadata; this is not a claim to reproduce the paper's training experiment.

Increase layers, factors, graph updates or epochs only as a new validation experiment. More layers can make different users/items too similar, and larger factors increase memory. Early stopping restores the best validation checkpoint. The training command also keeps the two latest successful best-validation CPU exports under `checkpoints/`, with `best_checkpoint.json` pointing to the current best. These are portable inference checkpoints, not resumable Adam/graph training state. Keep the same evaluation users, K and full candidate catalog when comparing models. Do not tune using the final test result.

## Equivalent command

From the code repository on Kaggle, using the real mounted paths:

```bash
python scripts/train_lightgcn.py \
  --data /path/to/prepared_original \
  --out /kaggle/working/lightgcn_v1/lightgcn \
  --device cuda:0 --factors 64 --layers 2 \
  --epochs 100 --patience 10 --learning-rate 0.01 --reg 0.0001 \
  --graph-updates-per-epoch 4 --batch-size 32768 \
  --k 10 --eval-max-users 2000 --seed 42
```

Optionally add `--compare-bpr /path/to/original/bpr/cpu` for a fresh BPR comparison on the same validation cohort. The output folder must be new. The command does not replace old model files.

## Run the trained model on the CPU laptop

Download the notebook's `lightgcn_cpu.zip` and extract it at the modified repository root. Keep each experiment's files together and avoid overwriting an earlier LightGCN experiment accidentally. The export layout is:

```text
artifacts/models/lightgcn/
  cpu/
    model_info.json
    weights.npz
  validation.json
```

The CPU bundle stores final propagated user/item vectors. Serving performs their dot products with NumPy; it does not reconstruct the graph, import the text encoder or require a GPU. The ordinary local package installation is enough for serving:

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts/recommend.py --model lightgcn --user "EXACT_SOURCE_USER_ID" --k 10
```

Use an exact source user ID from the trained mapping. An unknown application account with no trained profile receives popularity fallback. Pass current application history through `--extra-seen` so already reviewed games stay excluded. The existing UI also offers LightGCN once its bundle has been installed.

New LightGCN weights and measured results are produced only after running training. Code/fixture tests and a serving smoke check do not establish a full-data metric improvement. Keep the old BPR/TextBPR baselines and each run's report for the final comparison.

## Compare or combine after training

`configs/benchmark_lightgcn.json` compares BPR, LightGCN and CornacMostPop using the same saved split. Its default local input is the existing `PREPARED/` directory, with validation and a fixed 2000-user sample. Install the optional benchmark extra if using Cornac. Run it only after the LightGCN export has been installed; the original benchmark configuration is unchanged.

If a content sidecar from the review/hybrid workflow is already available and has the same mapping/fingerprint, it can also be used with LightGCN. Select a **new** blend for that base model:

```powershell
.\.venv\Scripts\python.exe scripts/tune_hybrid.py --data PREPARED --model-dir artifacts/models/lightgcn/cpu --content-dir artifacts/models/hybrid/content --out artifacts/models/lightgcn/hybrid_selection.json
.\.venv\Scripts\python.exe scripts/recommend.py --model hybrid --model-dir artifacts/models/lightgcn/cpu --content-dir artifacts/models/hybrid/content --selection artifacts/models/lightgcn/hybrid_selection.json --user "EXACT_SOURCE_USER_ID" --k 10
```

The existing UI Hybrid option retains its BPR base; the LightGCN/content combination above is an explicit CLI/API experiment. Keep the old selection file for the old BPR base.
