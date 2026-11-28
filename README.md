# CatPro-CL: Category-Prototype Alignment for Cold-Start Session-Based Recommendation via Contrastive Learning

## Resubmission release (`v2.0-resubmission`)

This release accompanies the revised manuscript *Category-Prototype Transfer for Simulated Item Cold-Start in Session-Based Recommendation Under Restricted Side Information* (IEEE Access, manuscript Access-2026-44737). The public commit `d81d8b7` of the original submission did not run (wrong import paths) and contained no result files. This release fixes both and adds everything that Section V of the manuscript lists.

| Item (manuscript Section V; Supplementary Material, Section S12) | Where |
|---|---|
| CatPro-CL and baseline code with corrected import paths; run and checkpoint names that encode λ, ρ, σ, the partition seed and the model seed | `catprocl/`, `baselines/`, `catprocl/run_meta.py` |
| Preprocessing, with the fixed Yoochoose 1/64 category mapping, and the validation-cold protocol (VCP) builder | `preprocessing/`, `preprocessing/build_vcp.py` |
| Cold-item lists of the development split (seed 42) and of the ten partitions (seeds 101–110): field `cold_items` of each `meta.json` | `artifacts/partitions/<dataset>/<split>/meta.json`, `artifacts/partitions/SHA256SUMS`; partition hashes in `revision/g3/partitions/partition_hashes.csv` |
| Tie-aware evaluator (Section IV-D) with its 12 unit tests (70 tests in total) | `evaluation/evaluator.py`, `tests/test_tieaware.py`, `tests/` |
| Evaluation and selection protocol in three versions | `revision/protocol.md` at commits `5b63c40` (v1), `4fddf49` (v2, before any selection run) and `dd8f2ce` (v3, locked configurations, before the partitions were generated); `revision/locked_config.json`; summary in `revision/PROTOCOL_LOCKS.md` |
| Selection and statistics tables | `revision/g3/selection/`, `revision/g3/stats/`, `revision/g3/analysis/` |
| Run manifest, with one result file (or one result folder for the re-evaluations of archived checkpoints) per run | `revision/runs_manifest.csv` (columns `release_file`, `release_sha256`) and `artifacts/results/` |
| G3 tooling (partitions, task generation, selection, statistics) | `tools/g3/` (see `tools/g3/README.md`) |

**Corrected pipeline.** The default options follow the original code path, which produced the development-split numbers. The ten-partition results use the corrected pipeline, enabled by explicit options:
- category ids shifted by one (`--cat_offset`);
- one checkpoint-selection rule for every method (`--ckpt_rule corrected`);
- mixed precision disabled (`--use_amp false`);
- no inference-time perturbation (`--perturbation_std 0`).

Example, CatPro-CL on CellPhones, partition 101, model seed 11 (the `command` column of the manifest lists every run):

```bash
python catprocl/train.py --config configs/catprocl_cellphones_a11.yaml \
  --data_dir <data>/amazon_cellphones_unified/cold_20_p101 --ablation A11 --seed 11 \
  --lambda_proto 0.1 --mask_prob 0.5 --perturbation_std 0 --use_amp false \
  --cat_offset --ckpt_rule corrected --output_dir <out> --checkpoint_dir <ckpt>
```

**Configurations selected on the validation-cold protocol** (`revision/locked_config.json`): (λ, ρ) = (0.30, 0.50) on RetailRocket and Diginetica, (0.50, 0.50) on Yoochoose 1/64 and (0.10, 0.50) on CellPhones. The values λ = 0.5, ρ = 0.05 used below are the former operating point of the development analyses.

**Tests.** `python tools/run_tests.py` (standard library runner; the evaluator tests need NumPy and PyTorch).

**Data.** The raw datasets are not redistributed. Build the unified bases with the scripts below. `tools/g3/make_partitions.py` regenerates the partitions from `revision/locked_config.json`; their files can be checked against `revision/g3/partitions/partition_hashes.csv`.

---

---

## Overview

CatPro-CL addresses the cold-start problem in session-based recommendation. Cold items here are designated train-excluded items: retained catalogue items whose interactions are removed from training and validation (they appear only as test targets). Standard session graph models have no learned embedding for them. Our approach:

1. **SR-GNN backbone** — models each session as a directed graph with a gated GNN
2. **EMA Category Prototype Bank** — maintains one prototype vector per item category, updated online with momentum 0.99
3. **Item-Prototype InfoNCE loss** — aligns warm item embeddings toward their category prototypes during training (temperature τ = 0.1)
4. **Prototype Simulation Masking (PSM)** — during training, randomly replaces a warm target's embedding with its category prototype (probability ρ = 0.05, restricted to categories containing cold items), so the model learns to score prototype-represented cold items correctly
5. **Cold inference** — at test time, substitutes cold item embeddings with their category prototype

The former development operating point was λ = 0.5, ρ = 0.05, τ = 0.1; see "Resubmission release" above for the configurations selected on the validation-cold protocol.

---

## Requirements

```bash
# Python 3.10+, CUDA 12.x recommended
pip install -r requirements.txt

# Install PyTorch separately (match your CUDA version):
# https://pytorch.org/get-started/locally/
# e.g. pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
```

---

## Datasets

We use four datasets: **RetailRocket**, **Diginetica**, **Yoochoose 1/64**, and **Amazon CellPhones**.

### Download raw data

| Dataset | Source |
|---|---|
| RetailRocket | [Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) |
| Diginetica | [CIKM Cup 2016](https://cikm2016.cs.iupui.edu/cikm-cup/) |
| Yoochoose | [RecSys 2015 Challenge](https://recsys.acm.org/recsys15/challenge/) |
| Amazon CellPhones | [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) |

### Preprocess

```bash
bash prepare_datasets.sh both

# Or individually:
python preprocessing/preprocess_retailrocket.py   --input_dir ~/data/raw/retailrocket --output_dir ~/data/retailrocket_unified
python preprocessing/preprocess_diginetica.py     --input_dir ~/data/raw/diginetica   --output_dir ~/data/diginetica_unified
python preprocessing/preprocess_yoochoose.py      --input_dir ~/data/raw/yoochoose    --output_dir ~/data/yoochoose_unified
python preprocessing/preprocess_amazon_cellphones.py \
    --review_file ~/data/raw/cellphones/Cell_Phones_and_Accessories_5.json.gz \
    --meta_file   ~/data/raw/cellphones/meta_Cell_Phones_and_Accessories.json.gz \
    --output_dir  ~/data/amazon_cellphones_unified

# Submitted layout (partition seed 42 → cold_20/):
python preprocessing/cold_start_split.py --data_dir ~/data/retailrocket_unified --ratios 20 --legacy_dirname
# New partitions (revision): writes cold_20_p{seed}/
python preprocessing/cold_start_split.py --data_dir ~/data/retailrocket_unified --ratios 20 --seed 7
python preprocessing/sanity_check.py --data_dir ~/data/retailrocket_unified/cold_20
```

### Data format

Each `cold_NN/` directory contains 7 files:

```
sessions_train.txt   # one session per line, space-separated item ids, last id = target
sessions_val.txt
sessions_test.txt
item2cat.json        # {item_id: cat_id}
cat2items.json       # {cat_id: [item_ids]}
cat_parent.json      # {cat_id: parent_cat_id}
meta.json            # dataset statistics
```

Cold items are **non-leaking**: they are removed from all training/validation sessions and appear only as prediction targets in the test set.

Yoochoose: the non-numeric category string (`S`) is mapped to an integer with a deterministic
sha256-based id (`--cat_map sha256`, default). The legacy `--cat_map hash` used Python `hash()`,
which depends on `PYTHONHASHSEED`.

---

## Training

All hyperparameters come from the YAML config. No script edits needed.

```bash
# CatPro-CL full model — single seed
python catprocl/train.py \
    --config configs/catprocl_retailrocket_a11.yaml \
    --ablation A11 --seed 42   # A11 = CatPro-CL full model

# Override hyperparameters
python catprocl/train.py \
    --config configs/catprocl_diginetica_a11.yaml \
    --ablation A11 --seed 0 \
    --lambda_proto 0.5 --mask_prob 0.05 --temperature 0.1 \
    --output_dir ~/results/diginetica

# Plain SR-GNN baseline
python catprocl/train.py \
    --config configs/catprocl_retailrocket_a11.yaml \
    --ablation A1 --seed 42

# 5-seed sweep (seeds 42, 0, 1, 2, 3)
bash scripts/run_catprocl_5seeds.sh
```

### Revision-branch flags (all off by default = submitted behaviour)

| Flag | Scripts | Effect |
|---|---|---|
| `--cat_offset` | `train.py`, `m2trec.py`, `letitgo.py` | Shifts 0-based category ids by +1 at load time (RetailRocket Full only); checks 1 ≤ id ≤ n_cats. Marks the run `branch=corrected` |
| `--skip_test` | same | No test metric is computed or written (validation-only runs) |
| `--deterministic` | same | `torch.use_deterministic_algorithms(True)`, cuDNN deterministic, `CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| `--partition_seed` | same | Partition seed for the run name (default: from `cold_NN_p{seed}`, else 42) |
| `--checkpoint_dir` / `--ckpt_out` | `m2trec.py`, `letitgo.py` | Save the best checkpoint (`train.py` always saves) |
| `--ckpt_rule {legacy,corrected}` | `train.py`, `m2trec.py`, `letitgo.py` | `legacy` (default): original checkpoint selection. `corrected`: common rule — tie-aware expected HR@20 on validation queries with a warm target, every cold candidate removed, strict improvement, patience from the config (5); then a full-catalogue tie-aware evaluation (σ = 0, cold scores broadcast per category) of the selected checkpoint (`val_at_best` + per-query `.npz`). Requires `--cat_offset` (and `--perturbation_std 0` in `train.py`). LetItGo: the cold vector of category c is the row `cat_emb[c] + δ` of its lowest-id cold item (cold δ are identical within a category, plan v4 S12); JSON key `cold_vector` |
| `--use_amp {true,false}` | `train.py` | Overrides the config; when the config has no `use_amp` key the corrected branch defaults to `false` |

Checkpoints are named `{dataset}_{method}_{branch}_l{λ}_r{ρ}_s{σ}_p{partition_seed}_m{model_seed}_best.pt`
(corrected-branch M2TRec: `mp{mask_prob}_lm{λ_mask}` instead of `l…_r…`; LetItGo: `l` = λ_delta, `r` = 0.00,
both branches; validation-cold runs:
`p` = `vcp4242`) and never overwrite an existing file. Every result JSON carries `branch`,
`data_hash` (+ `data_hash_full`), `use_amp`, `ckpt_rule`, `evaluator_version`, `protocol_version`,
`commit` and `train_commit`; check it with `python tools/check_run.py <result.json>`.

Validation-cold protocol (VCP) directory, built next to the development split (never overwrites,
never writes into the source):

```bash
python preprocessing/build_vcp.py --src_dir ~/data/retailrocket_unified/cold_20 \
    --out_dir ~/data/retailrocket_unified/vcp      # C_val seed 4242; sessions_test.txt is empty
```

Tests (no pytest needed): `python tools/run_tests.py` (CPU only).

**Graph cache**: on first run, `data_loader.py` builds a session-graph cache under `data_dir/cache/` (~5–10 min). Subsequent runs load it in seconds.

---

## Baselines

```bash
python baselines/popularity.py  --data_dir ~/data/retailrocket_unified/cold_20 --output_dir ~/results/baselines --dataset retailrocket --seed 42
python baselines/content_knn.py --data_dir ~/data/retailrocket_unified/cold_20 --output_dir ~/results/baselines --dataset retailrocket --seed 42
python baselines/gcegnn.py      --data_dir ~/data/retailrocket_unified/cold_20 --output_dir ~/results/baselines --dataset retailrocket --seed 42
python baselines/m2trec.py      --data_dir ~/data/retailrocket_unified/cold_20 --output_dir ~/results/baselines --dataset retailrocket --seed 42
python baselines/letitgo.py     --data_dir ~/data/retailrocket_unified/cold_20 --output_dir ~/results/baselines --dataset retailrocket --seed 42

bash scripts/run_baselines_5seeds.sh
```

---

## Evaluation

Evaluation is **full-ranking** (scores over all ~45k items, no sampled negatives).
Metrics: **HR@10, HR@20, MRR@10, MRR@20** — reported separately for **Overall** and **Cold** sessions.
Development-split results use five model seeds (42, 0, 1, 2, 3); the main results use ten cold-item partitions (partition seeds 101–110, model seed 10 + p); standard deviations are sample standard deviations (ddof = 1).

```bash
python scripts/aggregate_results.py
python scripts/report_results.py
python scripts/validate_paper_numbers.py
```

---

## Ablation Study

```bash
bash scripts/run_ablation_components.sh
python scripts/collect_ablation_results.py
```

| `--ablation` | Description |
|---|---|
| `A11` | CatPro-CL full model (EMA bank + InfoNCE + PSM + cold inference) |
| `A1` | Plain SR-GNN backbone only |
| `A4` | + EMA prototype bank + InfoNCE (no cold inference) |
| `A7` | A4 + cold inference at eval |

---

## Repository Structure

```
CatPro-CL/
├── catprocl/
│   ├── model.py                # SR-GNN backbone
│   ├── prototype_bank.py       # EMA category prototype bank
│   ├── losses.py               # InfoNCE + rec loss
│   ├── cold_inference.py       # Cold item embedding substitution
│   ├── data_loader.py          # Dataloader + graph cache
│   ├── dataset.py              # SessionGraphDataset
│   ├── train.py                # Training entrypoint
│   └── ablation/               # Variant modules
├── baselines/
├── preprocessing/
├── evaluation/
│   └── evaluator.py            # Full-ranking HR@k / MRR@k
├── configs/
│   └── ablation_components/
├── scripts/
├── prepare_datasets.sh
└── requirements.txt
```

---

## License

Released under the MIT License (see `LICENSE`).
