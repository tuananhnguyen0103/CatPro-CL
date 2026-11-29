# Analyses added after the internal review of 2026-11-29

This folder holds the analyses of the last revision round: the cold-first controls of Table 6, the SessCat CategoryHit of Table 5, the random-within-category expected value (B7), the warm-loss decomposition of Table 8 (B3) and the Yoochoose 1/64 label check (B8). `results/` holds the values the manuscript reports. The decision rule for the cold-first controls was committed before they were computed: `../B1_coldfirst_rule.md`.

## Rebuild Table 6 (cold-first rows) and Table 5 (SessCat CategoryHit) with one command

```bash
python revision/g3/review_2026-11-29/scripts/coldfirst_controls.py --data-root <data> --out <out>
```

- Runs on CPU in about 3 minutes on the authors' server. It needs Python 3.10 and numpy (`requirements.txt`), with no GPU, no trained model and no per-query dump.
- It imports only `evaluation/tieaware.py` from this release.
- `<out>/coldfirst_tables.md` lists, per dataset:
  - the two cold-first rows of Table 6 and the CatPro-CL S-Cold row: Cold HR@20, Overall HR@20, Cold MRR@20, the paired difference in Cold HR@20 with its 95% t-interval, and k/10;
  - SessCat CategoryHit@1/5/20 of Table 5, with the CatPop prior beside it.
- The CSV files in `<out>` have the same columns and rows as the files in `results/`. On the authors' partition folders, every file is byte-identical (acceptance test, row 9 of `RELEASE_MANIFEST.md`). Two text columns depend on the local setup: `ckpt_path`/`source` of the heuristic rows name the data folder, and `numpy_version` of `b1_coldfirst_stats.csv` records the local numpy.
- Options:
  - `--datasets` and `--partitions` restrict the run. The paired statistics and the decision need all ten partitions.
  - `--check-dumps <dir>` compares the per-query dumps of `tools/g3/dump_partition.py` with the partition files. The dumps are not released.

**Inputs.** `<data>` holds `<dataset>_unified/cold_20_p101/` … `cold_20_p110/` for `retailrocket`, `diginetica`, `yoochoose` and `amazon_cellphones`.

1. Build these folders from the public datasets with `preprocessing/` (see `docs/USAGE.md`):
   - `python preprocessing/preprocess_<dataset>.py ...`;
   - then `python preprocessing/cold_start_split.py --data_dir <data>/<dataset>_unified --ratios 20 --seed 1xx` for 1xx = 101 … 110 (as called by `tools/g3/make_partitions.py`).
2. The released cold-item lists are `artifacts/partitions/<dataset>/p1xx/meta.json` (field `cold_items`; checksums in `artifacts/partitions/SHA256SUMS`).
3. The script reads four files per folder:
   - `sessions_train.txt`: category target counts (category of the last item of each training session) and item popularity;
   - `sessions_test.txt`: prefix = session without its last item, target = last item;
   - `meta.json`: `n_items` and `cold_items`;
   - `item2cat.json`.
4. It takes the targets, the cold flags and the target categories from these files. For each folder it checks two things:
   - `cold_items` equals the released list;
   - the SHA-256 of these four files equals the `data_files_sha256` recorded in the CatPro-CL run file of that partition.

   If either check fails, the script still writes its outputs, lists the failure in `coldfirst_checks.json` and exits with code 1. A folder built differently from the authors' folders is therefore detected, not silently used.

The script also reads these files of this release:
- **CatPro-CL S-Cold per-partition values:** the run files `artifacts/results/<run>.json`, found through `revision/runs_manifest.csv` (E4, A11, `criteria=S-Cold`, `role=main`; the SHA-256 of each file is checked against the manifest).
- **Consistency checks only:** `revision/g3/analysis/partition_e3_per_seed.csv` (CatPop, SessCat and CatPop-Rand must equal it), `partition_e2_catpop_prior.csv` (CatPop prior CategoryHit, and the E2 reference columns of B7) and `revision/g3/stats/stats_secondary.csv`.

## The analyses

| Analysis | What it is | Script | Inputs | Results |
|---|---|---|---|---|
| **B1** Cold-first controls (Table 6) | Two training-free rules over the full catalogue: **CatPop-ColdFirst** orders categories like CatPop (training-target category counts); **SessCat-ColdFirst** orders them like SessCat (category frequency in the session prefix, ties by CatPop; no categorised prefix item → CatPop-ColdFirst). Inside a category, every cold item ranks before every warm item, the cold items tie, and warm items keep the CatPop item-popularity order. Tie-aware expected HR@K and MRR@K with optimistic and pessimistic bounds; paired difference CatPro-CL S-Cold − control over the ten partitions (95% t-interval, k/10) and the decision of `../B1_coldfirst_rule.md`. | `coldfirst_controls.py` | partition files; CatPro-CL run files | `b1_partition_coldfirst_per_seed.csv`, `b1_partition_coldfirst_summary.csv`, `b1_coldfirst_stats.csv`, `b1_decision.csv` |
| **B1** SessCat CategoryHit@K (Table 5) | Probability that the target category is among the top-K categories when the categories (those that own at least one item) are ranked by (prefix count, training-target count). Tie-aware expected value (K − g)/(e + 1) with optimistic and pessimistic bounds, the definition of the E2 analysis. Query set: cold queries whose target has a category (all cold queries on the ten partitions). The CatPop prior is recomputed beside it. | `coldfirst_controls.py` | partition files | `b1_sesscat_cathit_per_partition.csv`, `b1_sesscat_cathit_summary.csv` |
| **B1** Tie sensitivity | Cold HR@20 of the two controls when categories with equal keys are put in a uniformly random order as whole blocks, instead of one merged key level (exact expectation). | `coldfirst_controls.py` | partition files | `b1_tie_sensitivity.csv` |
| **B7** Random within the predicted category, CatPop order | RWPC with the CatPop category order: the bounds of Table 5 (tied categories after or before the target category), the expected value with the tied categories merged into one random block (= CatPop-Rand), and the exact expected value under a uniformly random block order. `b7_precision.py` prints the largest gaps between them. | `coldfirst_controls.py`, `b7_precision.py` | partition files | `b7_rwpc_prior_per_partition.csv`, `b7_rwpc_prior_summary.csv` |
| **B3** Warm-loss decomposition (Table 8) | Gap = Sf − Cf split into competition (Cm − Cf), representation (Sm − Cm) and SR-GNN competition (Sm − Sf), with SR-GNN scored under the same condition (S = SR-GNN, C = CatPro-CL, f = full catalogue, m = cold candidates removed; warm queries). | `b3_check.py` | `revision/g3/analysis/partition_e9_decomposition_per_seed.csv` (in this release) | `b3_decomp_per_partition.csv`, `b3_decomp_summary.csv`, `b3_checks.json` |
| **B8** Yoochoose 1/64 labels | Items whose category label changes or disappears when it is taken from the clicks of training sessions only, and the number of test and cold test queries per partition whose target is such an item. | `b8_yoochoose_labels.py` | raw Yoochoose click file; `<data>/yoochoose_unified/` | `b8_relabelled_items.csv`, `b8_partition_counts.csv`, `b8_summary.json` |
| **B8** σ = 0.05 values of Yoochoose 1/64 | How the three CatPro-CL Cold HR@20 values at σ = 0.05 (5.05 / 5.03 / 6.28) relate. | — (see below) | — | `b8_yoochoose_sigma_reconcile.csv`, `b8_yoochoose_sigma_summary.json` |

**B3.** `python revision/g3/review_2026-11-29/scripts/b3_check.py` takes every Table 8 quantity from `revision/g3/analysis/partition_e9_decomposition_per_seed.csv`, which is part of this release. That file gives the four warm HR@20 values Sf, Sm, Cf and Cm per partition. The script checks the nine Table 8 columns of `b3_decomp_per_partition.csv` (the four warm HR@20 values, the gap and its four parts) in every row, and their means and SDs in `b3_decomp_summary.csv`. It also shows that the SR-GNN competition term is 0 in every row. The columns that count queries (`n_warm`, `frac_warm_cold_above_target_*`, `n_warm_queries_srgnn_hr_changed`) need the per-query dumps, which are not released. On the authors' server, the B3 files were computed from those dumps by `b3_decomp.py` (tag `v2.0-resubmission`, same folder).

**B8.** This analysis needs the raw Yoochoose click file `yoochoose-clicks.dat` of the RecSys Challenge 2015. The file is not redistributed. Either the full file or the 1/64 subset that `preprocessing/preprocess_yoochoose.py` reads will do: the script tries both and uses the one that reproduces `<data>/yoochoose_unified/`.

```bash
python revision/g3/review_2026-11-29/scripts/b8_yoochoose_labels.py --raw-clicks <path>/yoochoose-clicks.dat --data-root <data> --out <out>
```

The σ = 0.05 reconciliation (`b8_yoochoose_sigma_*`) was computed on the authors' server from three sources, none of which is part of this release:
- the checkpoint map and run files of the development split;
- a re-evaluation of the archived checkpoints with 10 noise draws;
- the result files of the originally submitted grid.

Its script is `b8_sigma_reconcile.py` at tag `v2.0-resubmission`. Only its results are included.

## Result files (`results/`)

All are CSV or JSON outputs.

The columns `ckpt_path`, `source` and `run_json` record paths on the authors' server, as provenance. Each file is covered as follows:
- the `b1_*.csv` and `b7_*.csv` files are rebuilt by `coldfirst_controls.py`;
- `b8_relabelled_items.csv`, `b8_partition_counts.csv` and `b8_summary.json` are rebuilt by `b8_yoochoose_labels.py`;
- the B3 files are checked by `b3_check.py`;
- `b8_yoochoose_sigma_*`, `b1_b7_checks.json` and `b3_checks.json` are records of the server runs. `b1_b7_checks.json` holds the checks of the original B1 run, which used the dumps; a new run of `coldfirst_controls.py` writes its own checks to `coldfirst_checks.json`.

| File | Content |
|---|---|
| `b1_partition_coldfirst_per_seed.csv` | per partition: CatPop, SessCat (reproduced), CatPop-ColdFirst, SessCat-ColdFirst, CatPro-CL S-Cold; HR@10/20, MRR@10/20 and bounds, Overall / Warm / Cold |
| `b1_partition_coldfirst_summary.csv` | mean and sample SD over the ten partitions |
| `b1_coldfirst_stats.csv` | paired differences CatPro-CL S-Cold − control (Cold HR@20, HR@20, Cold MRR@20): mean, SD, 95% t-interval, min, max, k/10 |
| `b1_decision.csv` | outcome of the decision rule per dataset and control |
| `b1_sesscat_cathit_per_partition.csv`, `b1_sesscat_cathit_summary.csv` | SessCat and CatPop-prior CategoryHit@1/5/10/20, three tie policies |
| `b1_tie_sensitivity.csv` | block-random tie order of the controls |
| `b1_b7_checks.json` | checks of the original run (dump consistency, E3 reproduction, brute force) |
| `b7_rwpc_prior_per_partition.csv`, `b7_rwpc_prior_summary.csv` | B7 |
| `b3_decomp_per_partition.csv`, `b3_decomp_summary.csv`, `b3_checks.json` | B3 |
| `b8_relabelled_items.csv`, `b8_partition_counts.csv`, `b8_summary.json` | B8 |
| `b8_yoochoose_sigma_reconcile.csv`, `b8_yoochoose_sigma_summary.json` | B8, σ = 0.05 values |

## Checks run by `coldfirst_controls.py`

The checks are written to `coldfirst_checks.json`; the exit code is 1 if any fails.
- CatPop, SessCat and CatPop-Rand per partition equal `revision/g3/analysis/partition_e3_per_seed.csv`, every metric; so does the CatPro-CL S-Cold row read from its run file.
- The CatPop prior CategoryHit equals `partition_e2_catpop_prior.csv`.
- The paired statistics of CatPro-CL − CatPop and − SessCat equal `revision/g3/stats/stats_secondary.csv`.
- For every cold target of CatPop-ColdFirst, an analytic check holds:
  - g = the number of items in strictly higher categories;
  - e + 1 = the number of cold items at the target's level.
- A brute-force check uses dense lexicographic scores, counted with `tieaware.counts_from_scores`, on 200 random queries and 200 random cold queries per partition, for each of the five rules.
- The block-random expectation equals a full permutation enumeration (300 random cases).
- Two input checks hold:
  - no cold item occurs in `sessions_train.txt`;
  - every item has a category.

## Round-2 analyses (supervisor review of 2026-11-29, round 2): Yoochoose 1/64 labels

`results/round2/` holds the results of two sensitivity analyses of the Yoochoose 1/64 main comparison (Supplementary Material, Section S4). Both concern the 39 items whose category label changes, or disappears, when labels are taken from training clicks only (`results/b8_relabelled_items.csv`).

| Files | Analysis | Rerun needs |
|---|---|---|
| `b1v2_*` | Cold HR@20 of CatPro-CL (S-Cold), the tuned fallback, CatPop-ColdFirst and SessCat-ColdFirst on the cold test queries whose target is not one of the 39 items. The decision rule was committed before the paired statistics: `../B1v2_yoochoose_unaffected_rule.md` (commit 1d3f61c). | the per-query score files of the ten-partition runs (not released) |
| `b8relabel_*` | Inference-only re-scoring of CatPro-CL and the fallback with training-period labels; trained weights unchanged. The training-free controls are re-run with the same labels. | the ten-partition checkpoints (not released) |

The labels also shaped training. Retraining with training-period labels was not done.

