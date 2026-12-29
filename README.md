# CatPro-CL: Category-Prototype Transfer for Simulated Item Cold-Start in Session-Based Recommendation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24646026.svg)](https://doi.org/10.5281/zenodo.24646026)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)
![Tests](https://img.shields.io/badge/tests-70%20passed-brightgreen.svg)

This repository holds the code, evaluation protocol, cold-item partitions and per-run results of the paper:

> T. H. Nguyen, T. A. Nguyen Duc and V.-H. Nguyen, "Category-Prototype Transfer for Simulated Item Cold-Start in Session-Based Recommendation Under Restricted Side Information," accepted for publication in *IEEE Access* (manuscript Access-2026-63863; first submitted as Access-2026-44737).

Release **`v2.0.1-resubmission`** is the exact state used for the revised manuscript that was peer reviewed. Release **`v2.0.2`** adds the result files of one analysis made after acceptance (PSM alone at the final setting, Section IV-H; see `revision/postaccept/PA1_psm_only_rho050/`) and changes nothing else in the code or the results. The releases are archived on Zenodo; the concept DOI [10.5281/zenodo.24646026](https://doi.org/10.5281/zenodo.24646026) resolves to the latest version, and `v2.0-resubmission` is [10.5281/zenodo.24646027](https://doi.org/10.5281/zenodo.24646027). Every number of the main comparison can be recomputed from the files in this repository with one command and no GPU (see [Verify the paper's numbers](#verify-the-papers-numbers)).

## The setting and the method

*Simulated train-excluded item cold-start.* Designated cold items are absent from the training and validation sessions but occur in the complete log. The only side information is one flat category label per item.

CatPro-CL extends SR-GNN with four parts:
- an exponential-moving-average **category prototype bank**;
- an **item–prototype InfoNCE** loss that aligns warm item representations with their prototypes;
- **Prototype Simulation Masking (PSM)**, which trains the recommendation loss on prototype-valued targets;
- **prototype-based cold inference**, which scores every cold item through its category prototype.

All cold items of one category therefore share one score: the cold-start ability is **category-level**.

<p align="center"><img src="docs/architecture.png" width="420" alt="CatPro-CL architecture"></p>

## Main results (ten partitions)

Ten cold-item partitions per dataset (partition seeds 101–110, model seed 10 + p). Both methods were tuned on a validation-cold protocol (20 and 9 configurations) that was locked before the partitions were drawn. The values below are Cold HR@20 (%), mean ± sample SD over the partitions.

| Dataset | CatPro-CL (S-Cold) | M2TRec-style fallback (tuned) | Δ (pp) | 95% CI | k/10 | Holm p |
|---|---|---|---|---|---|---|
| RetailRocket | 44.89 ± 0.67 | 37.26 ± 0.62 | +7.63 | [7.06, 8.19] | 10/10 | 0.0078 |
| Diginetica | 42.73 ± 0.86 | 30.48 ± 1.69 | +12.25 | [11.19, 13.31] | 10/10 | 0.0078 |
| Yoochoose 1/64 | 7.49 ± 1.05 | 5.04 ± 2.39 | +2.44 | [0.54, 4.34] | 8/10 | 0.0195 |
| CellPhones | 1.81 ± 0.67 | 0.69 ± 0.22 | +1.12 | [0.60, 1.64] | 10/10 | 0.0078 |

The paper also reports the limits of this result:
- The Overall cost is large. Overall HR@20 is 39.9 / 32.6 / 59.2 / 58.1% of untuned SR-GNN.
- A training-free control is close. SessCat-ColdFirst ranks categories by their frequency in the session and places their cold items first; it comes within 1.6 pp of CatPro-CL on RetailRocket and Diginetica, and it is higher on Yoochoose 1/64 and CellPhones. The decision rule for this comparison was fixed before the control was computed: `revision/g3/B1_coldfirst_rule.md`.
- CellPhones is a boundary case at a very low absolute level.

## Verify the paper's numbers

```bash
python tools/verify_release.py
```

The script uses the Python standard library only. In about one second it:
1. checks the SHA-256 of the 44 released cold-item partition files;
2. checks that each of the 380 per-partition values of Supplementary Table S7 equals the test metric stored in its run file;
3. recomputes Table 3 from the raw run files (mean difference, 95% t-interval, k/10, exact Wilcoxon signed-rank test with Holm correction);
4. checks that the three protocol versions are in the git history.

## What is in this release

| Item (paper Section V, Supplementary S12) | Where |
|---|---|
| CatPro-CL and baseline code, corrected import paths; run names encode λ, ρ, σ, partition seed and model seed | `catprocl/`, `baselines/`, `catprocl/run_meta.py` |
| Tie-aware evaluator (expected HR@K and MRR@K with optimistic and pessimistic bounds) and its 12 unit tests; 70 tests in total | `evaluation/evaluator.py`, `tests/`, log `revision/tests_log_2026-11-29.txt` |
| Preprocessing, the validation-cold protocol builder, partition generation | `preprocessing/`, `preprocessing/build_vcp.py`, `tools/g3/make_partitions.py` |
| Evaluation and selection protocol, three locked versions | `revision/protocol.md`, `revision/locked_config.json`, `revision/PROTOCOL_LOCKS.md` |
| Configuration selection (Supplementary Table S4) and statistics (Table 3, Table S7) | `revision/g3/selection/`, `revision/g3/stats/` |
| Cold-item lists of the development split and of the ten partitions, with checksums | `artifacts/partitions/`, `revision/g3/partitions/partition_hashes.csv` |
| One result file or folder per run (1,551 runs of the revision and 40 post-acceptance runs) | `artifacts/results/`, indexed by `revision/runs_manifest.csv` |
| Analyses added in the last revision round (cold-first controls, warm-loss decomposition, random-within-category control, Yoochoose labels) | `revision/g3/review_2026-11-29/` |
| PSM alone at (λ, ρ) = (0, 0.50) on the ten partitions (Section IV-H; post hoc, after acceptance) | `revision/postaccept/PA1_psm_only_rho050/` |
| Item-by-item map of this release | `RELEASE_MANIFEST.md` |

## Protocol timeline

The protocol was fixed in steps, and each step is a commit made before the results it governs:

| Commit | Date (UTC) | Locked before |
|---|---|---|
| `5b63c40` | 2026-11-06 | protocol v1: every run of the corrected pipeline |
| `4fddf49` | 2026-11-06 | protocol v2: every selection run on the validation-cold protocol |
| `dd8f2ce` | 2026-11-08 | protocol v3 and `locked_config.json`: generation of the ten partitions |
| `ca4f16f` | 2026-11-29 | decision rule for the cold-first controls, before they were computed |

`git log -- revision/protocol.md revision/locked_config.json` lists the protocol commits.

## Quick start

```bash
pip install -r requirements.txt   # Python 3.10; install PyTorch for your CUDA version first
python tools/run_tests.py         # 70 tests
python tools/verify_release.py    # recompute the paper's main comparison
```

**Corrected pipeline.** The ten-partition results use these options:
- `--cat_offset`: RetailRocket category ids shifted by one;
- `--ckpt_rule corrected`: one checkpoint rule for every method;
- `--use_amp false`: mixed precision disabled;
- `--perturbation_std 0`: no inference-time noise.

The `command` column of `revision/runs_manifest.csv` gives the exact command of every run. Example (CatPro-CL, CellPhones, partition 101):

```bash
python catprocl/train.py --config configs/catprocl_cellphones_a11.yaml \
  --data_dir <data>/amazon_cellphones_unified/cold_20_p101 --ablation A11 --seed 11 \
  --lambda_proto 0.1 --mask_prob 0.5 --perturbation_std 0 --use_amp false \
  --cat_offset --ckpt_rule corrected --output_dir <out> --checkpoint_dir <ckpt>
```

**Configurations selected on the validation-cold protocol** (λ, ρ):
- (0.30, 0.50) on RetailRocket and Diginetica;
- (0.50, 0.50) on Yoochoose 1/64;
- (0.10, 0.50) on CellPhones.

The raw datasets are not redistributed. [docs/USAGE.md](docs/USAGE.md) explains where to download them and how to build the data, train the models and run the baselines and ablations.

## Changes since the original submission

The public commit of the original submission (`d81d8b7`) did not run, because of wrong import paths, and contained no results. [CHANGELOG.md](CHANGELOG.md) lists what this release corrects and adds.

## Citation

Please cite the paper (reference above) and this software release:

```bibtex
@software{catprocl_v2_2026,
  author    = {Nguyen, Thu Ha and Nguyen Duc, Tuan Anh and Nguyen, Van-Hau},
  title     = {{CatPro-CL}: code, protocol and results for "Category-Prototype Transfer for
               Simulated Item Cold-Start in Session-Based Recommendation Under Restricted
               Side Information"},
  version   = {v2.0.2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24646026},
  url       = {https://github.com/tuananhnguyen0103/CatPro-CL}
}
```

## License

MIT (see [LICENSE](LICENSE)).
