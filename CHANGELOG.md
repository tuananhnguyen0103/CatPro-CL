# Changelog

## v2.0.2 (2026-12-29)

This version adds the result files of one experiment made after the paper was accepted. The code and every result of v2.0.1 are unchanged.

### Added
- **PSM alone at the final setting** (Section IV-H of the paper): 40 runs of CatPro-CL with (λ, ρ) = (0, 0.50) on the ten partitions of the four datasets, with the code (commit `9345fbf`), model seeds and checkpoint rule of the S-Cold runs. The result files are in `artifacts/results/` and the 40 runs are listed in `revision/runs_manifest.csv` (`exp_code` = `PA1`).
- **`revision/postaccept/PA1_psm_only_rho050/`**: `compare_pa1.py`, which compares these runs with S-Cold and with the tuned fallback from the released run files, its output `pa1_summary.csv`, and a README.

- `revision/g3/B8R_yoochoose_retrain_rule.md` (commit `a7410df`): the decision rule for retraining Yoochoose 1/64 with training-period labels. It was on the release branch after `v2.0.1-resubmission` and is part of a tagged version for the first time.

### Changed
- `README.md`, `RELEASE_MANIFEST.md`, `CITATION.cff` and `.zenodo.json` name this version and the accepted manuscript (Access-2026-63863).

## v2.0.1-resubmission (2026-11-29)

This version makes the analyses of the last revision round checkable from the release; the code and results of v2.0 are unchanged.

### Added
- **Results of the review analyses** (`revision/g3/review_2026-11-29/results/`): the cold-first controls, SessCat CategoryHit, the random-within-category expected value, the warm-loss decomposition and the Yoochoose 1/64 label counts. Before this version they were excluded by `.gitignore`.
- **`scripts/coldfirst_controls.py`**: rebuilds the two cold-first rows of Table 6, SessCat CategoryHit@1/5/20 (Table 5) and the random-within-category values from the partition files alone, without per-query dumps. Its outputs are byte-identical to `results/` (manifest row 9).
- **`scripts/b3_check.py`**: checks the Table 8 decomposition from the released `revision/g3/analysis/partition_e9_decomposition_per_seed.csv`.
- **Yoochoose 1/64 label sensitivity** (`results/round2/`): two analyses, with the decision rule committed beforehand (`revision/g3/B1v2_yoochoose_unaffected_rule.md`):
  - the main comparison on the cold queries whose target label does not depend on test-period clicks;
  - an inference-only re-scoring with training-period labels.

### Changed
- `scripts/b8_yoochoose_labels.py` takes its paths as arguments.
- Scripts that needed server-only files were removed from the folder; they remain in `v2.0-resubmission`.
- `RELEASE_MANIFEST.md`:
  - row 8 gives the concept DOI;
  - row 9 records the acceptance test.

## v2.0-resubmission (2026-11-29)

This release accompanies the revised manuscript. Compared with the public commit of the original submission (`d81d8b7`), it corrects the code and adds what is needed to check every reported number.

### Corrected
- **Import paths.** `d81d8b7` did not run because of wrong import paths. They are corrected, and the test suite runs the code end to end on small fixtures.
- **Category ids.** RetailRocket category id 0 was treated as padding, which gave its cold items a zero vector. `--cat_offset` shifts the ids by one for every method.
- **Checkpoint selection.** Each method used its own rule. `--ckpt_rule corrected` applies one rule to every method: tie-aware expected HR@20 on validation queries with a warm target.
- **Mixed precision** can be disabled (`--use_amp false`). All new runs disable it.
- **Run names** encode λ, ρ, σ, the partition seed and the model seed, so runs of different configurations no longer overwrite each other.
- **Yoochoose 1/64 category mapping.** The mapping is fixed and reproducible (`--cat_map sha256`); the legacy mapping remains available.

### Added
- **Tie-aware evaluator** (`evaluation/evaluator.py`): expected HR@K and MRR@K under uniformly random tie-breaking, with optimistic and pessimistic bounds and 12 unit tests.
- **Validation-cold protocol builder** (`preprocessing/build_vcp.py`), used to select configurations without test data.
- **Ten cold-item partitions** per dataset (partition seeds 101–110), with their cold-item lists and SHA-256 checksums (`artifacts/partitions/`).
- **Evaluation and selection protocol** in three locked versions (`revision/protocol.md`, `revision/locked_config.json`, `revision/PROTOCOL_LOCKS.md`).
- **Per-run results** of 1,551 runs (`artifacts/results/`, `revision/runs_manifest.csv`), selection and statistics tables (`revision/g3/selection/`, `revision/g3/stats/`).
- **Category-only controls**, among them the cold-first controls, whose decision rule was committed before they were computed (`revision/g3/B1_coldfirst_rule.md`), and the analyses of the last revision round (`revision/g3/review_2026-11-29/`).
- **`tools/verify_release.py`**, which recomputes the paper's main comparison from the raw run files.
- MIT licence, `CITATION.cff`, `RELEASE_MANIFEST.md`.

## v1 (`d81d8b7`, original submission)

Code as submitted with the original manuscript.
