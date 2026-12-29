# Release manifest: `v2.0.2`

Repository: https://github.com/tuananhnguyen0103/CatPro-CL. Each row is one item that Section V of the manuscript and Supplementary Section S12 promise.

| # | Item | Where in this release | Check |
|---|---|---|---|
| 1 | Source code at the release commit | the commit tagged `v2.0-resubmission` (full 40-character SHA on the release page) | `git rev-parse v2.0-resubmission` |
| 2 | Release URL, tag, file list | https://github.com/tuananhnguyen0103/CatPro-CL/releases/tag/v2.0-resubmission; files: `catprocl/`, `baselines/`, `evaluation/`, `preprocessing/`, `tools/`, `tests/`, `configs/`, `revision/`, `artifacts/` | this table |
| 3 | Evaluation and selection protocol, three versions | `revision/protocol.md` at commits 5b63c40 (v1), 4fddf49 (v2), dd8f2ce (v3, with `revision/locked_config.json`) | `revision/PROTOCOL_LOCKS.md`; `git log -- revision/protocol.md revision/locked_config.json` |
| 4 | Per-partition results (Supplementary Table S7) | `revision/g3/stats/stats_values.csv` (sha256 69ed639358b0c97b…), `stats_main.csv`, `stats_secondary.csv`; one result file or folder per run in `artifacts/results/`, listed in `revision/runs_manifest.csv` | values equal Table S7 |
| 5 | Log of the 12 unit tests of the tie-aware evaluator (70 tests in total) | `revision/tests_log_2026-11-29.txt` (`tests/test_tieaware.py`: 12 passed) | `python tools/run_tests.py` |
| 6 | Configuration-selection log (Supplementary Table S4) | `revision/g3/selection/` (`stage1_table.csv`, `stage2_candidates.csv`, `final_candidates.csv` sha256 aef2f561b0bbe290…, `stability_table.csv`) | 196 selection runs; 12 selections equal Table S4 |
| 7 | Cold-item lists and checksums per partition | `artifacts/partitions/<dataset>/<split>/meta.json` (field `cold_items`), `artifacts/partitions/SHA256SUMS`, `revision/g3/partitions/partition_hashes.csv` | `sha256sum -c artifacts/partitions/SHA256SUMS` |
| 8 | DOI | Zenodo concept DOI (all versions): https://doi.org/10.5281/zenodo.24646026; version DOIs: v2.0-resubmission https://doi.org/10.5281/zenodo.24646027, v2.0.1-resubmission on its Zenodo record | — |
| 9 | Analyses of the last revision round, rebuilt from the partition files: the two cold-first rows of Table 6, SessCat CategoryHit (Table 5), random-within-category expected value (B7) | `revision/g3/review_2026-11-29/` (`README.md`, `scripts/coldfirst_controls.py`, `results/`) | `python revision/g3/review_2026-11-29/scripts/coldfirst_controls.py --data-root <data> --out <out>`; acceptance 2026-11-29: copy of this release without `.git`, CPU only, Python 3.10.20, numpy 2.2.6, the authors' ten partition folders of the four datasets, 181 s; 9 of 9 output CSV files (1,456 rows) byte-identical to `results/`, exit code 0. B3: `python revision/g3/review_2026-11-29/scripts/b3_check.py` |
| 10 | PSM alone at the final setting, (λ, ρ) = (0, 0.50), on the ten partitions (Section IV-H; post hoc, after acceptance; added in `v2.0.2`) | 40 result files `artifacts/results/*_A11_corrected_l0.00_r0.50_s0.00_p1??_m??.json`, listed in `revision/runs_manifest.csv` (`exp_code` = `PA1`); `revision/postaccept/PA1_psm_only_rho050/` (`README.md`, `compare_pa1.py`, `pa1_summary.csv`) | `python revision/postaccept/PA1_psm_only_rho050/compare_pa1.py --out <file>`; the output is byte-identical to `pa1_summary.csv` |

Rows 1 to 9 describe `v2.0.1-resubmission`, the state that was peer reviewed; `v2.0.2` adds row 10 and changes nothing else in the code or the results.

One-command check of the main comparison from the raw run files: `python tools/verify_release.py`.

Analyses added after the internal review: `revision/g3/review_2026-11-29/`. Licence: MIT (`LICENSE`).
