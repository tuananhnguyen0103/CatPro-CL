# Release manifest: `v2.0-resubmission`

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
| 8 | DOI | Zenodo record of this release: https://doi.org/10.5281/zenodo.24646027 | — |

One-command check of the main comparison from the raw run files: `python tools/verify_release.py`.

Analyses added after the internal review: `revision/g3/review_2026-11-29/`. Licence: MIT (`LICENSE`).
