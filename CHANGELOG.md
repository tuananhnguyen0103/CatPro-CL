# Changelog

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
