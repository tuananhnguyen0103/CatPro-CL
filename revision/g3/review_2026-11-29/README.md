# Analyses added after the internal review of 2026-11-29

The scripts here read the per-query dumps and the partition data of the authors' server; absolute paths in the scripts refer to that server. The results in `results/` are what the manuscript reports.

| Analysis | Scripts | Results |
|---|---|---|
| Cold-first controls (CatPop-ColdFirst, SessCat-ColdFirst); rule fixed before the run in `../B1_coldfirst_rule.md` | `b1_b7_coldfirst.py`, `b1_tie_sensitivity.py` | `b1_*` |
| Warm-loss decomposition with SR-GNN scored under the same condition (Table 8) | `b3_decomp.py` | `b3_*` |
| Random-within-predicted-category: expected value with the prior order, and bounds | `b1_b7_coldfirst.py`, `b7_precision.py` | `b7_*` |
| Yoochoose 1/64 category labels taken from test-period clicks; σ = 0.05 values | `b8_yoochoose_labels.py`, `b8_sigma_reconcile.py` | `b8_*` |
