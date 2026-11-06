# G3 selection fixture (`tests/fixtures/g3_select/values.csv`)

Hand-chosen validation values for ONE dataset (the tests use the key `diginetica`), used by
`tests/test_g3_select.py` for `tools/g3/select_e5.py`. Test data only. The test turns every row
into a synthetic VCP result JSON (`tools/g3/fake_results.py`, marked `g3_fake`). Columns follow
the JSON fields: for M2TRec `lambda` = λ_mask and `rho` = mask_prob (catprocl/run_meta.py).

## Stage 1 (seed 42)

SR-GNN Val-Overall over seeds 42, 0, 1 = 0.50, 0.50, 0.50 → reference 0.50, threshold
0.90 × 0.50 = 0.45 (feasible when Val-Overall ≥ 0.45).

- **S-Cold ranking**: (0.5, 0.5) 0.40 first; then three configurations tie exactly at 0.38:
  (0.3, 0.5), (0.5, 0.05), (0.5, 0.2). P2-Q4 (i) draft (smaller λ, then smaller ρ) orders them
  (0.3, 0.5), (0.5, 0.05), (0.5, 0.2). Top 3 = (0.5, 0.5), (0.3, 0.5), (0.5, 0.05); the cut
  falls inside the tie (`exact_tie_at_cut` = true).
- **S-Con90**: feasible = (0, 0) [0.50] and (0.01, 0.01) [exactly 0.45]; (0.05, 0.05) has
  0.4499999 and is not feasible. Only 2 feasible → P2-Q4 (ii) draft takes both, ordered by
  Val-Cold: (0.01, 0.01) 0.07, (0, 0) 0.05.
- **Union** = 5 configurations → 10 stage-2 runs (seeds 0, 1).
- **M2TRec top 3** by Val-Cold: (mask_prob 0.30, λ_mask 1.0) 0.30; (0.15, 0.5) 0.29;
  (0.30, 0.25) 0.28 → 6 stage-2 runs.

## Final choice (seeds 42, 0, 1)

S-Cold candidates (Val-Cold per seed; Val-Overall constant):

| (λ, ρ) | Val-Cold 42, 0, 1 | mean | sample variance | Val-Overall mean |
|---|---|---|---|---|
| (0.5, 0.5) | 0.40, 0.36, 0.38 | 0.38 | 0.0004 | 0.20 |
| (0.3, 0.5) | 0.38, 0.40, 0.36 | 0.38 | 0.0004 | 0.22 |
| (0.5, 0.05) | 0.38, 0.34, 0.36 | 0.36 | 0.0004 | 0.30 |

s = √0.0004 = 0.02. Leader: 0.38 shared by (0.5, 0.5) and (0.3, 0.5); smaller λ → (0.3, 0.5).
Near-tie group: all three ((0.5, 0.05) is exactly s = 0.02 below the leader, "at most s").
Highest mean Val-Overall in the group → **S-Cold = (0.5, 0.05)**.

S-Con90: (0.01, 0.01) has Val-Overall 0.45, 0.40, 0.41 → mean 0.42 < 0.45, dropped by the 3-seed
re-check; (0, 0) has 0.50 → pool = {(0, 0)}, s = 0 → **S-Con90 = (0, 0)**.

M2TRec (λ_mask, mask_prob):

| (mask_prob, λ_mask) | Val-Cold 42, 0, 1 | mean | variance | Val-Overall |
|---|---|---|---|---|
| (0.30, 1.0) | 0.30, 0.30, 0.30 | 0.30 | 0 | 0.25 |
| (0.15, 0.5) | 0.29, 0.31, 0.30 | 0.30 | 0.0001 | 0.25 |
| (0.30, 0.25) | 0.28, 0.28, 0.28 | 0.28 | 0 | 0.26 |

s = √(0.0001 / 3) ≈ 0.00577. Leader: 0.30 shared → smaller λ_mask → (0.15, 0.5). Group: (0.30, 1.0)
and (0.15, 0.5) ((0.30, 0.25) is 0.02 below). Val-Overall ties at 0.25 → smaller λ_mask (P2-Q5
draft) → **M2TRec = (mask_prob 0.15, λ_mask 0.5)**.

Option (a): main = S-Cold (0.5, 0.05), S-Con90 (0, 0) secondary on the partitions.
Option (b): main = S-Con90 (0, 0), S-Cold (0.5, 0.05) secondary.
