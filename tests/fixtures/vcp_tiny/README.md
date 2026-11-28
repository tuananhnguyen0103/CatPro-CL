# VCP fixture (`tests/fixtures/vcp_tiny/`)

Hand-built **split-42-like** source directory in the unified 7-file format, used by
`tests/test_build_vcp.py` (builder rules) and `tests/test_ckpt_rule_integration.py`
(CPU end-to-end runs of `catprocl/train.py` and `baselines/m2trec.py` on the VCP built from it).
Test data only; no research meaning. Never let a test write into this directory: tests copy it
to a temporary directory first.

## Items and categories (0-based category ids, as RetailRocket, so `--cat_offset` applies)

| category | items | C_test (meta.cold_items) | items not in C_test that occur in train | m_c | n_c = max(1, floor(m_c/10)) if m_c ≥ 2 |
|---|---|---|---|---|---|
| 0 | 1, 2, 3 | 3 | 1, 2 | 2 | 1 (floor(0.2) = 0, raised to 1) |
| 1 | 4, 5 | 5 | 4 | 1 | 0 (m_c < 2) |
| 2 | 6 … 26 (21 items) | 26 | 6 … 25 | 20 | 2 |
| 3 | 27, 28 | 28 | none (27 occurs only in val) | 0 | 0 (m_c < 2) |

n_items = 28, n_cats = 4. C_test = {3, 5, 26, 28}. Categories with m_c < 2: 2 (cat 1 with m = 1,
cat 3 with m = 0).

**C_val with seed 4242** (categories visited 0, 1, 2, 3; one `random.Random(4242)`; candidates
sorted, shuffled in place, first n_c taken; the RNG is not advanced when n_c = 0):
- cat 0: shuffle([1, 2]) → [1, 2] → **{1}**
- cat 2: shuffle([6 … 25]) → [7, 15, 12, …] → **{7, 15}**

C_val = {1, 7, 15} (3 items); meta.cold_items of the VCP = C_val ∪ C_test = {1, 3, 5, 7, 15, 26, 28} (7).
The shuffle outputs above are the values `random.Random(4242)` gives on CPython 3.10; the test
re-derives them with the documented algorithm and also pins them.

## Train (source → VCP: remove C_test and C_val everywhere, drop < 2)

| # | source | VCP |
|---|---|---|
| 0 | 1 2 | dropped (→ [2]) |
| 1 | 2 4 1 6 | 2 4 6 |
| 2 | 6 7 8 9 | 6 8 9 |
| 3 | 10 11 12 13 14 | 10 11 12 13 14 |
| 4 | 15 16 17 18 | 16 17 18 |
| 5 | 19 20 21 22 23 24 25 | 19 20 21 22 23 24 25 |
| 6 | 7 15 | dropped (→ []) |
| 7 | 4 2 | 4 2 |

Train VCP: 6 sessions, 2 dropped. Items in source train: 23 ({1, 2, 4, 6 … 25});
items in Train VCP: 20 ({2, 4, 6, 8 … 14, 16 … 25}).

## Val (source → VCP: remove C_test from the whole session, drop < 2; remove C_val from the prefix, keep the target, drop if the prefix is empty)

| # | source | VCP | note |
|---|---|---|---|
| 0 | 2 4 1 | 2 4 1 | target 1 ∈ C_val → **val-cold** |
| 1 | 7 2 7 | 2 7 | C_val 7 removed from the prefix, target kept → **val-cold** |
| 2 | 15 1 7 | dropped | prefix [15, 1] is all C_val |
| 3 | 4 6 26 | 4 6 | C_test 26 removed (deliberate: a real split-42 val never contains C_test) |
| 4 | 26 5 | dropped | only C_test items |
| 5 | 27 15 8 | 27 8 | C_val 15 removed from the prefix |
| 6 | 9 10 | 9 10 | unchanged |
| 7 | 2 27 | 2 27 | warm target that never occurs in train |

Val VCP: 6 queries; val-cold n_v = 2 (rows 0, 1); warm 4; dropped: 1 for C_test (< 2),
1 for an empty prefix. Test VCP: empty file (0 bytes).

## Shares of the catalogue (n_items = 28)

| quantity | split 42 | VCP |
|---|---|---|
| designated cold | 4/28 | 7/28 = 0.25 |
| absent from train | 1 − 23/28 = 5/28 | 1 − 20/28 = 8/28 |
