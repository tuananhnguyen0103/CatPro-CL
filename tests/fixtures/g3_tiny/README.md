# G3 partition fixture (`tests/fixtures/g3_tiny/`)

Hand-built **unified base** directory (the 7 unsplit files that
`preprocessing/cold_start_split.py --data_dir` reads), used by `tests/test_g3_partitions.py`
for `tools/g3/make_partitions.py`. Test data only, no research meaning. Tests copy it to a
temporary directory (as `<tmp>/data/diginetica_unified/`) and never write here; the split-42
directory `cold_20/` is made in the copy with `cold_start_split.py --legacy_dirname --seed 42`.

## Items and categories (n_items = 19, n_cats = 4)

| category | items | size | cold items per partition = max(1, int(size × 20 / 100)) |
|---|---|---|---|
| 0 | 1 | 1 | 1 → item 1 is cold in **every** partition |
| 1 | 2 … 6 | 5 | 1 |
| 2 | 7 … 16 | 10 | 2 |
| 3 | 17, 18, 19 | 3 | 1 |

|C_p| = 5 for every seed, cold ratio 5/19. Categories with at most 9 items: 3 (sizes 1, 5, 3);
items that are always cold: 1 (item 1).

## Sessions

- train (10): `1 2 3`, `2 3 4 5`, `4 5 6 7`, `7 8 9 10`, `10 11 12 13`, `13 14 15 16`, `16 17 18`,
  `18 19 2`, `6 8 10 12 14`, `3 9 15 19`
- val (4): `2 7 17`, `5 11`, `8 18 19`, `12 13 1`
- test (6), query id = line position:
  - q0 `1 7`: the prefix is item 1 only, which is always cold → dropped in every partition.
  - q1 `3 4 5 1`: at most one of 3, 4, 5 is cold (category 1 has 1 cold item), so the prefix is
    never empty; the target 1 is always cold → a cold query in every partition (and in split 42).
  - q2 `7 8 9 16`, q3 `2 17 11`, q4 `12 13 14 15 18`, q5 `6 19`: depend on the seed.

The cold sets themselves come from `random.Random(seed)` shuffles (category order of
`cat2items.json`), so the tests re-derive them with that documented algorithm instead of pinning
them.
