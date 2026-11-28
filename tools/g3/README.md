# G3 tooling (plan v4 steps 3.1–3.7)

Scripts that G3 needs once protocol v2 is approved and D2/D4 are chosen. They implement
`revision/g2/protocol_v2_part2_draft.md` §2.2–2.5 (DRAFT, not approved) on top of
`revision/protocol.md` v1 (run stem §1.9, fairness lines §1.7, `tools/check_run.py`).
**None of them trains or touches the live queue; only `dump_partition.py` uses the GPU (eval only,
CPU fallback).** Task generators write only to a staging directory; anything under `~/g1_out` is refused. Moving tasks into `~/g1_out/queue/` is a
human step after approval.

| Script | Plan step | Reads | Writes |
|---|---|---|---|
| `make_e5_tasks.py` | 3.1 | code checkout | staging: E5-SRGNN (12), E5-s1 (80), E5b-s1 (36, `--include_e5b`) task files + `INDEX_make_e5_tasks.csv` |
| `select_e5.py stage2` | 3.2 | stage-1 VCP JSONs | `--out`: `stage1_table.csv`, `stage2_candidates.{csv,json}`, `inputs_stage2.csv`; staging: E5-s2 (≤ 48), E5b-s2 (24) tasks |
| `select_e5.py final` | 3.3 | stage-1 + stage-2 VCP JSONs | `--out`: `final_candidates.csv`, `stability_table.csv`, `pareto.csv`, `inputs_final.csv`, `locked_config.draft.json` |
| `make_partitions.py` | 3.4 | `revision/locked_config.json` (locked), unified base dirs | `~/data/<ds>_unified/cold_20_p{101..110}/` (via `cold_start_split.py`); `--report_dir`: `partitions_report.{csv,json}`, `partition_hashes.csv`, `logs/` |
| `make_e4_tasks.py` | 3.5 | locked config, optional `partitions_report.csv` | staging: E4 (120), E4-SCon90 (≤ 40), E4-LetItGo (40, `--include_letitgo`) |
| `stats_main.py` | 3.7 | E4 JSONs, locked config, optional `--extra_values` CSV | `--out`: `stats_main.csv`, `stats_secondary.csv`, `stats_values.csv`, `stats_main.md` |
| `dump_partition.py` | 3.7 | E4 JSONs + checkpoints + `_test.npz`, partition dirs, locked config / runs manifest | `--dump_root`: `<ds>/<run_stem>__dump.npz`, `manifest_dump.csv`; `--make_tasks`: staging: 36 per-dataset dump tasks |
| `g3_common.py` | — | — | shared constants (grids, datasets, seeds), task renderer, input validation, lock schema |
| `fake_results.py` | — | — | synthetic JSONs marked `"g3_fake": true`, for tests and dry runs only |

Python: `/opt/miniconda3/envs/ai310/bin/python` (scipy 1.15.3). Run from the repo root with
`PYTHONDONTWRITEBYTECODE=1` so no `__pycache__` lands next to the code.

## Workflow

```bash
PY=/opt/miniconda3/envs/ai310/bin/python; CODE=~/g1_work/patch; PC=<commit of protocol v2>
# 3.1 stage 1 (after: code committed with run_meta.PROTOCOL_VERSION = "v2"; D4 for --include_e5b)
$PY tools/g3/make_e5_tasks.py --code_dir $CODE --protocol_commit $PC --include_e5b
#     inspect ~/g3_staging/queue, then (human) mv ~/g3_staging/queue/*.task ~/g1_out/queue/
# 3.2 stage 2 (D2 chosen before any VCP number is read)
$PY tools/g3/select_e5.py stage2 --out revision/g3/selection --primary a \
    --p2q4_ties draft --p2q4_few_feasible draft --include_e5b --p2q5 draft \
    --code_dir $CODE --protocol_commit $PC
# 3.3 final choice -> draft; a human locks it (see "Locking")
$PY tools/g3/select_e5.py final --out revision/g3/selection --primary a \
    --p2q4_ties draft --p2q4_few_feasible draft --include_e5b --p2q5 draft \
    --candidates revision/g3/selection/stage2_candidates.json
# 3.4 partitions (only with the locked file)
$PY tools/g3/make_partitions.py --locked_config revision/locked_config.json --report_dir revision/g3/partitions
# 3.5 E4 tasks
$PY tools/g3/make_e4_tasks.py --locked_config revision/locked_config.json --code_dir $CODE \
    --protocol_commit $PC --partitions_report revision/g3/partitions/partitions_report.csv [--include_letitgo]
# 3.7 per-query dumps of the E4 runs (GPU, queue prefix 36; see "Partition dumps")
$PY tools/g3/dump_partition.py --make_tasks ~/g3_staging/queue --code_dir $CODE \
    --locked_config revision/locked_config.json
#     inspect, then (human) mv ~/g3_staging/queue/36_*.task ~/g1_out/queue/
# 3.7 analyses on the partitions (workspace, CPU, seconds each; E3 first: E2 cross-checks its output)
M=~/catprocl_v4/results/g3/E4_dump/manifest_dump.csv
for s in E3/e3_category_baselines.py E2/e2_category_level.py E6/e6_u0u1.py E7/e7_stratify.py E8/e8_norms.py \
         E9/e9_warm_competition.py E13/e13_stratify.py E13/e13_mechanism.py E16/e16_freq_strata.py; do
  $PY revision/g1/$s --manifest $M --out revision/g3/analysis || break
done
# 3.7 main family (+ heuristics, descriptive)
$PY tools/g3/stats_main.py --results_root ~/catprocl_v4/results/g3/E4 \
    --locked_config revision/locked_config.json --out revision/g3/stats \
    --extra_values revision/g3/analysis/heuristics_values.csv
```

Defaults: results `~/catprocl_v4/results/g3/<E5|E5b|E4>/<ds>/<run_stem>/<tag>_<method>_seed<s>.json`
(the JSON name is the one the code writes; the directory carries the stem), checkpoints
`~/catprocl_v4/checkpoints/g3/<E5|E5b|E4>/<ds>/<run_stem>_best.pt`, data `~/data/<ds>_unified/vcp`
or `cold_20_p{100+p}`, manifest `revision/runs_manifest.csv`. All are flags.

## Task files

One bash file per run, named `<PRIO>_<slug>_[pNN_]<run_stem>.task` (queue order = name order):
20 E5-SRGNN (the S-Con90 reference runs first), 21 E5-s1, 22 E5b-s1, 23 E5-s2, 24 E5b-s2,
30 E4 + E4-SCon90, 35 E4-LetItGo (36: partition dumps, one task per dataset, see
"Partition dumps for step 3.7"). Each E4/E5 task:

1. code guard: `git -C <code_dir> status --porcelain` empty, `HEAD` = the commit at generation
   (`--expect_head`, default the current HEAD), `catprocl.run_meta.PROTOCOL_VERSION == "v2"`; else exit 3;
2. skips (exit 0) when its result JSON exists;
3. data guard: VCP `meta.partition_seed == "vcp4242"` and empty `sessions_test.txt`; partitions
   `meta.partition_seed == 100 + p` and, with `--partitions_report`, the 7-file `data_hash` recorded
   when the partition was made; else exit 3;
4. runs the method with σ = 0, `--ckpt_rule corrected --cat_offset` (`--perturbation_std 0
   --use_amp false` for `train.py`), `--skip_test` on VCP only, then `tools/check_run.py` on the JSON;
5. appends one row to the manifest in its header order (`commit` = code HEAD, `data_hash` = 16 hex,
   `status` = `exit=<rc>;check_run=<PASS|FAIL|not_run>`, `flags` include `protocol_commit=`);
   exit rc, or 4 when check_run fails.

Generators never overwrite a task file with different content (regenerate into an empty dir).
Tasks generated now point at the uncommitted worktree, so every one of them would stop at guard 1.

## Selection rules as implemented (protocol v2 draft)

- Values: `val_at_best["Cold_HR@20"]` (Val-Cold) and `val_at_best["HR@20"]` (Val-Overall),
  fractions. Every input must pass `check_run.py`, have no test key (abort), protocol `v2`,
  `max_epochs` 30, one clean `train_commit`, one JSON per stem, one `data_hash` per dataset.
- SR-GNN reference = mean Val-Overall of SR-GNN seeds `--srgnn_seeds` (P2-Q3 draft 42, 0, 1);
  feasible = Val-Overall ≥ 0.90 × reference (§2.2.2).
- Stage 1 (§2.2.4): top 3 per criterion; union ≤ 6 gets seeds 0, 1. M2TRec: top 3 by Val-Cold (§2.3).
- Final (§2.2.5): s pooled over the criterion's final candidates; group = within s of the leader;
  highest mean Val-Overall; then smaller λ, then smaller ρ (M2TRec: λ_mask, then mask_prob, P2-Q5).
  For S-Con90 the final candidates are those that pass the 3-seed feasibility re-check, and s is
  pooled over them.
- Explicit rule flags, recorded in `rule_variants` of every output. Only the draft is implemented:
  `--p2q4_ties draft` (exact stage-1 ties: smaller λ, then ρ), `--p2q4_few_feasible draft` (< 3
  feasible: take all; none at stage 1: an S-Cold candidate feasible on 3-seed means is reported as
  S-Con90, nothing else is searched), `--p2q5 draft`. When every stage-1 S-Con90 candidate fails the
  3-seed re-check, S-Con90 is "not feasible" and feasible S-Cold candidates are listed in a note only.
- `--primary {a,b}` (D2) is required by `stage2` and `final`. It labels the main result only; both
  criteria are computed. E4 always runs S-Cold, plus S-Con90 when feasible and different (§2.2.3).
- Floating point: tolerance 1e-12 in comparisons; sort keys round to 12 decimals.
- `on_grid_boundary` flags λ = 0.5 or ρ = 0.5 (§2.2.1, limitations).

## Locking (human step, plan v4 step 3.3)

`select_e5.py final` writes `locked_config.draft.json` (schema `g3_locked_config@1`, `locked: false`)
and never writes `revision/locked_config.json`. After thầy Hậu confirms, copy the draft to
`revision/locked_config.json` and set `"locked": true`, `"approved_by"`, `"approval_record"`
(e.g. the `decisions.md` row). `make_partitions.py`, `make_e4_tasks.py` and `stats_main.py` refuse
any file without these fields. E4 needs `datasets.<ds>.M2TRec` (E5b / D4); without it the
generator refuses.

## Partitions

`make_partitions.py` preflights every dataset before writing: the 7 unsplit unified files, split-42
`cold_20/meta.json`, and no non-empty `cold_20_p{seed}/`. The RetailRocket base was missing on
the server and was rebuilt on 2026-10-30 from the raw files in `/data/ds_server/data/retailrocket/`
with `preprocessing/preprocess_retailrocket.py`. `cold_start_split.py --seed 42` on it reproduces
`cold_20/` byte-for-byte for all 6 data files (`~/data/retailrocket_unified/REBUILT_BASE_2026-10-30.md`).
The preflight now passes for all 4 datasets.
Checks per partition: meta, per-category cold counts (max(1, int(n × 0.2))), session files equal
to the documented rule applied to the base, no leak, ≥ 1 cold query. Report: cold ratio, test /
cold-query counts, overlap with split 42 (cold items and cold queries, queries identified by
their position in the base test file), sha256 of the 7 files, `data_hash`, cold-list hash,
locked-config hash. The graph cache (`<partition>/cache/`) is built by the first run, outside the
hashed 7 files.

## Statistics

Main family per dataset: d_p = Cold HR@20 (CatPro-CL main) − Cold HR@20 (tuned M2TRec), in pp;
mean, SD (ddof 1), 95% t-interval (n − 1 df), min, max, k/n; exact two-sided Wilcoxon,
`zero_method="wilcox"`: complete enumeration of the 2^n sign vectors over mid-ranks (from
`revision/g1/E12/e12_winloss.py`), equal to scipy's exact p without ties; scipy's value is also
written and `ties_in_abs_d` flags ties (scipy's "exact" rounds a tied statistic, gh-19872). d_p is
rounded to 12 decimals before ranking. Holm over the datasets in `--datasets`. Secondary
(descriptive): other CatPro-CL config − M2TRec; main − LetItGo; main − each method in
`--extra_values` (`dataset,partition_seed,method,Cold_HR@20,HR@20`, dataset = key such as
`diginetica`); Overall difference and ratio to SR-GNN for each CatPro-CL config. Outputs record
scipy and numpy versions.

## Partition dumps for step 3.7 (`dump_partition.py`)

Step 3.7 re-runs E2, E3 (SR-GNN + CatMean), E6, E7, E8, E9, E13 and E16 on the E4 runs. Those
analyses read the G1 DUMP schema (`revision/g1/DUMP/README.md`); `{run_stem}_test.npz` holds only
target, g, e, is_cold. `dump_partition.py` is eval only: per E4 result JSON it loads the run's
checkpoint with this worktree's code and the run's recorded flags (`--cat_offset`, batch size,
maxlen, hidden size, ...), rebuilds the test loader on the run's own `cold_20_p{100+p}` (the graph
cache must exist; the tool never writes into data directories) and writes

- `<dump_root>/<ds>/<run_stem>__dump.npz` (default `--dump_root ~/catprocl_v4/results/g3/E4_dump`,
  `<ds>` = `retailrocket`, `diginetica`, `yoochoose`, `cellphones`);
- one row per written npz in `<dump_root>/manifest_dump.csv`, columns exactly
  `dataset,family,variant,partition,partition_seed,model_seed,run_stem,run_json,npz,data_dir,label`
  (family `catprocl` | `srgnn` | `m2trec` | `letitgo`; variant `scold` | `scon90` for A11, `base`
  for SR-GNN, `tuned` for M2TRec, `base` for LetItGo; partition = p in 1..10; label `corrected`).

An existing npz is skipped, never overwritten (there is no `--force`); nothing is written for a run
that fails a check. Outputs under `~/g1_out`, `~/catprocl_v3` or any `revision/g1` directory (the
frozen G1 DUMP) are refused.

**Keys** (names, dtypes and per-family conventions of G1; σ > 0 keys `rank__sigma*` and
`top20cat_changed__s005` are not written):

| family | modes (`g__M`, `e__M`, `index_rank__M`, int32 [N]) | other keys |
|---|---|---|
| all | — | `target`, `qid` int64 [N]; `is_cold` bool [N]; `target_cat` int64 [N]; `sess_len` int32 [N]; `n_items` int64; `item_cat` int64, `is_cold_item`, `item_in_train` bool [n_items+1]; `norm_item` [n_items+1], `norm_session` [N], `norm_proto` [n_cats+1] float32; `meta` (JSON string) |
| catprocl (A11) | `proto_s0` (primary), `id_rows`, `n1_s0`, `n2_s0`, `warm_coldmasked_s0` | `catg`, `cate` int32 |
| srgnn (A1) | `base` (primary), `catmean_s0`, `warm_coldmasked_s0` | — |
| m2trec | `base` (primary) | `catg`, `cate` int32; `norm_cat_emb` float32 [n_cats+1] |
| letitgo | `base` (primary) | `norm_cat_emb` float32 [n_cats+1] (as G1 `dump_baselines.py`) |

- g, e are counted by `evaluation/ckpt_rule.full_eval` itself. The primary mode is the run's own
  test pass (same scorer as `train.py::_corrected_scorer` / the m2trec.py, letitgo.py closures);
  cold items with a category get the score of their category row, computed once per category and
  broadcast (protocol §1.3.1). Derived modes reuse the session vectors of that pass with the same
  broadcast: `n1_s0` category row p_c · m_c / (‖p_c‖ + 1e-12), m_c = mean ‖e_v‖ over items of c
  that are not cold and occur in train, else the global mean; `n2_s0` every item and category row
  divided by (‖·‖ + 1e-12); `catmean_s0` category row = mean ID embedding of the items of c that
  are not cold and occur in train, else 0; `id_rows` ID rows, no broadcast; `warm_coldmasked_s0`
  every cold column −∞, no broadcast, cold-target rows −1. Category sums are float64 on the CPU.
- Category ids are the corrected ones (`--cat_offset`; RetailRocket shifted by +1, so no category
  0 remains). `item_cat` / `target_cat` use −1 for padding (and "no category") in catprocl and
  srgnn dumps and 0 in m2trec and letitgo dumps, as in G1. `catg`/`cate`: catprocl over the sorted
  unique item2cat values with z_s · p_c; m2trec over categories 1..n_cats with h_s · cat_emb[c].
- `index_rank__<mode>` is all −1: the corrected branch has no legacy topk index order. The key is
  kept so schema-driven code does not KeyError; `meta.index_rank_semantics` says so.
- `meta`: schema `g3_dump@1`, label/branch `corrected`, run_stem, family, variant (+ source),
  dataset, partition, partition_seed, model_seed, σ 0, λ, ρ, `ckpt_path` + `ckpt_sha256_16`,
  `result_json`, `test_npz` + sha16, `data_dir` + `data_hash` (+ full), batch size, maxlen,
  `code_commit` (git HEAD of this worktree) + `code_dirty`, `train_commit` of the run,
  `evaluator_version`, modes, torch version, device, `checks` (every hard check) and `diag`
  (`n_cold_items_seen_in_train`, `n_designated_cold`, `n1_categories_global_fallback` or
  `catmean_categories_zero`, seconds).

**Variant of an A11 run.** `make_e4_tasks.py` records it as `exp_code` E4 (criteria include S-Cold)
or E4-SCon90 in `revision/runs_manifest.csv` (`--runs_manifest`, the default) and as the criteria of
the (λ, ρ) entry in the locked configuration (`--locked_config`). At least one source must resolve
the run and two sources must agree, otherwise the run fails. A configuration chosen by both
criteria is one run, variant `scold`. With `--locked_config`, an M2TRec run must also have the
locked tuned (mask_prob, λ_mask), otherwise it fails.

**Hard check per run** (fails the run, nothing written): `tools/check_run.py` passes (corrected
branch, partition and model seed, on-disk `data_hash` and `data_hash_full` of the data dir); no
legacy marker (branch, cat_offset, `corrected:` checkpoint rule, evaluator `tieaware@1.0`, σ = 0,
use_amp false, not VCP, not skip_test, not `--deterministic`); partition seed 101..110, model seed
= 10 + p, data dir `cold_20_p{100+p}` with that `meta.partition_seed`; checkpoint epoch and
identity (ablation / seed / λ, ρ / data dir, or the baselines' `args` and `run_stem`) equal the
JSON; target, is_cold, g, e of the primary mode equal the run's `_test.npz` element by element;
tie-aware expected HR@20 Overall and Cold from the dump equal JSON `test` HR@20 / Cold_HR@20 within
1e-9 (HR@10 and MRR@20 too, since HR@20 is 1.0 on tiny catalogues); `n_overall`, `n_cold`,
`n_cold_broadcast_columns` and `cat_offset_applied` equal the JSON; the primary mode recomputed from
the cached session vectors is identical; no cold item occurs in train. A run evaluated on the GPU
must be dumped on the GPU (`--device cuda` in the tasks); a CPU dump of such a run is expected to
fail the element-wise check, by design.

```bash
PY=/opt/miniconda3/envs/ai310/bin/python
# list what would be dumped (no model loaded, nothing written)
$PY tools/g3/dump_partition.py --dry_run --locked_config revision/locked_config.json
# by hand on the GPU, outside the queue (queue recipe: wait file + flock)
touch ~/g1_out/wait/g3dump; flock ~/g1_out/gpu.lock $PY tools/g3/dump_partition.py \
    ~/catprocl_v4/results/g3/E4/diginetica --datasets diginetica --device cuda \
    --locked_config revision/locked_config.json; rm ~/g1_out/wait/g3dump
# queue tasks, one per dataset: 36_g3dump_<ds>.task (after 30 E4 and 35 E4-LetItGo)
$PY tools/g3/dump_partition.py --make_tasks ~/g3_staging/queue --code_dir ~/g1_work/patch \
    --locked_config revision/locked_config.json [--expect_head <hash>] [--datasets ...]
```

Each task has the code guard of the E4 tasks (clean checkout at the generation commit,
`PROTOCOL_VERSION == "v2"`), requires `<results_root>/<ds>` to exist, then runs the dumper on it with
`--device cuda` and no lock of its own (the queue already holds `gpu.lock`). Exit 0 when every run
was written or skipped, 1 when any run failed, 3 on a guard failure. The tool prints a JSON report on
stdout (all library output goes to stderr).

**Cost.** Measured on this server (RTX 3090 Ti, torch 2.6.0): the dump core (model load excluded,
5 / 3 / 1 / 1 modes) with random weights on the split-42 catalogues takes at most 1.6 s per run
(RetailRocket: 44,184 items, 25,287 test queries; CatPro-CL 1.6 s, SR-GNN 0.9 s, M2TRec 0.9 s,
LetItGo 0.7 s; Diginetica ≤ 0.7 s, CellPhones ≤ 0.8 s, Yoochoose 1/64 ≤ 0.2 s) and loading a
partition's cache ≤ 1.4 s; the tiny fixture runs dump in < 0.5 s each on the GPU. Not measured end to
end on real E4 runs (none exist yet): checkpoint load, the three data hashes of check_run and the
compressed npz write add per-run time of unknown size, plus ~3 s of process start per task. Disk:
G1's comparable dumps took about 150 MB for 100 files with σ draws; without σ > 0 keys these are
smaller, size not measured.

**Not done here (step 3.7 analysis work).** The G1 scripts hard-code `revision/g1/DUMP/npz`, the
`<method>__<ds>__<variant>__seed<s>.npz` names, seeds 42, 0–3, the label `legacy` and
`~/data/<ds>_unified/cold_20`; they must be pointed at `manifest_dump.csv` instead. Several also read
keys that have no corrected-branch value: `index_rank__*` (E2, E3, E6, E7, E8, E9, E13, E16 checks
and the index-order policy of E9), `rank__sigma0.05` (E2, E6, E7, E8, E16; E9 falls back) and
`meta.checks.json_cold_in_draw_range` (E6, E13). These checks and policies have to be dropped or
replaced by the tie-aware ones when the analyses are re-run.

## Analyses and E3 heuristics on the partitions

Since 2026-10-30 the nine G1 analysis scripts of the workspace (E2, E3, E6, E7, E8, E9, E13 ×2,
E16) take `--manifest <manifest_dump.csv> --out <dir>` (partition mode; without `--manifest` they
reproduce the G1 files byte for byte). Details, outputs and what is not computed on partitions:
`revision/g1/PARTITION_MODE.md` in the workspace.
- E3 computes CatPop, SessCat and CatPop-Rand (suppl.) from each partition's `data_dir`, in the
  query order of that partition's SR-GNN dump (aborts on any mismatch), and reads SR-GNN + CatMean
  from the dump mode `catmean_s0`. It writes `heuristics_values.csv`
  (`dataset,partition_seed,method,Cold_HR@20,HR@20`), the input of `stats_main.py --extra_values`.
- No queue task: the analyses are CPU-only and take seconds; `make_e4_tasks.py` still writes no
  heuristic task (its docstring predates this).
- End-to-end check on the tiny fixture (2 datasets × 2 partitions × 4 methods, CPU): training →
  `dump_partition.py` (16/16 hard checks) → the nine scripts in partition mode → `heuristics_values.csv`
  → `stats_main.py --extra_values` (on `fake_results.py` JSONs, since stats_main correctly refuses
  tiny runs whose `protocol_version` is not v2).

## Known gaps outside these scripts

- Corrected-branch test evaluation in `catprocl/train.py`, `baselines/m2trec.py` and
  `baselines/letitgo.py` writes `{stem}_test.npz` (JSON key `test_npz`) since 2026-10-30, for the
  re-runs of E2, E3, E6–E9, E13, E16 at step 3.7 (`tests/test_test_npz.py`); `dump_partition.py` turns
  them into the G1 DUMP schema.
- LetItGo: `letitgo.py --help` now shows `--ckpt_rule` (the generator checks it at generation);
  E4-LetItGo is "nên làm", pending approval.

## Tests and smoke

```bash
$PY tools/run_tests.py tests/test_g3_stats.py tests/test_g3_select.py tests/test_g3_partitions.py tests/test_g3_tasks.py
$PY tools/run_tests.py tests/test_g3_dump_partition.py   # trains 4 tiny CPU runs on a g3_tiny partition, ~20 s
```
Fixtures: `tests/fixtures/g3_tiny/` (unified base, hand facts in its README),
`tests/fixtures/g3_select/` (hand-computed selection). Smoke (scratch dir, synthetic data):
`fake_results.py vcp` → `select_e5.py stage2/final --allow_fake` → copy the draft to a fake lock
with `locked: true` → `make_e4_tasks.py` / `fake_results.py partitions` → `stats_main.py --allow_fake`.
