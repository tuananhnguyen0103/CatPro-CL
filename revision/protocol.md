# Evaluation and selection protocol — CatPro-CL resubmission (Access-2026-44737)

**Status: v2 APPROVED at G2 (approval relayed by the corresponding author on 2026-11-06; `revision/meetings/G2_minutes.md`). v1 (Part 1, approved at G0 on 2026-10-30, `revision/meetings/G0_minutes.md`) was committed unchanged as `5b63c40` on 2026-11-06. v2 is locked by the commit that contains this line; its hash is recorded in `revision/decisions.md`.**

This file governs no run until v1 is approved, committed, and its commit hash is recorded in
the "Khoá giao thức" table of `revision/decisions.md`. Once locked, Part 1 governs every
re-evaluation and every new training run, starting with E1-B (plan v4 §2 item 5: v1 is
locked before E1-B). Any later change is a new version (v2 at G2), committed and hashed the
same way, with an entry in the change log at the end of this file.

| Field | Value |
|---|---|
| Gate / step | G0, step 0.8 (plan v4 §5); approval at step 0.9 (G0 meeting) |
| Drafted by | Claude, 2026-10-27. Research decisions belong to thầy Hậu |
| Sources | Plan v4 (`reviewer_reply/text/KeHoach_v4.txt`): §3 two branches (lines 56–62), §8.1 (lines 252–269), §8.6 E1/E2 (lines 303–304, 314), §9 S9, S10, S14–S18 (lines 326–335), §12 D1, D17 (lines 409, 425). The three tie-aware formulas were taken from the equation objects of `reviewer_reply/KeHoach_TaiNop_IEEEAccess_CatProCL_v4.docx`, placed after the McSherry and Najork paragraph; the `.txt` extraction drops them. Test values: plan v4 line 259 and skill `analysis-script` |
| Code citations | `file:line` refers to the public commit d81d8b7 in this repo. Every S-item stays "cần kiểm" until G0 step 0.4 confirms it on the server code (`CLAUDE.md` §5.8) |

**Reading conventions**

- `[PENDING Dx — ...]`: the text gives the plan v4 recommendation for decision Dx, which is
  not approved. On 2026-10-27, `revision/decisions.md` lists D1, D2, D3, D4, D13 and D17
  as "đề xuất". Plan v4 §12 sets D1, D3 and D13 at the G0 kickoff, D17 at the G0 meeting,
  and D2 and D4 at G2. Because v1 is approved at step 0.9, the decisions it depends on must
  be settled there at the latest.
- `Question for thầy Hậu (P1-Qn):` plan v4 is silent on this point. The draft text either
  keeps the plan or code default, as stated, or leaves the point open.
- `[obs]`: Claude observed this in the public commit d81d8b7 while drafting.
  `[inference]`: Claude's inference, not an observation.

---

## Part 1 — to be locked at the end of G0 (v1)

### 1.1 Checkpoint rule `[APPROVED D17 — G0, 2026-10-30]` (branch split)

**1.1.1 Corrected branch: one common rule for every method.** The rule applies to every
method (CatPro-CL, SR-GNN, the M2TRec-style category fallback, LetItGo and any other trained
baseline) in every corrected-branch run: the VCP runs, the 10 new partitions, and optional
items run on the partitions (plan v4 §8.1).

1. Early stopping and checkpoint selection use **HR@20 on the validation queries whose
   target is warm**.
2. For this selection pass, **every cold candidate is removed from the ranking**. The cold
   candidates are the items in `meta.cold_items` of the evaluated directory. For VCP this
   set is C_val ∪ C_test (plan v4 §8.2, line 275).
3. **Patience 5**, as in the paper. Observed values:
   - submitted tex: "checkpoint selection uses validation Overall~HR@20 only, with patience 5"
     (`paper/submitted/latex/Access-2026-44737_Manuscript.tex:2119–2120`) `[obs]`;
   - `patience: 5` in `configs/*.yaml` `[obs]`;
   - default `--patience 5` in `baselines/m2trec.py:449` and `baselines/letitgo.py:349` `[obs]`.
4. The removal of cold candidates applies to checkpoint selection only. Every reported metric
   uses the full catalogue of §1.2. For VCP, Val-Cold and Val-Overall at the selected
   checkpoint are computed as specified in Part 2 §2.1 (plan v4 §8.2).
5. The rule removes the S9 asymmetry in every corrected-branch table (plan v4 §8.1).
6. The JSON records the rule in `ckpt_rule` (§1.8).

**1.1.2 Legacy branch: each method keeps its original rule.** New legacy-branch runs (E1-B,
E11, K7–K8, the optional E10 determinism check) use the original code and the original
checkpoint-selection rule, so that their numbers can match the submitted tables (plan v4
§8.1, §3). Re-evaluating an existing legacy checkpoint involves no new selection. The
original rules, as located in d81d8b7 `[obs]`:

| Method | Original selection | Location |
|---|---|---|
| CatPro-CL variants and SR-GNN (A1) | Validation HR@20 from `evaluation/evaluator.py`, scored with `model.all_item_embeddings()`; strict improvement | `catprocl/train.py:556–560, 575` |
| M2TRec-style category fallback | Validation HR@20, scored with the item matrix from `build_item_matrix(model, item2cat_t, cold_items, ...)`; best state kept in RAM | `baselines/m2trec.py:345, 356, 366, 370` |
| LetItGo | Validation HR@20; best state kept in RAM | `baselines/letitgo.py:272, 276, 280` |

E1-B adds only checkpoint saving to M2TRec and LetItGo (plan v4 step 1.3).

**1.1.3 S9 note.** S9 is the asymmetric checkpoint selection between M2TRec and CatPro-CL
(plan v4 §9: `baselines/m2trec.py:345`; `catprocl/train.py:556–559`; status "cần kiểm").
The legacy development table keeps this asymmetry. Its caption states it, and it is the
expected failure of fairness line 4 (§1.7).

Question for thầy Hậu (P1-Q1): plan v4 says "HR@20" for the selection metric.
- Should the corrected rule use the tie-aware expected HR@20 of §1.3, to be consistent
  with D1?
- Should an epoch replace the current best only on strict improvement, so that the earlier
  epoch is kept on equal values? The existing code does this (`train.py:575`,
  `m2trec.py:366`, `letitgo.py:276`) `[obs]`.

Provisional default (Claude proposal, to be confirmed by thầy Hậu when approving v2, before the first E5 run; `revision/meetings/G0_minutes.md`): the corrected rule uses the tie-aware expected HR@20 of §1.3 on warm-target validation queries with every cold candidate removed; an epoch replaces the current best only on strict improvement.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): provisional default confirmed.

Question for thầy Hậu (P1-Q2): plan v4 does not state the maximum number of epochs for
corrected-branch runs. Draft: keep each method's config or script default, as in the
submitted runs. `check_run.py` flags `best_epoch` equal to the maximum (plan v4 §5).

Answer (G0 approval 2026-10-30, `revision/meetings/G0_minutes.md`): draft approved.

### 1.2 Candidate catalogue

- The candidate set is the **full catalogue**, including every cold item of the evaluated
  set. It is identical for every method (plan v4 §8.1).
- The padding index 0 is never a candidate. This follows the legacy evaluator
  (`evaluation/evaluator.py:69` sets its score to −∞) `[obs]`; plan v4 does not state it.
- Each `.npz` records `n_candidates`. Fairness line 2 requires equal values within a table.
- The only reduced candidate set is the checkpoint-selection pass of §1.1.1.

### 1.3 Tie policy and metrics `[APPROVED D1 — G0, 2026-10-30]`

**1.3.1 Score ties.**
- σ = 0 for every method. σ = 0.05 appears only in the sensitivity analysis: the E1 σ sweep,
  plan v4 §8.6.
- The primary metrics are tie-aware expected values (McSherry and Najork, ECIR 2008).
- Cold-item scores are **computed once per category and then broadcast** to the items of that
  category. GPU matrix multiplication does not guarantee identical floats for two identical
  rows (plan v4 §8.1), so the evaluator never relies on that.

**1.3.2 Definitions.** For a query with target t and target score s_t, over the candidate
set of §1.2:
- g = number of candidates whose score is strictly greater than s_t;
- e = number of candidates other than t whose score equals s_t.

Under uniformly random ordering within the tie block, the rank of t is uniform on
{g+1, …, g+e+1}.

**1.3.3 Expected metrics at cut-off K** (K = 20 in every reported table):

$$\mathbb{E}[\mathrm{HR@}K] = \min\!\left(1,\ \max\!\left(0,\ \frac{K-g}{e+1}\right)\right)$$

$$\mathbb{E}[\mathrm{MRR@}K] = \frac{1}{e+1}\sum_{r=g+1}^{\min(g+e+1,\,K)} \frac{1}{r}$$

$$\mathbb{E}[\mathrm{NDCG@}K] = \frac{1}{e+1}\sum_{r=g+1}^{\min(g+e+1,\,K)} \frac{1}{\log_2(r+1)}$$

Plain-text form:

```
E[HR@K]   = min(1, max(0, (K - g) / (e + 1)))
E[MRR@K]  = 1/(e+1) * sum_{r=g+1}^{min(g+e+1, K)} 1/r
E[NDCG@K] = 1/(e+1) * sum_{r=g+1}^{min(g+e+1, K)} 1/log2(r+1)
```

An empty sum (g + 1 > K) is 0. With one relevant item per query, the NDCG ideal gain is 1,
as the formula implies.

**1.3.4 Bounds and index order.**
- *Optimistic bound*: the rank-based metric at rank g+1.
- *Pessimistic bound*: the rank-based metric at rank g+e+1.
- For a single rank r, the metric values are HR = 1[r ≤ K], MRR = 1[r ≤ K]/r, and
  NDCG = 1[r ≤ K]/log2(r+1).
- Both bounds are reported alongside the expected value, under the name "optimistic /
  pessimistic bound under tied scores". CatReach@20 is dropped because it equals the
  optimistic bound (plan v4 §2 item 8).
- **Index order** is used only to reproduce the original M2TRec evaluation (E1 "policy ×
  method" table). It is never a primary number.

**1.3.5 Aggregation.**
- A dataset-level value is the mean of the per-query values over the query set.
  - Overall: all evaluated queries.
  - Cold: queries whose target is in `meta.cold_items`.
  - Warm: the remaining queries.
- This is the convention of the legacy evaluator (`evaluation/evaluator.py:52, 127`) `[obs]`.

**1.3.6 Mandatory evaluator tests (K = 20).** The 9 values below are 3 metrics × 3 cases
(plan v4 §8.1, line 259; skill `analysis-script`):

| Case | g | e | E[HR@20] | E[MRR@20] | E[NDCG@20] |
|---|---|---|---|---|---|
| Tie block fully inside the top-20 | 3 | 5 | 1 | 0.165939 | 0.353927 |
| Tie block starts right after position 20 | 20 | 4 | 0 | 0 | 0 |
| Tie block straddles position 20 (exactly one rank inside) | 19 | 3 | 0.25 | 0.0125 | 0.056918 |

- Acceptance: every test matches to the last printed digit (plan v4 step 1.2).
- The test suite also includes a hand-computable fixture with 12 items and 3 categories
  (`tests/fixtures/tiny/`, plan v4 step 1.2).
- While drafting, Claude recomputed the 9 values in catpro_env (Python 3.10.20), with both
  the closed forms above and a brute-force average over the uniform rank. All 9 agree with
  the table. The lasting check is the step-1.2 test suite.

**1.3.7 Interpretation limit.** A tie-aware value is the expectation of a uniform random
tie-breaking mechanism. It is not evidence that a model distinguishes cold items within one
category (plan v4 §8.6, line 314).

Question for thầy Hậu (P1-Q3): plan v4 does not define "index order" exactly.
- Draft: ascending item id within the tie block, which gives rank = g + 1 + the number of
  tied candidates with a smaller id.
- The legacy evaluator ranks with `torch.topk` (`evaluation/evaluator.py:74`) `[obs]`. Its
  order among equal scores is not documented as index order `[inference]`, so whether this
  policy reproduces the submitted M2TRec numbers is to be checked, not assumed.

Answer (G0 approval 2026-10-30, `revision/meetings/G0_minutes.md`): draft approved (ascending item id within the tie block).

Question for thầy Hậu (P1-Q4): plan v4 fixes test values only for the expected metrics.
Should the step-1.2 suite also lock the optimistic and pessimistic values for the same three
cases?

Provisional default (Claude proposal, to be confirmed by thầy Hậu when approving v2, before the first E5 run; `revision/meetings/G0_minutes.md`): yes, the suite also locks the optimistic and pessimistic values.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): provisional default confirmed.

### 1.4 Metric roles `[APPROVED D1 — G0, 2026-10-30]`

| Role | Metric | Use |
|---|---|---|
| Primary | Cold HR@20, tie-aware expected | Always reported together with Overall HR@20. The main test family (Part 2 §2.5) uses it |
| Always paired | Overall HR@20, tie-aware expected | Reported next to Cold HR@20 in every table |
| Secondary, descriptive only, never tested | MRR@20, NDCG@20 (tie-aware expected), Warm HR@20, CatHit@20 | Descriptive tables and text |
| Reported alongside | Optimistic and pessimistic bounds; index order (E1 only) | Descriptive |

CatHit@K is the share of cold queries whose target category is among the top-K categories.
Categories are ranked by category score: h_s · p_c for CatPro-CL and h_s · cat_emb[c] for
M2TRec (plan v4 §8.6, E2).

### 1.5 Preprocessing policy per branch `[APPROVED D17 — G0, 2026-10-30]`

Plan v4 §1 (line 26) fixes D17 at the G0 meeting, once step 0.4 has shown whether S14–S18
hold on the server code. The policy below is the plan v4 recommendation. It assumes the
S-items are confirmed as described in plan v4 §9 for d81d8b7. If step 0.4 finds otherwise,
this section is revised before the lock.

| Item | Legacy | Corrected |
|---|---|---|
| Purpose | Reproduce and explain the submitted numbers (Tables VI, VIII) | Main evidence of the revision |
| Code, preprocessing, checkpoints | Those that produced the submitted numbers (located at G0 0.1), unchanged | Revision-branch code with the step-1.1 patch; preprocessing as run |
| S14 CellPhones split (code: last 10% of sessions as test, random 10% of the rest as validation) | Unchanged | Unchanged. Only the description is fixed (IV-B); random validation goes in the limitations |
| S15 RR split by visitorid order (`split_profile.py` characterises it) | Unchanged | Unchanged. Only the description is fixed (IV-B); the risk of training on later sessions goes in the limitations (K10) |
| S16 frequency filter counted on train after the split (Diginetica, Yoochoose) | Unchanged | Unchanged. Only the description is fixed, per dataset |
| S17 merging of consecutive duplicates (not found in `preprocessing/`) | Unchanged | Unchanged. Only the description is fixed, to match the code that ran |
| S18 RR category ids start at 0 | Kept. Numbers unchanged; the caption carries the affected counts | Fixed at load time by `--cat_offset` (§1.5.1) for every run of every method |
| Evaluation | σ = 0, tie-aware (§1.3) on re-evaluation | σ = 0, tie-aware (§1.3) |
| Checkpoint rule | Original, per method (§1.1.2) | Common rule (§1.1.1) |
| Reported in | Development table (split 42) and component analysis (Table VIII) | VCP, 10 partitions, main results table, new Fig. 2 |

**1.5.1 S18 fix: specification of the load-time flag** (plan v4 §3 line 62, §9 S18,
step 1.1).

1. Flag `--cat_offset`. It is **off by default**, and legacy runs never set it
   (`CLAUDE.md` §5.8; plan v4 step 1.1).
2. The fix is applied in `catprocl/data_loader.py` at line 176, where `item2cat` is built,
   before `cat2items_warm` is built at line 179 `[obs]`. All three learned methods load data
   through this function:
   - CatPro-CL, via `catprocl/train.py`;
   - the M2TRec-style fallback (`baselines/m2trec.py:64`) `[obs]`;
   - LetItGo (`baselines/letitgo.py:61`) `[obs]`.
3. The offset adds 1 to every category id, and only when the minimum category id is 0.
   After the offset the loader checks **1 ≤ id ≤ n_cats** for every item; n_cats comes from
   `meta.json` (`data_loader.py:186`) `[obs]`.
4. The files on disk are never changed. The partition generator and the VCP builder read the
   original 0-based files.
   - No re-preprocessing is needed.
   - The cold designation does not change, because category identity is preserved
     (plan v4 §3).
5. Why the fix is needed (plan v4 §9 S18 evidence):
   - The CatPro-CL prototype bank leaves slot 0 unused (`catprocl/prototype_bank.py:43–44,
     64–65`) `[obs]`.
   - In M2TRec and LetItGo, `cat_emb` declares `padding_idx=0` (`baselines/m2trec.py:142`,
     `baselines/letitgo.py:118`) `[obs]`.
   - As a result, cold items in category 0 get a zero vector in CatPro-CL and in the
     M2TRec-style fallback, and lose their category representation in LetItGo.
6. Scope count: `s18_count.py` (G0 step 0.4) counts the items, cold items, test queries and
   cold queries whose target category id is 0. The counts go into the development-table
   caption and into "Additional corrections".
7. In the legacy branch, E6 treats RR category 0 as a group whose prototype is zero.
8. `s18_count.py` establishes which datasets have a minimum category id of 0. Plan v4
   expects only RetailRocket.

Question for thầy Hậu (P1-Q5): plan v4 says "check 1 ≤ id ≤ n_cats" but does not say what
happens on failure. Draft: the run stops before training and writes no result JSON.

Answer (G0 approval 2026-10-30, `revision/meetings/G0_minutes.md`): draft approved (also QĐ-2.4).

Question for thầy Hậu (P1-Q6): S10 says "unify use_amp for every new run" but gives no
value.
- Which value do corrected-branch runs use?
- The legacy code is unchanged and keeps its own value. At d81d8b7 the five
  `configs/catprocl_yoochoose*.yaml` files have no `use_amp` key, so the default
  `cfg.get("use_amp", True)` applies on CUDA (`catprocl/train.py:191`) `[obs]`.

Provisional default (Claude proposal, to be confirmed by thầy Hậu when approving v2, before the first E5 run; `revision/meetings/G0_minutes.md`): `use_amp = false` for every corrected-branch run, as in the E11 runs; legacy runs keep their original value.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): provisional default confirmed.

### 1.6 Result labels `[APPROVED D17 — G0, 2026-10-30]`

| Label | Meaning | Caption wording | Appears in |
|---|---|---|---|
| legacy | Submitted code and data, re-evaluated under §1.3; new legacy runs as in §1.1.2 | "re-evaluated, submitted pipeline" | Development table (split 42); component analysis (Table VIII), with the S18-affected item and query counts |
| corrected | S18 fix plus this protocol | "corrected pipeline" | VCP, 10 partitions, main results table, new Fig. 2 |
| as submitted | Numbers copied unchanged from the submitted JSON (σ = 0.05); nothing is re-run | "as submitted" | Comparison with the submission when no checkpoint is left: the old landscape in the Supplementary, the R2-M5 ratios, rows of methods shown to have no tied scores |

Rules:
- No table mixes labels.
- Every table caption states its label.
- Legacy numbers appear only in the development table and the component analysis
  (plan v4 §2 item 3, §3).

Question for thầy Hậu (P1-Q7): plan v4 §3 lists "rows of methods shown to have no tied
scores" under "as submitted", but no table may mix labels.
- Option 1: when a checkpoint exists, such rows are re-evaluated and labelled legacy.
- Option 2: they appear only in a separate as-submitted table.

Provisional default (Claude proposal, to be confirmed by thầy Hậu when approving v2, before the first E5 run; `revision/meetings/G0_minutes.md`): Option 1 where a checkpoint exists; otherwise the row appears only in a separate as-submitted table.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): provisional default confirmed.

### 1.7 Fairness checklist (8 lines, plan v4 §8.1)

Fill it for every results table before the table goes into the paper.
- Every corrected-branch table must meet all 8 lines.
- The legacy development table may fail line 4 (S9), line 6 (old grid selected on test;
  M2TRec untuned) and line 8 (use_amp, S10). Its caption states every failed line.

| # | Condition | How checked | Corrected | Legacy development table |
|---|---|---|---|---|
| 1 | Same split files and same cold-item set | File hashes in `runs_manifest.csv` (`data_hash`) | Required | Required |
| 2 | Same candidate catalogue | `n_candidates` in the `.npz` files is equal | Required | Required |
| 3 | Same evaluator and tie policy | `evaluator_version` in the JSON | Required | Required |
| 4 | Same checkpoint rule | `ckpt_rule` in the JSON | Required | May fail (S9); stated in caption |
| 5 | Same side information: one flat category label per item | Input description of each method in Section IV-C | Required | Required |
| 6 | Declared tuning budget | CatPro-CL 20 configurations; M2TRec 9 configurations; SR-GNN at the paper's settings `[APPROVED D2, D4 — G2, 2026-11-06]` | Required | May fail (old grid selected on test; M2TRec untuned); stated in caption |
| 7 | Same model seed on the same partition | Seed table in Part 2 §2.4 `[APPROVED D3 — G0, 2026-10-30]` | Required | Required |
| 8 | Same branch, same preprocessing, same use_amp | `branch`, `data_hash`, `use_amp` in the JSON | Required | May fail (use_amp, S10); stated in caption |

### 1.8 Required JSON provenance fields

Every result JSON written by a new run or a re-evaluation carries the seven fields below.
The fairness checklist needs them (plan v4 §8.1; skill `analysis-script`).

| Field | Meaning | Used by |
|---|---|---|
| `evaluator_version` | Version identifier of the tie-aware evaluator (step 1.2) that computed the metrics | Line 3 |
| `branch` | `legacy` or `corrected` | Line 8; `check_run.py` |
| `protocol_version` | The version of this file that governs the run (v1 or v2), as recorded with its hash in `revision/decisions.md` | Audit trail |
| `ckpt_rule` | The checkpoint rule used: the method's original rule (legacy, §1.1.2) or the common rule (corrected, §1.1.1) | Line 4; `check_run.py` |
| `use_amp` | Whether AMP was in effect for the run | Line 8 |
| `data_hash` | Hash of the data files used by the run | Lines 1 and 8 |
| `commit` | Git commit of the code that ran | Reproducibility |

Further checks:
- **Run identity.** The JSON also carries dataset, branch, λ, ρ, σ, partition seed and model
  seed. `check_run.py` compares them with the matching `runs_manifest.csv` row (plan v4 §5).
  The manifest columns already include `lambda, rho, sigma, partition_seed, model_seed,
  commit, data_hash` `[obs]`.
- **VCP runs.** The JSON contains no test key, and `vcp/sessions_test.txt` is empty
  (`CLAUDE.md` §5.1; plan v4 §8.2).

Question for thầy Hậu (P1-Q8): plan v4 does not define two of these fields.
- Draft for `data_hash`: sha256 over the 7 unified files of the evaluated directory, the same
  hash as in the manifest.
- For a re-evaluation JSON, `commit` is ambiguous: it could be the commit that trained the
  checkpoint or the commit of the evaluator. Draft: record both, under two keys.

Answer (G0 approval 2026-10-30, `revision/meetings/G0_minutes.md`): draft approved (`data_hash` over the 7 unified files; `train_commit` and `eval_commit`).

### 1.9 Checkpoint naming rule

- Plan v4 step 1.1 and S6 require every new checkpoint name to encode **λ, ρ, σ, partition
  seed and model seed**.
- The current name `{ds}_{ablation}_seed{seed}_best.pt` (`catprocl/train.py:579–580`)
  `[obs]` collides across λ and ρ.
- Skill `server-run` uses the stem below for the `.pt`, the result JSON, the `.npz` and the
  log. It also includes dataset, method and branch:

```
{dataset}_{method}_{branch}_l{λ:.2f}_r{ρ:.2f}_s{σ:.2f}_p{partition_seed}_m{model_seed}
```

- No run overwrites an existing checkpoint (`CLAUDE.md` §5.7). New runs never write into the
  legacy checkpoint directory (skill `server-run`).
- M2TRec and LetItGo save their best checkpoint to disk (step 1.1). At d81d8b7 they keep it
  in RAM only (`m2trec.py:370`, `letitgo.py:280`) `[obs]`.
- The rule applies to new runs of both branches. `[inference]` Plan v4 puts the name change
  in the common step-1.1 patch, and the change does not alter training.

Question for thầy Hậu (P1-Q9): two naming points are open.
- M2TRec tuning (E5b) varies `mask_prob` and `λ_mask`. Should they fill the `r` and `l`
  slots of the stem, or get their own slots? Without them, the 9 E5b configurations would
  share one name per seed.
- Which value fills the partition-seed slot for VCP runs? The VCP is built on split 42 with
  C_val seed 4242 (plan v4 §8.2).

Provisional default (Claude proposal, to be confirmed by thầy Hậu when approving v2, before the first E5 run; `revision/meetings/G0_minutes.md`): M2TRec gets its own slots `mp{mask_prob}_lm{lambda_mask}`; VCP runs fill the partition slot with `vcp4242`.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): provisional default confirmed.

### Open questions for the G0 meeting (index; answered 2026-10-30, see the answer under each question)

| ID | Section | Topic |
|---|---|---|
| P1-Q1 | 1.1 | Selection metric (tie-aware or plain HR@20) and strict improvement |
| P1-Q2 | 1.1 | Maximum epochs for corrected runs |
| P1-Q3 | 1.3 | Exact definition of index order |
| P1-Q4 | 1.3 | Locking bound values in the evaluator tests |
| P1-Q5 | 1.5 | Behaviour when the `--cat_offset` guard fails |
| P1-Q6 | 1.5 | `use_amp` value for corrected runs |
| P1-Q7 | 1.6 | As-submitted rows versus the no-mixing rule |
| P1-Q8 | 1.8 | `data_hash` scope; `commit` for re-evaluation JSONs |
| P1-Q9 | 1.9 | M2TRec parameters and the VCP partition slot in the checkpoint stem |

---

## Part 2 — locked at G2 (v2)

### 2.1 Validation-cold protocol (VCP) — construction as implemented

**2.1.1 Purpose.** The validation queries of the development split (seed 42) have no cold target:
`preprocessing/cold_start_split.py` removes every cold item from every validation session
(lines 120–126 at d81d8b7) `[obs]`. Selection by a cold metric therefore needs a validation set
with cold targets. The VCP simulates the test protocol of split 42 on its validation split, in
the corrected branch only (plan v4 §8.2).

**2.1.2 Inputs.** The split-42 directory `~/data/<ds>_unified/cold_20/` (read only). C_test =
`meta.cold_items` of that directory. Its `sessions_train.txt` and `sessions_val.txt` already have
C_test removed from every session and sessions shorter than 2 dropped; for Diginetica, Yoochoose
1/64 and CellPhones this was re-checked against the unified base files (`vcp_report.md` §2);
RetailRocket has no base session files on the server `[obs]`. Yoochoose 1/64 Full is
`~/data/yoochoose_unified/cold_20` (`configs/catprocl_yoochoose.yaml`; `revision/g1/WP0_ckpt/checkpoint_map.csv`) `[obs]`.

**2.1.3 C_val** (plan v4 §8.2; `preprocessing/build_vcp.py`, builder `build_vcp@1.0`).

1. For each category c of `item2cat.json` (original ids; RetailRocket ids are 0-based on disk and
   are shifted only at load time by `--cat_offset`, which preserves category identity, Part 1
   §1.5.1), let m_c = the number of items of c that are not in C_test and occur, at any position,
   in the split-42 `sessions_train.txt`.
2. If m_c ≥ 2, choose n_c = max(1, ⌊m_c / 10⌋) items of c; if m_c < 2, choose none.
3. Randomisation: categories are visited in ascending integer id; within a category the candidates
   are sorted ascending and shuffled in place with **one** `random.Random(4242)` shared by all
   categories; the first n_c items are taken. The generator is not called for categories with
   n_c = 0.

Question for thầy Hậu (P2-Q1): plan v4 says "appear in train" without naming the file. The code
uses the split-42 train file (C_test already removed), i.e. the training data the split-42 models
actually saw. The alternative (the unified base train file) differs only for items whose every
train session was dropped by the split-42 length filter. Draft: keep the split-42 train file.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): draft approved (split-42 train file).

**2.1.4 Train VCP.** Remove C_test and C_val from every train session; drop sessions with fewer
than 2 items.

**2.1.5 Val VCP.** Remove C_test from the whole session and drop sessions with fewer than 2 items;
then remove C_val from the prefix (`session[:-1]`) but keep the target; drop the session when the
prefix becomes empty. A query whose target is in C_val is **val-cold**. Each session yields exactly
one query (target = last item), as in `preprocessing/build_graphs.py` `[obs]`.

Question for thầy Hậu (P2-Q2): plan v4 does not say what happens when the whole prefix is C_val.
The code drops such sessions, which is the rule `cold_start_split.py` applies to test sessions
(lines 111–117 at d81d8b7). The counts are in the table below. Draft: keep.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): draft approved (such sessions are dropped).

**2.1.6 Other files.** `sessions_test.txt` is written **empty** (0 bytes). `meta.json` is the
split-42 meta with `cold_items` = sorted(C_val ∪ C_test), `n_train`, `n_val`, `n_test` = 0,
`partition_seed` = `"vcp4242"` and a `vcp` block (seed, fraction, C_val list, source hash).
`item2cat.json`, `cat2items.json`, `cat_parent.json` are byte-identical copies. Because
`meta.cold_items` contains C_val, prototype initialisation (`catprocl/data_loader.py`
`cat2items_warm`; plan v4 cites lines 175–182 at d81d8b7) and the PSM cold-category mask
(`catprocl/train.py` `cold_cat_mask`; plan v4 cites lines 309, 421) treat C_val as cold `[obs]`.

**2.1.7 Runs on VCP.** Every VCP run uses `--skip_test --cat_offset --ckpt_rule corrected
--use_amp false` and σ = 0 (`--perturbation_std 0` for CatPro-CL and SR-GNN).
- `catprocl/train.py` and `baselines/m2trec.py` refuse a VCP directory without `--skip_test`, and
  refuse `--ckpt_rule corrected` without `--cat_offset`; `train.py` also refuses it with σ ≠ 0.
- `tools/check_run.py` fails any VCP JSON that has a key starting with "test", that lacks
  `skip_test = true`, whose `partition_seed` is not `vcp4242`, or whose directory has a non-empty
  `sessions_test.txt`; for every corrected-branch JSON it also requires `ckpt_rule` = the common
  rule, `evaluator_version` = `tieaware@1.0`, `use_amp` = false, `sigma` = 0, and the fields
  `train_commit`, `data_hash_full`, `vcp`, `selection`.
- `letitgo.py` implements the common rule since 2026-10-30 (patch worktree, `tests/test_letitgo_ckpt_rule.py`); the cold vector of category c is the row `cat_emb[c] + δ` of its lowest-id cold item (cold δ are identical within a category, S12; JSON key `cold_vector`) `[PENDING G2-34: deferred to G3 step 3.3, with E4-LetItGo]`. LetItGo runs no VCP line (plan v4 §8.3).

**2.1.8 Checkpoint selection on VCP** = Part 1 §1.1.1 `[CONFIRMED P1-Q1 — G2, 2026-11-06]`: tie-aware expected
HR@20 on the validation queries whose target is warm, with every id of `meta.cold_items`
(C_val ∪ C_test) removed from the ranking and the padding id never a candidate; patience 5; an
epoch replaces the best only on a strict improvement; the first evaluated epoch is always the
first best. Implemented in `evaluation/ckpt_rule.py` (`selection_metrics`, `Selector`); the JSON
records it in `ckpt_rule` (`corrected:tieaware@1.0:expected_HR@20|val_warm_targets|cold_candidates_removed|strict_gt|patience5`)
and in the `selection` block.

**2.1.9 Reported VCP metrics.** At the selected checkpoint, Val VCP is evaluated on the full
catalogue (Part 1 §1.2), σ = 0, tie-aware expected values with optimistic and pessimistic bounds
(Part 1 §1.3), with the cold representation of each method for every item of C_val ∪ C_test
(CatPro-CL: prototype p_c; M2TRec-style fallback: `cat_emb[c]`; SR-GNN: its own ID rows). Cold
scores are computed once per category and broadcast (`evaluation/ckpt_rule.py::full_eval`).
- **Val-Cold HR@20**: mean over val-cold queries.
- **Val-Overall HR@20**: mean over all Val VCP queries.
- Written to the JSON key `val_at_best` and to a per-query `.npz` (`{run_stem}_val.npz`).
- The 90% reference is the mean Val-Overall HR@20 over 3 seeds of SR-GNN trained on Train VCP
  (line E5-SRGNN). Question for thầy Hậu (P2-Q3): which 3 seeds? Draft: 42, 0, 1, the seeds of
  stages 1 and 2 (§2.2.4). Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): draft approved (42, 0, 1).

**2.1.10 Differences from the test protocol** (reported in the Supplementary Material and in
"Discussion and Limitations"): the VCP removes more of the catalogue from training than split 42
(designated-cold share below); categories with m_c < 2 have no val-cold item; validation sessions
whose prefix is entirely C_val are dropped; val-cold queries are validation queries (time-based
for Diginetica and Yoochoose; S14 and S15 describe the CellPhones and RetailRocket splits). The
binomial standard error √(h(1 − h)/n_v) of Val-Cold HR@20 is reported only to describe the
precision of the VCP (an upper bound, since per-query tie-aware HR lies in [0, 1]); it plays no
role in selection (plan v4 §8.2).

**2.1.11 Built directories, counts and hashes** (generated from `revision/g2/vcp_report.json` by
`revision/g2/scripts/fill_protocol_v2_draft.py`; full per-file sha256 list in
`revision/g2/vcp_hashes.csv`; acceptance checks in `revision/g2/vcp_report.md`).

<!-- BEGIN generated:vcp_table -->

Generated 2026-10-30 10:54 UTC (VCP report) by `revision/g2/scripts/fill_protocol_v2_draft.py`.

| Quantity | RetailRocket | Diginetica | Yoochoose 1/64 | CellPhones |
|---|---|---|---|---|
| Source (split 42) | `~/data/retailrocket_unified/cold_20` | `~/data/diginetica_unified/cold_20` | `~/data/yoochoose_unified/cold_20` | `~/data/amazon_cellphones_unified/cold_20` |
| Source data_hash (16 hex) | `330fe05992d80b40` | `656f2339e6f7d982` | `a4546874a152e325` | `ac0999787956fe2d` |
| VCP directory | `~/data/retailrocket_unified/vcp` | `~/data/diginetica_unified/vcp` | `~/data/yoochoose_unified/vcp` | `~/data/amazon_cellphones_unified/vcp` |
| VCP data_hash (16 hex) | `1a8c06a3b9c42bbd` | `da9a79b07b20a526` | `4dbe35e8df28d5da` | `b8ee8329ca7ea9b7` |
| VCP data_hash_full (sha256 over the 7 files) | `1a8c06a3b9c42bbd8bcee6e9f167cbb8a9e78b9044453aa089b43d4f5180d763` | `da9a79b07b20a526e2cbde9e4b52e335cc4136c68d776f2f104caea81421a781` | `4dbe35e8df28d5daf58defe1cb635aa922a49f1b3ed99f1e61f4c6eafdd25495` | `b8ee8329ca7ea9b71a1a0f164964337958b8365a0b07b21f25784ff10386e35c` |
| Catalogue items | 44,184 | 40,473 | 7,203 | 31,616 |
| \|C_test\| | 8,705 | 8,036 | 1,440 | 6,338 |
| \|C_val\| | 3,428 | 3,179 | 570 | 2,492 |
| \|C_val ∪ C_test\| (meta.cold_items) | 12,133 | 11,215 | 2,010 | 8,830 |
| Designated-cold share, split 42 → VCP | 19.70% → 27.46% | 19.86% → 27.71% | 19.99% → 27.91% | 20.05% → 27.93% |
| Share of catalogue absent from train, split 42 → VCP | 20.09% → 27.89% | 19.86% → 27.73% | 20.03% → 27.96% | 20.63% → 28.57% |
| Train sessions, split 42 → VCP | 187,116 → 168,040 | 152,449 → 143,017 | 69,509 → 62,600 | 128,785 → 114,136 |
| Validation queries, split 42 → VCP | 23,356 → 21,860 | 9,706 → 9,376 | 6,000 → 5,619 | 14,202 → 13,333 |
| Val-cold queries n_v | 1,548 | 860 | 709 | 1,200 |
| Warm-target val queries (selection pass) | 20,312 | 8,516 | 4,910 | 12,133 |
| Val sessions dropped (prefix entirely C_val) | 1,496 | 330 | 381 | 869 |
| Categories with m_c < 2 (m_c = 0 / 1) | 163 (103 / 60) | 221 (137 / 84) | 4 (4 / 0) | 44 (42 / 2) |
| Binomial SE estimate at h = 0.5 | 0.0127 | 0.0170 | 0.0188 | 0.0144 |
| All step-2.1 checks | pass | pass | pass | pass |

sha256 of the 7 VCP files (the empty `sessions_test.txt` has the sha256 of the empty string):

| Dataset | sessions_train.txt | sessions_val.txt | sessions_test.txt | item2cat.json | cat2items.json | cat_parent.json | meta.json |
|---|---|---|---|---|---|---|---|
| RetailRocket | `47a7df752ecd1e7a…` | `ea9c01346b8a9efb…` | `e3b0c44298fc1c14…` | `10caf10e1e9263ab…` | `8c840dfd52800244…` | `813b729c0399a5c7…` | `0b0a3adfdea0a025…` |
| Diginetica | `f90c1bc53e5be0d7…` | `47d1462f522ee8d4…` | `e3b0c44298fc1c14…` | `8386949fbaca71cf…` | `34fd68a81f21c306…` | `584b5118ba5f43f4…` | `927e7a1fda96469b…` |
| Yoochoose 1/64 | `09e3b0c3b4080e87…` | `93db281ca4824766…` | `e3b0c44298fc1c14…` | `c8d96d88156000b9…` | `8de3f5bc537d0cda…` | `57d9c78824c82a78…` | `247276716f5b8796…` |
| CellPhones | `bbd7228fda260dd4…` | `6326a2a15574f3f4…` | `e3b0c44298fc1c14…` | `802eadf9b9cc530c…` | `c0bdf1542b53718b…` | `6f9acd777449adc7…` | `67ce0a563eea73fb…` |

Full 64-hex values: `revision/g2/vcp_hashes.csv`.

Code as committed (branch `revision-g1-patch`, commit `9345fbfe91e16ca6a70a3126b724d057cbd24a46`,
2026-11-06; sha256 of each file in that commit. The draft of 2026-10-30 listed earlier hashes for
`ckpt_rule.py`, `train.py`, `m2trec.py` and `run_meta.py`, which changed afterwards in the same
uncommitted worktree: `test_npz`, the LetItGo rule and `PROTOCOL_VERSION = "v2"`):

| File | sha256 |
|---|---|
| `preprocessing/build_vcp.py` | `85e535643660237a39ece761479fc30360fa0c6aaf5a9f0c14704d1e5ff1fd5e` |
| `evaluation/ckpt_rule.py` | `24565de14683f38623e7405fbd6fd96cb1938c5a9fac3c9ec69b3d2f0eae70cb` |
| `evaluation/tieaware.py` | `3706280ae379aa69d0696abf371bc8ae74489e52db2f1c91c53130da019df778` |
| `catprocl/train.py` | `82c63ae9b0df107239e2422f2ff1d5c0f052c8ea871272f6e0437ceb982e6267` |
| `baselines/m2trec.py` | `e3e04569d49f1aab06c389a9558f241addd87ba9ee232aaa44805a8bde2a521a` |
| `baselines/letitgo.py` | `3c81f660eb3ebf45a7c3637d8270085cc1bb79020308ebf88bc6b8db06c1b817` |
| `catprocl/run_meta.py` | `11c6638de6142af2980c0c8386b30a9089d468f7b40bdfd9b39854fdfeda6a04` |
| `tools/check_run.py` | `24903d4b14fbd55ba47349aa69ad4485a525d190d722ac088941aeb0d4a640de` |

<!-- END generated:vcp_table -->

### 2.2 CatPro-CL grid, selection criteria and stages `[APPROVED D2, option (a) — G2, 2026-11-06]`

**2.2.1 Grid of 20 configurations** (plan v4 §8.3). λ = `catprocl.lambda_proto` (InfoNCE weight),
ρ = `catprocl.mask_prob` (PSM probability). Every configuration runs `catprocl/train.py
--ablation A11 --lambda_proto λ --mask_prob ρ --perturbation_std 0` (the component configs of
Table VIII run the same way, e.g. `configs/ablation_components/rr_no_both.yaml`) `[obs]`.

| Block | λ | ρ | Count | Notes |
|---|---|---|---|---|
| Reduced former grid | 0.1, 0.3, 0.5 | 0.05, 0.2, 0.5 | 9 | includes the former operating point (0.5, 0.05) |
| Low-intensity region | 0, 0.01, 0.05 | 0, 0.01, 0.05 | 9 | includes (0, 0) = Prototype Substitution Only and (0, 0.05) = PSM only |
| Axis points | 0.1, 0.3 | 0 | 2 | |
| **Total** | | | **20** | |

- The former 5 × 6 grid (λ 0.1–0.5, ρ 0.05–0.5) is reduced by keeping both end points and one
  interior point of each axis, without looking at test results; the whole 20-point grid was
  nevertheless designed after the test results of the submission were seen, and the letter says
  so (plan v4 §8.3, letter template 4).
- Every other hyperparameter is fixed at the value of `configs/catprocl_<ds>_a11.yaml` /
  `configs/catprocl_yoochoose.yaml` (hidden 128, 1 GNN step, lr 0.001, weight decay 1e-5,
  batch 100, gradient clip 5, EMA momentum 0.99, temperature 0.1, maximum 30 epochs, patience 5),
  with σ = 0 and `use_amp = false` `[CONFIRMED P1-Q6 — G2, 2026-11-06]`.
- When λ = 0 the InfoNCE term is still computed with weight 0 (S12) `[obs]`; when ρ = 0 PSM is
  inactive (`mask_prob > 0` guard in `train.py`) `[obs]`.
- **No grid extension.** If the selected configuration lies on the boundary (λ = 0.5 or ρ = 0.5),
  this is stated in the limitations.

**2.2.2 Criteria** (plan v4 §8.3, D2).
- **S-Cold**: the configuration with the highest mean Val-Cold HR@20.
- **S-Con90**: the configuration with the highest mean Val-Cold HR@20 among those whose mean
  Val-Overall HR@20 ≥ 0.90 × the SR-GNN reference of §2.1.9; if none qualifies, S-Con90 is
  recorded as "not feasible".

**2.2.3 Which criterion is primary `[APPROVED D2, option (a) — G2, 2026-11-06]`** — both options run exactly the same runs; they
differ only in which configuration is the main result and enters the main test family (§2.5).

| | Option (a) — plan v4 recommendation | Option (b) |
|---|---|---|
| Main result | S-Cold | S-Con90; if not feasible, S-Cold, stated explicitly |
| S-Con90 on the 10 partitions | Mandatory if feasible, reported next to S-Cold (line E4-SCon90) | It is the main configuration |
| Main test family (§2.5) | S-Cold − M2TRec | S-Con90 − M2TRec (or S-Cold if infeasible) |
| Consequence (plan v4 §12) | — | The paper is repositioned around a balanced operating point; the main table depends on the 90% threshold being feasible |

Scenario K4 is expected: in the submitted grid the highest Cold of every dataset lies at λ = 0.5
(ρ 0.2–0.5), where Overall is only about 36% (RR) and 30% (Digi) of SR-GNN (plan v4 §8.3, §10).
The G0 minutes ask thầy Hậu to choose D2 **before seeing any VCP number**. D2 = option (a) was
chosen at G2 (2026-11-06), before any E5 or E5b run existed (`revision/meetings/G2_minutes.md`, G2-1).

**2.2.4 Two stages** (plan v4 §8.3).
1. Stage 1 (line E5-s1, 80 runs): the 20 configurations × model seed 42 × 4 datasets.
2. Stage 2 (line E5-s2, at most 48 runs): for each dataset, the top 3 configurations under each
   criterion by stage-1 value (S-Con90 among the configurations feasible at stage 1); their union
   (at most 6) gets model seeds 0 and 1.
3. Final choice on the 3-seed means (42, 0, 1); the feasibility of S-Con90 is re-checked on the
   3-seed mean Val-Overall.

Question for thầy Hậu (P2-Q4): two cases are not specified. (i) Exact ties in a stage-1 ranking:
draft = smaller λ, then smaller ρ (the near-tie order of §2.2.5). (ii) Fewer than 3 configurations
feasible for S-Con90 at stage 1: draft = take all feasible ones; if none, S-Con90 is "not feasible"
unless stage 2 of the S-Cold candidates makes one feasible on 3-seed means, which is then reported
but not searched further.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): drafts (i) and (ii) approved. Case (iii), not covered by the draft (agenda G2-23): when
configurations are feasible at stage 1 but every S-Con90 candidate fails the feasibility re-check on
3-seed means, S-Con90 is recorded as "not feasible"; S-Cold candidates that are feasible on 3-seed
means are listed in a note only. This is the behaviour of `tools/g3/select_e5.py`.

**2.2.5 Near-tie rule** (plan v4 §8.3). For each criterion separately:
- s = pooled standard deviation across the 3 seeds of that criterion's final candidates =
  √(mean over candidates of the per-candidate sample variance, ddof = 1). The pooled value is used
  because an SD from 3 seeds of one configuration is very uncertain.
- Every candidate whose mean Val-Cold HR@20 is at most s below the leader forms the near-tie group.
- Within the group, choose the highest mean Val-Overall HR@20; if still equal, the smaller λ, then
  the smaller ρ.

**2.2.6 Reporting.** A stability table (values and ranks per seed for every final candidate); the
Pareto frontier between Val-Cold and Val-Overall, descriptive only; the selected configuration is
called "best under the stated search protocol". The locked configuration goes to
`revision/locked_config.json` (G3 step 3.3, Part 3) before any partition is generated.

### 2.3 M2TRec-style category fallback grid (E5b) `[APPROVED D4 — G2, 2026-11-06]`

D4 (plan v4 §12): rename the baseline "M2TRec-style category fallback", describe it correctly
(S2), make E5b mandatory (60 runs), keep E14 optional. Approved at G2 (2026-11-06, G2-10); E14 is not run.

| Item | Value |
|---|---|
| Grid | `mask_prob` ∈ {0.10, 0.15, 0.30} × `λ_mask` ∈ {0.25, 0.5, 1.0} = 9 configurations (current defaults 0.15 and 0.5, `baselines/m2trec.py` lines 440–441 at d81d8b7) |
| Fixed | Script defaults: d 128, 2 heads, 2 layers, dropout 0.1, lr 0.001, weight decay 1e-5, batch 100, maximum 30 epochs, patience 5, gradient clip 5 |
| Data, rule, evaluator | Same VCP, same common checkpoint rule (§2.1.8), same tie-aware evaluation (§2.1.9) as CatPro-CL |
| Criterion | Val-Cold HR@20 (S-Cold only) |
| Stage 1 (E5b-s1) | 9 configurations × seed 42 × 4 datasets = 36 runs |
| Stage 2 (E5b-s2) | top 3 configurations + seeds 0 and 1 = 24 runs |
| Final choice | 3-seed means and the near-tie rule of §2.2.5 (s pooled over the 3 final M2TRec candidates; tie on Val-Overall broken by smaller `λ_mask`, then smaller `mask_prob`) |
| Run stem | `{ds}_M2TRec_corrected_mp{mask_prob:.2f}_lm{λ_mask:.2f}_s0.00_p{partition}_m{seed}` `[CONFIRMED P1-Q9 — G2, 2026-11-06]` |

Question for thầy Hậu (P2-Q5): plan v4 gives the near-tie rule's last tie-break only for (λ, ρ).
Draft: `λ_mask` plays the role of λ (loss weight) and `mask_prob` the role of ρ.

Answer (G2 approval 2026-11-06, `revision/meetings/G2_minutes.md`): draft approved.

### 2.4 Seeds and partitions `[APPROVED D3 — G0, 2026-10-30]`

- **New partitions:** partition seed 100 + p, i.e. 101–110 (p = 1…10). On partition p every method
  uses model seed 10 + p (plan v4 §8.4). Partition and seed variation are thus randomised together
  (Bouthillier et al., MLSys 2021).
- Generated only after the configuration is locked (G3 step 3.4), with the patched
  `preprocessing/cold_start_split.py --ratios 20 --seed <100+p>`, which writes `cold_20_p{seed}/`,
  refuses to overwrite a non-empty directory and records `partition_seed` in `meta.json` `[obs]`;
  then sanity check, cold-item list and hashes; the partitions are never modified afterwards.
- Independence to report: every partition reuses the original test sessions of split 42; only the
  cold-item set changes, and with it which queries are cold and which test sessions are dropped
  because their prefix is entirely cold (`cold_start_split.py` lines 111–117); categories with
  at most 9 items always have exactly 1 cold item (lines 74–80), so the item of a one-item category
  is always cold; report the overlap of cold items and cold queries with split 42.

| p | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Partition seed | 101 | 102 | 103 | 104 | 105 | 106 | 107 | 108 | 109 | 110 |
| Model seed (every method) | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 |

- **VCP runs:** partition slot `vcp4242` `[CONFIRMED P1-Q9 — G2, 2026-11-06]` (`meta.partition_seed` of every
  `vcp/`); model seed 42 at stage 1, 0 and 1 at stage 2, and 42, 0, 1 for SR-GNN (P2-Q3).
- **Run stem** (Part 1 §1.9): `{dataset}_{method}_{branch}_l{λ:.2f}_r{ρ:.2f}_s{σ:.2f}_p{partition}_m{model_seed}`,
  with the M2TRec slots of §2.3. The checkpoint, JSON `run_stem`, `.npz` and log share it; no file
  is overwritten (`_v2`, `_v3`, …).
- Fairness line 7 (Part 1 §1.7) is checked against this table.

### 2.5 Statistics (plan v4 §8.5)

| Data | Quantity | Test | Wording |
|---|---|---|---|
| 10 partitions, **main family** | d_p = Cold HR@20 of CatPro-CL at the main configuration `[APPROVED D2, option (a) — G2, 2026-11-06]` (S-Cold under (a), S-Con90 under (b)) minus the tuned M2TRec-style fallback `[APPROVED D4 — G2, 2026-11-06]`; per dataset: mean, 95% t-interval with 9 df, [min, max], k/10 | Exact two-sided Wilcoxon signed-rank, `zero_method="wilcox"`; Holm across the 4 datasets | "Higher in k of 10 partitions; mean Δ = x pp (95% CI [a, b]); Holm-adjusted p = …" |
| 10 partitions, secondary family | Differences to SR-GNN + CatMean, CatPop, SessCat, LetItGo if run; the other CatPro-CL configuration versus M2TRec; Overall difference and ratio to SR-GNN | None, descriptive | Difference, interval, k/10 |
| Split 42 (legacy) | Mean ± SD (ddof = 1) over 5 seeds; k/5 wins pairing seeds in order (R2-Q2); wins/losses over the 25 cross-seed pairs (R2-M1) at the former operating point and at the RR grid minimum | Exact Wilcoxon on the 5 seed pairs as R2-Q2 asks, stating that the smallest attainable p is 0.0625; the 25 cross pairs are not tested (not independent) | "Development split (seed 42), descriptive" |

- With 10 partitions the half-width of the 95% interval is 0.72 SD of d_p (2.262/√10). The smallest
  exact Wilcoxon p is 2/1024 ≈ 0.002; the first Holm step (0.05/4 = 0.0125) passes when the rank sum
  of the opposite-sign differences is at most 3 (p = 10/1024 ≈ 0.0098).
- Only a Holm-adjusted p < 0.05 in the main family supports a claim of a statistical difference (the banned-term rule of `CLAUDE.md` §5.9 applies); otherwise difference,
  interval and k/10. The 95% intervals are not adjusted for multiplicity and are descriptive; the
  abstract and conclusion follow the Holm result.
- No two-level bootstrap, sign test or 5 × 5 Mann–Whitney.
- Tests for the statistics code (plan v4 §8.5): an all-zero difference vector gives p = 1 with
  `zero_method="wilcox"`; with `zero_method="pratt"` and `method="exact"` it gives 0.0625 (n = 5)
  and 0.0020 (n = 10), which is why "wilcox" is fixed; t-intervals are checked against scipy. Plan
  v4 quotes scipy 1.18.1; the server env `ai310` has scipy 1.15.3 `[obs]`, so the tests are run and
  pinned on the version that produces the numbers.

### 2.6 Page budget `[APPROVED D18 — G2, 2026-11-06]`

- Main PDF at most 20 pages (plan v4 §12, D18). Per-partition tables, the full grid, the σ sweep,
  VCP details (including §2.1.11), the stability table and the redrawn former landscape go to the
  Supplementary Material (plan v4 step 4.4).
- If the main PDF exceeds 20 pages (excluding Supplementary Material and appendices), the
  Editor-in-Chief is asked beforehand, per the IEEE Access FAQ; otherwise the paper may be returned
  for shortening.
- Starting point: the submitted package has 23 pages (the reviewer PDF has 26) (`CLAUDE.md` §1;
  `revision/decisions.md`, D18 note) `[obs]`.

### 2.7 Provisional defaults confirmed with v2 (G0 minutes; G2, 2026-11-06)

| ID | Provisional default | Where it acts in the code |
|---|---|---|
| P1-Q1 | Corrected checkpoint rule: tie-aware expected HR@20, warm targets, cold candidates removed, strict improvement | `evaluation/ckpt_rule.py`; `--ckpt_rule corrected` in `train.py`, `m2trec.py` |
| P1-Q4 | The test suite locks the optimistic and pessimistic values of the three protocol cases | `tests/test_ckpt_rule.py::test_protocol_cases_bounds_locked` |
| P1-Q6 | `use_amp = false` for every corrected-branch run | `train.py` default for the corrected branch; `--use_amp`; `check_run.py` fails otherwise |
| P1-Q7 | As-submitted rows: re-evaluated with the legacy label where a checkpoint exists; otherwise only in a separate as-submitted table | Tables (G4); no code |
| P1-Q9 | M2TRec stem slots `mp{mask_prob}_lm{λ_mask}`; VCP partition slot `vcp4242` | `catprocl/run_meta.py::run_stem`, `infer_partition_seed` |

### 2.8 Implementation status (committed 2026-11-06, `9345fbf`)

- Code (patch worktree): `evaluation/ckpt_rule.py` (new), `evaluation/tieaware.py` (copied from
  `revision/g1/WP1.2_eval`, `tieaware@1.0`), `preprocessing/build_vcp.py` (new),
  `catprocl/train.py`, `baselines/m2trec.py`, `catprocl/run_meta.py`, `tools/check_run.py`;
  tests `tests/test_ckpt_rule.py`, `tests/test_ckpt_rule_integration.py`, `tests/test_build_vcp.py`,
  `tests/test_tieaware.py`, fixture `tests/fixtures/vcp_tiny/`. Code sha256 values are listed in
  §2.1.11.
- The default `--ckpt_rule legacy` leaves the legacy path unchanged (checked by
  `tests/test_ckpt_rule_integration.py::test_guards_and_legacy_default`).
- Smoke tests (1 epoch per dataset × method on `vcp/`, not E5): `revision/g2/smoke_table.md`.
- Added 2026-10-30 (same worktree, uncommitted): `--ckpt_rule corrected` in `baselines/letitgo.py`
  (`tests/test_letitgo_ckpt_rule.py`); corrected-branch runs with test evaluation write
  `{run_stem}_test.npz` (JSON key `test_npz`; `tests/test_test_npz.py`); G3 tooling in `tools/g3/`
  (E5/E4 task generators writing to a staging directory, stage-2 and final selection with the
  near-tie rule, partition generator, main-family statistics; `tests/test_g3_*.py`). Full suite of
  the worktree: 65/65. The RetailRocket unified base was rebuilt from raw and verified against
  `cold_20/` (`revision/g0/server_answers_2026-10-27.md` §11).
- Committed on 2026-11-06 as `9345fbfe91e16ca6a70a3126b724d057cbd24a46` on branch
  `revision-g1-patch`, with `run_meta.PROTOCOL_VERSION = "v2"`; full suite 70/70
  (`tools/run_tests.py`, env `ai310`). Every E5, E5b and E4 task checks this HEAD and a clean tree.

### Open questions for v2 (index; answered 2026-11-06, see the answer under each question)

| ID | Section | Topic |
|---|---|---|
| P2-Q1 | 2.1.3 | Which train file defines m_c |
| P2-Q2 | 2.1.5 | Val sessions whose prefix is entirely C_val |
| P2-Q3 | 2.1.9 | Seeds of the SR-GNN 90% reference |
| P2-Q4 | 2.2.4 | Exact ties at stage 1; fewer than 3 feasible S-Con90 candidates |
| P2-Q5 | 2.3 | Last tie-break of the M2TRec near-tie rule |

## Part 3 — locked at G3 step 3.3 (v3) `[APPROVED — G3 step 3.3, 2026-11-08]`

Thầy Hậu's confirmation of the configuration below was relayed by the corresponding author on
2026-11-08 (`revision/decisions.md`). This part is committed, with `revision/locked_config.json`
and the selection outputs, **before any of the partitions 101–110 is generated** (§2.4).

### 3.1 Locked configuration

- File: `revision/locked_config.json`, schema `g3_locked_config@1`, `locked: true`,
  sha256 `2b6c61a66f59e52852052eb4604e172c2e961e30b213761aedd29a2cbb3d5ea5`.
- Source: the draft `revision/g3/selection/locked_config.draft.json` (sha256 `9f3313b4a4218823…`),
  written by `tools/g3/select_e5.py final` on 2026-11-06 07:44 UTC from the 196 VCP runs listed in
  `revision/g3/selection/inputs_final.csv` (train commit `9345fbf`, protocol commit `8232bd0`,
  D2 option (a), rule variants P2-Q4 and P2-Q5 as approved at G2). The configuration was copied
  unchanged; only `locked`, `approved_by`, `approval_record`, `status` and the `lock_*` fields
  were set.
- Every value below is a validation (VCP) value, mean over model seeds 42, 0, 1, HR@20 in %.
  No test number was read for the selection.

| Dataset | SR-GNN Val-Overall (90% threshold) | S-Cold (λ, ρ): Val-Cold / Val-Overall | S-Con90 (λ, ρ): Val-Cold / Val-Overall | Tuned M2TRec (mask_prob, λ_mask): Val-Cold / Val-Overall |
|---|---|---|---|---|
| RetailRocket | 61.53 (55.38) | **(0.30, 0.50)**: 37.50 / 17.86 | (0.10, 0.00): 12.16 / 58.18 | (0.15, 1.0): 30.85 / 11.13 |
| Diginetica | 42.89 (38.60) | **(0.30, 0.50)**: 36.14 / 7.82 | not feasible | (0.15, 1.0): 25.37 / 6.10 |
| Yoochoose 1/64 | 58.20 (52.38) | **(0.50, 0.50)**: 5.57 / 36.84 | (0.01, 0.01): 2.98 / 54.43 | (0.30, 0.25): 2.97 / 28.99 |
| CellPhones | 13.04 (11.74) | **(0.10, 0.50)**: 0.75 / 5.81 | (0.30, 0.00): 0.10 / 12.62 | (0.30, 0.50): 0.45 / 4.77 |

Bold = main configuration (D2 option (a): S-Cold). E4 runs S-Cold and, where feasible and
different, S-Con90 (§2.2.3).

### 3.2 Facts recorded at the lock

- **Grid boundary.** All four S-Cold configurations have ρ = 0.50, the upper edge of the grid
  (`on_grid_boundary`). The grid is not extended (§2.2.1); this is reported as a limitation.
- **Near-tie rule.** The rule of §2.2.5 changed the choice on three datasets: RetailRocket and
  Diginetica (0.30, 0.50) instead of the leader (0.50, 0.50); Yoochoose (0.50, 0.50) instead of the
  leader (0.30, 0.50). CellPhones: the leader (0.10, 0.50). No exact tie at a stage-1 cut.
- **Diginetica S-Con90 is not feasible** (plan v4 K5): the only stage-1 candidate above the 90%
  threshold, (0, 0), fell below it on the 3-seed re-check (37.24 < 38.60). Answered in R2-Q5.
- **Tuned M2TRec on Yoochoose is unstable** across seeds (SD 3.34 pp Val-Cold, 11.24 pp Val-Overall).
- Three VCP runs reached epoch 30 (`check_run` WARN), all M2TRec Yoochoose seed 42 at configurations
  that were not selected.
- **G2-34 (E4-LetItGo) was not decided at the lock.** LetItGo may be added later on the same
  partitions; that does not change this configuration or the other E4 runs.

### 3.3 Stability table and supporting outputs

`revision/g3/selection/` (committed with this part; descriptive, Part 2 §2.2.6):
`stability_table.csv` (values and ranks per seed for every final candidate), `final_candidates.csv`,
`pareto.csv`, `stage1_table.csv`, `stage2_candidates.{csv,json}`, `inputs_stage2.csv`,
`inputs_final.csv`. Report to thầy Hậu: `BaoCao_TienDo/2026-11-06_G3_ChonCauHinh_DeNghiKhoa/`.

### 3.4 What the lock fixes next

- Partitions: seeds 101–110 (§2.4), generated after this commit with `tools/g3/make_partitions.py`.
- E4: on each partition p, model seed 10 + p, every method: CatPro-CL S-Cold, CatPro-CL S-Con90
  (RetailRocket, Yoochoose, CellPhones), tuned M2TRec, SR-GNN. 150 runs (RetailRocket 40,
  Diginetica 30, Yoochoose 40, CellPhones 40), tasks from `tools/g3/make_e4_tasks.py` with the
  partition data hashes, code `9345fbf`; the tasks record this protocol commit.
- Statistics: §2.5 on the 10 partitions (`tools/g3/stats_main.py`).

---

## Change log

| Version | Date | Change | Locked |
|---|---|---|---|
| skeleton | before G0 | Headings and partial Part 1 text | No |
| v1 draft | 2026-10-27 | Part 1 filled from plan v4 §3, §8.1, §8.6, §9, §12 and skill `analysis-script`; 9 open questions P1-Q1–P1-Q9; Parts 2 and 3 as structured placeholders | No, awaiting step 0.9 |
| v1 | 2026-10-30 | G0 approval relayed by the corresponding author: D1, D3, D17 markers set to APPROVED; P1-Q2, Q3, Q5, Q8 drafts approved; P1-Q1, Q4, Q6, Q7, Q9 given provisional defaults to be confirmed at v2 | Yes, `5b63c40` (committed 2026-11-06) |
| v2 | 2026-11-06 | G2 approval relayed by the corresponding author (`revision/meetings/G2_minutes.md`): Part 2 from `revision/g2/protocol_v2_part2_draft.md` replaces the placeholder; D2 option (a), D4, D15, D18 markers set to APPROVED; P2-Q1–Q5 drafts approved, P2-Q4 case (iii) as implemented in `tools/g3/select_e5.py`; P1-Q1, Q4, Q6, Q7, Q9 provisional defaults confirmed; code table updated to commit `9345fbf`; LetItGo cold vector still pending (G2-34) | On commit (hash in `revision/decisions.md`) |
| v3 | 2026-11-08 | G3 step 3.3 approval relayed by the corresponding author: Part 3 replaces the placeholder (locked configuration, facts at the lock, stability table, next steps); `revision/locked_config.json` and `revision/g3/selection/` committed with it, before any partition | On commit (hash in `revision/decisions.md`) |
