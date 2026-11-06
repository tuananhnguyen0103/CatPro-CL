# Evaluation and selection protocol — CatPro-CL resubmission (Access-2026-44737)

**Status: v1 APPROVED at G0 (2026-10-30, approval relayed by the corresponding author; `revision/meetings/G0_minutes.md`). LOCKED once the user commits this file and records the commit hash in `revision/decisions.md`.** Items marked "Provisional default" below govern no training run before v2 is approved.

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
| 6 | Declared tuning budget | CatPro-CL 20 configurations; M2TRec 9 configurations; SR-GNN at the paper's settings `[PENDING D2, D4 — decided at G2, protocol v2]` | Required | May fail (old grid selected on test; M2TRec untuned); stated in caption |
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

## Part 2 — to be locked at G2 (v2). Placeholder, drafted at G2 step 2.2

| § | Content | Source in plan v4 | Decisions | Status |
|---|---|---|---|---|
| 2.1 | VCP construction: C_val rule (seed 4242), Train VCP and Val VCP, `meta.cold_items` = C_val ∪ C_test, `--skip_test`, the VCP report | §8.2; step 2.1 | — | Not drafted |
| 2.2 | Grid of 20 configurations; criteria S-Cold and S-Con90; option (a) or (b); near-tie rule; stage 2; no grid extension | §8.3 | D2 | Not drafted |
| 2.3 | M2TRec tuning grid (E5b): mask_prob × λ_mask, two stages | §8.3, last paragraph | D4 | Not drafted |
| 2.4 | Partition seeds 101–110 and model seed 10+p; the seed table used by fairness line 7 | §8.4 | D3 | Not drafted |
| 2.5 | Statistics: main family (exact two-sided Wilcoxon, `zero_method="wilcox"`, Holm across 4 datasets); secondary family descriptive; split 42 descriptive | §8.5 | D2 (main-family configuration) | Not drafted |
| 2.6 | Page budget | §12 | D18 | Not drafted |

## Part 3 — appended at G3 step 3.3. Placeholder

| Item | Source | Status |
|---|---|---|
| Locked configuration (`revision/locked_config.json`) | Plan v4 step 3.3 | Not started |
| Stability table: values and ranks per seed for every final candidate | Plan v4 §8.3, step 3.3 | Not started |

---

## Change log

| Version | Date | Change | Locked |
|---|---|---|---|
| skeleton | before G0 | Headings and partial Part 1 text | No |
| v1 draft | 2026-10-27 | Part 1 filled from plan v4 §3, §8.1, §8.6, §9, §12 and skill `analysis-script`; 9 open questions P1-Q1–P1-Q9; Parts 2 and 3 as structured placeholders | No, awaiting step 0.9 |
| v1 | 2026-10-30 | G0 approval relayed by the corresponding author: D1, D3, D17 markers set to APPROVED; P1-Q2, Q3, Q5, Q8 drafts approved; P1-Q1, Q4, Q6, Q7, Q9 given provisional defaults to be confirmed at v2 | On user commit (hash in `revision/decisions.md`) |
