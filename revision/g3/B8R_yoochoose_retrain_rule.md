# Yoochoose 1/64: retraining with training-period labels — decision rule recorded before any retraining run

Context. On Yoochoose 1/64, 39 items take a different category label, or none, when labels are computed from training-period clicks only (`revision/g3/review_2026-11-29/results/b8_relabelled_items.csv`). Two analyses of these labels already exist, and both leave their effect on training unestimated:
- an inference-only re-scoring with training-period labels: CatPro-CL (S-Cold) minus the tuned fallback, Cold HR@20, +2.86 pp (95% CI 1.34 to 4.37), higher in 9 of 10 partitions;
- the unaffected-query subset (rule `B1v2_yoochoose_unaffected_rule.md`): +2.79 pp (1.13 to 4.46), 9 of 10.

The manuscript states that relabelling followed by retraining was not done. This file fixes, before any retraining run exists, how such a retraining is run, measured and read. It is written by the authors and adopts the thresholds of the supervisor's round-2 B1 rule.

**Runs.**
- Yoochoose 1/64, the ten cold-item partitions (seeds 101–110), model seed 10 + p, exactly as in E4: same code (commit 9345fbfe), same command line, σ = 0, mixed precision off, checkpoint rule "corrected".
- The only change is the data directory: a copy of each partition in which the 39 items carry their training-period labels.
  - 37 items are relabelled.
  - The 2 items without a training-period label become items without a category, as in the inference-only re-scoring, if the training code supports this. Otherwise they keep their original label, and the queries whose target is one of them are also reported separately.
- Methods retrained:
  - CatPro-CL S-Cold (A11, λ = 0.50, ρ = 0.50);
  - CatPro-CL S-Con90 (A11, λ = 0.01, ρ = 0.01);
  - the tuned M2TRec-style fallback (mask probability 0.30, λ_mask = 0.25).
- Determinism check: partitions p101 and p102 are also retrained from an unmodified copy with the original labels and compared with the E4 runs.

**Primary quantity.**
- Cold HR@20: the tie-aware expected value at σ = 0, on all cold test queries of each partition, with the training-period labels also used at inference.
- Paired difference, CatPro-CL S-Cold minus the fallback, over the ten partitions:
  - the mean in percentage points;
  - the 95% t-interval (df = 9);
  - k/10.
- All of these are descriptive.

**Decision rule.**
- **Not robust.** If the 95% interval contains 0, or CatPro-CL is higher in at most 7 of the 10 partitions, the authors propose that the Abstract and Table 1 state that the Yoochoose 1/64 result is not robust to the provenance of the labels.
- **Otherwise,** one sentence in Section VI and in S4 reports the result, in place of "relabelling with training-period clicks followed by retraining was not done".

Whether and how the manuscript changes is decided by the supervising professor. Every result is reported to him, whichever way it falls.

**Also reported, in either case (descriptive).**
- Each method's change from its original-label E4 run, paired by partition (Cold and Overall HR@20).
- The same paired differences on the unaffected-query subset.
- CatPop-ColdFirst and SessCat-ColdFirst with training-period labels. These are training-free and come from the B8 re-scoring.
- The determinism check.

**Disclosure.** When this file was recorded, no retraining with training-period labels had been run. The only label-related numbers known are the two results quoted under "Context" and the training-free control values of the B8 re-scoring.
