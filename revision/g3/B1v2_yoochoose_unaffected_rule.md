# Yoochoose 1/64: sensitivity to test-period labels — decision rule recorded before the paired statistics were computed

Source: supervisor review, round 2, of 2026-11-29 (item B1). The supervisor wrote this rule in the review document, created at 14:06 UTC on 2026-11-29. It is recorded here verbatim in substance, before any paired statistic of this analysis was computed.

**Subset.**
- Yoochoose 1/64, the ten cold-item partitions (seeds 101–110).
- Use the cold test queries whose target is **not** one of the 39 items whose category label changes, or disappears, when labels are taken from training clicks only (`revision/g3/review_2026-11-29/results/b8_relabelled_items.csv`).

**Methods and metric.**
- Cold HR@20, tie-aware expected value at σ = 0, on that subset, for each of:
  - CatPro-CL (S-Cold);
  - the tuned M2TRec-style fallback;
  - CatPop-ColdFirst;
  - SessCat-ColdFirst.
- CatPro-CL and the fallback are scored from their existing per-query dumps (g, e). The two controls are scored by their own code.
- Labels and weights stay as used in the paper. The affected targets are removed from evaluation only.

**Report.** For CatPro-CL minus each other method, report all of the following as descriptive statistics:
- the mean difference in percentage points;
- the 95% t-interval;
- k/10.

**Decision rule.**
- **Not robust.** If, on this subset, the 95% interval of CatPro-CL minus the fallback contains 0, or CatPro-CL is higher in at most 7 of the 10 partitions, then the Abstract and Table 1 state that the Yoochoose 1/64 result is not robust to the provenance of the labels.
- **Otherwise,** only a sentence in Section VI ("Boundary datasets") reports the result.

Every result is reported, whichever way it falls.

**Disclosure.** At 09:10 UTC on 2026-11-29, before this rule existed, an inference-only relabelling run (supervisor review round 1, item B8) produced the subset means as a by-product:
- CatPro-CL: 7.76%;
- fallback: 4.97%;
- original labels, ten-partition means.

That run's output also holds the per-partition subset values. The paired differences, their interval and k/10 on this subset had not been computed or inspected when this rule was recorded.
