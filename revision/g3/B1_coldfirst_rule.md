# Cold-first controls: decision rule fixed before any result was computed

Source: supervisor review of 2026-11-29 (item B1). Recorded on 2026-11-29, before any cold-first result was computed.

**Controls.**
- **CatPop-ColdFirst** uses the category order of CatPop (training-target category counts).
- **SessCat-ColdFirst** uses the category order of SessCat (category frequency in the session prefix, ties broken by CatPop).

Inside each category, every cold item ranks before every warm item. The cold items of one category tie. Warm items keep the CatPop item-popularity order.

**Evaluation.**
- Data: the ten cold-item partitions (seeds 101–110), with the same catalogue and candidates as every other method.
- Metrics: tie-aware expected HR@20 and MRR@20 (Eq. 17), with optimistic and pessimistic bounds.
- No test label is used for ranking.

**Decision rule.** CatPro-CL (S-Cold) outperforms a cold-first control when both conditions hold on RetailRocket and on Diginetica:
- the 95% t-interval of the paired difference in Cold HR@20 lies above 0;
- CatPro-CL is higher in at least 9 of the 10 partitions (k >= 9/10).

Every result is reported, whichever way it falls.

**Reporting.**
- Table 6: two rows per dataset (Cold HR@20, Overall HR@20, the paired difference in Cold HR@20 with its 95% CI, k/10).
- Table 5: CategoryHit@1/5/20 of SessCat.
- Section VI: the "Cold-first placement" paragraph states the outcome under this rule.
