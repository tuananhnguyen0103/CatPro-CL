# Main family — Cold HR@20, CatPro-CL main configuration − tuned M2TRec-style fallback

Label: corrected branch; partitions 101–110 (model seed 10 + p); σ = 0; tie-aware expected HR@20 (test). D2 option (a). Exact two-sided Wilcoxon signed-rank, zero_method = "wilcox"; Holm across 4 datasets. 95% t-intervals are not adjusted for multiplicity (descriptive). scipy 1.15.3, numpy 2.2.6. Locked configuration sha256 2b6c61a66f59e528.

| Dataset | Main config (λ, ρ) | k/n | Mean Δ (pp) | 95% CI (pp) | [min, max] (pp) | p exact | Holm p |
|---|---|---|---|---|---|---|---|
| retailrocket | S-Cold (0.3, 0.5) | 10/10 | 7.63 | [7.06, 8.19] | [6.43, 8.83] | 0.0020 | 0.0078 |
| diginetica | S-Cold (0.3, 0.5) | 10/10 | 12.25 | [11.19, 13.31] | [9.68, 14.30] | 0.0020 | 0.0078 |
| yoochoose | S-Cold (0.5, 0.5) | 8/10 | 2.44 | [0.54, 4.34] | [-0.46, 7.11] | 0.0195 | 0.0195 |
| cellphones | S-Cold (0.1, 0.5) | 10/10 | 1.12 | [0.60, 1.64] | [0.37, 2.23] | 0.0020 | 0.0078 |

Wording (plan v4 §8.5): "Higher in k of 10 partitions; mean Δ = x pp (95% CI [a, b]); Holm-adjusted p = …". A claim of a statistical difference needs Holm p < 0.05.

- retailrocket: Higher in 10 of 10 partitions; mean Δ = 7.63 pp (95% CI [7.06, 8.19]); Holm-adjusted p = 0.0078.
- diginetica: Higher in 10 of 10 partitions; mean Δ = 12.25 pp (95% CI [11.19, 13.31]); Holm-adjusted p = 0.0078.
- yoochoose: Higher in 8 of 10 partitions; mean Δ = 2.44 pp (95% CI [0.54, 4.34]); Holm-adjusted p = 0.0195.
- cellphones: Higher in 10 of 10 partitions; mean Δ = 1.12 pp (95% CI [0.60, 1.64]); Holm-adjusted p = 0.0078.
