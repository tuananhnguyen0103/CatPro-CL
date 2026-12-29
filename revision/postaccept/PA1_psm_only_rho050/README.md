# PSM alone at the final setting (post hoc, after acceptance)

Section IV-H of the paper reports CatPro-CL with Prototype Simulation Masking alone, (λ, ρ) = (0, 0.50), on the ten cold-item partitions. This folder holds the comparison of these runs with S-Cold and with the tuned M2TRec-style fallback.

The runs were made on 2026-12-29, after the paper was accepted and with the main results known. The configuration was not selected on validation data. The comparison is descriptive.

## Runs

| Item | Value |
|---|---|
| Configuration | λ = 0, ρ = 0.50, σ = 0 |
| Partitions | partition seeds 101–110 of the four datasets (40 runs) |
| Model seed | 10 + p, as for S-Cold (11–20) |
| Code | commit `9345fbfe91e16ca6a70a3126b724d057cbd24a46`, the commit of the S-Cold runs |
| Pipeline | corrected: `--cat_offset --ckpt_rule corrected --use_amp false --perturbation_std 0` |
| Checkpoint rule | the rule of S-Cold (`--ckpt_rule corrected`); no test data is used |
| Commands | the S-Cold commands of `revision/runs_manifest.csv` with `--lambda_proto 0` (rows with `exp_code` = `PA1`) |
| Result files | `artifacts/results/<dataset>_A11_corrected_l0.00_r0.50_s0.00_p<seed>_m<seed>.json` |

S-Cold is (λ, ρ) = (0.30, 0.50) on RetailRocket and Diginetica, (0.50, 0.50) on Yoochoose 1/64 and (0.10, 0.50) on CellPhones.

## Files

- `compare_pa1.py`: pairs the runs by partition and writes `pa1_summary.csv`. Standard library only, no GPU.
- `pa1_summary.csv`: for Cold HR@20 and Overall HR@20 (in %), the mean and sample SD of PSM alone and of S-Cold, the mean difference (PSM alone minus S-Cold) with its 95% t-interval (9 d.f.), the number of partitions in which PSM alone is higher, the same against the fallback, and the selected epoch of each PSM-alone run.

## Recompute

```bash
python revision/postaccept/PA1_psm_only_rho050/compare_pa1.py --out /tmp/pa1_summary.csv
cmp /tmp/pa1_summary.csv revision/postaccept/PA1_psm_only_rho050/pa1_summary.csv
```

The differences in the CSV are PSM alone minus S-Cold; the paper states them as S-Cold minus PSM alone.
