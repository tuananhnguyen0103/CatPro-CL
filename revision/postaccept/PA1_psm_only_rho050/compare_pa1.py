"""PSM alone (lambda = 0, rho = 0.50) against CatPro-CL S-Cold and the tuned M2TRec-style fallback on the ten partitions.

Paired by partition: mean difference, 95% t-interval (9 d.f.) and the number of partitions in which PSM alone is higher.
The comparison is descriptive and post hoc. Standard library only; reads artifacts/results/ of this repository.

    python revision/postaccept/PA1_psm_only_rho050/compare_pa1.py [--out pa1_summary.csv]
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "..", "..", "artifacts", "results"))
SCOLD_LAMBDA = {"retailrocket": "0.30", "diginetica": "0.30", "yoochoose_1_64": "0.50", "cellphones": "0.10"}  # rho = 0.50
T = 2.2621571628  # t_{0.975, 9}


def load(pattern):
    out = {}
    for f in glob.glob(os.path.join(RES, pattern)):
        j = json.load(open(f))
        assert j["partition_seed"] not in out, f
        out[j["partition_seed"]] = j
    return out


def stat(d):
    m = st.mean(d)
    h = T * st.stdev(d) / len(d) ** 0.5
    return m, m - h, m + h, sum(x > 0 for x in d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "pa1_summary.csv"))
    args = ap.parse_args()
    rows = []
    for ds, lam in SCOLD_LAMBDA.items():
        a = load(f"{ds}_A11_corrected_l0.00_r0.50_s0.00_p1??_m??.json")
        b = load(f"{ds}_A11_corrected_l{lam}_r0.50_s0.00_p1??_m??.json")
        f = load(f"{ds}_M2TRec_corrected_*_p1??_m??.json")
        ps = sorted(a)
        assert ps == list(range(101, 111)) == sorted(b) == sorted(f), (ds, ps, sorted(b), sorted(f))
        for p in ps:
            assert a[p]["lambda"] == 0 and a[p]["rho"] == 0.5 and a[p]["sigma"] == 0 and a[p]["branch"] == "corrected", ds
            assert a[p]["model_seed"] == b[p]["model_seed"] == p - 90, (ds, p)
        for key in ("Cold_HR@20", "HR@20"):
            A = [100 * a[p]["test"][key] for p in ps]
            B = [100 * b[p]["test"][key] for p in ps]
            F = [100 * f[p]["test"][key] for p in ps]
            m, lo, hi, k = stat([x - y for x, y in zip(A, B)])
            mf, lof, hif, kf = stat([x - y for x, y in zip(A, F)])
            rows.append(dict(
                dataset=ds, metric=key, scold_lambda=lam,
                psm_only_mean=round(st.mean(A), 2), psm_only_sd=round(st.stdev(A), 2),
                scold_mean=round(st.mean(B), 2), scold_sd=round(st.stdev(B), 2),
                diff_vs_scold=round(m, 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2), k_higher=k,
                min_diff=round(min(x - y for x, y in zip(A, B)), 2), max_diff=round(max(x - y for x, y in zip(A, B)), 2),
                fallback_mean=round(st.mean(F), 2), diff_vs_fallback=round(mf, 2),
                ci_lo_f=round(lof, 2), ci_hi_f=round(hif, 2), k_higher_f=kf,
                best_epochs=" ".join(str(a[p]["best_epoch"]) for p in ps)))
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
