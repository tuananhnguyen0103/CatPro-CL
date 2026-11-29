#!/usr/bin/env python3
"""B3 (Table 8, warm-loss decomposition with SR-GNN scored under the same condition): check the released results from
the per-partition E9 decomposition of this release. Standard library only; no dump, no model.

    python revision/g3/review_2026-11-29/scripts/b3_check.py

The B3 values (results/b3_decomp_per_partition.csv, b3_decomp_summary.csv) were computed on the authors' server from the
per-query dumps of SR-GNN and CatPro-CL (script b3_decomp.py of tag v2.0-resubmission; the dumps are not released).
Every Table 8 quantity follows from the four warm HR@20 values per partition that
revision/g3/analysis/partition_e9_decomposition_per_seed.csv holds:
  Sf = srgnn_warm_full, Sm = srgnn_warm_masked (cold candidates removed), Cf = cp_warm_full, Cm = cp_warm_masked;
  Gap = Sf - Cf, Competition = Cm - Cf, Representation (Table 8) = Sf - Cm, same condition = Sm - Cm,
  SR-GNN competition = Sm - Sf, and Gap = [Cm - Cf] + [Sm - Cm] - [Sm - Sf].
This script checks each of these per-partition values and the means and sample SDs of b3_decomp_summary.csv
(|difference| < 1e-12), and prints the largest SR-GNN competition term. The columns that count queries or candidates
(n_warm, frac_warm_cold_above_target_*, n_warm_queries_srgnn_hr_changed) need the dumps and are not checked.
Exit code 0 when every check passes.
"""
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))  # release root
E9 = os.path.join(ROOT, "revision", "g3", "analysis", "partition_e9_decomposition_per_seed.csv")
RES = os.path.join(os.path.dirname(HERE), "results")
TOL = 1e-12
KEY = ("cp_variant", "dataset", "partition", "tie_policy", "sigma")
DERIVED = {
    "srgnn_warm": lambda r: r["srgnn_warm_full"],
    "srgnn_warm_cold_removed": lambda r: r["srgnn_warm_masked"],
    "cp_warm": lambda r: r["cp_warm_full"],
    "cp_warm_cold_removed": lambda r: r["cp_warm_masked"],
    "gap": lambda r: r["gap_srgnn_minus_cp"],
    "competition_cp": lambda r: r["competition_part_cp"],
    "representation_table8": lambda r: r["representation_part"],
    "representation_same_condition": lambda r: r["srgnn_warm_masked"] - r["cp_warm_masked"],
    "srgnn_competition": lambda r: r["srgnn_warm_masked"] - r["srgnn_warm_full"],
}
E9_FLOATS = ("srgnn_warm_full", "srgnn_warm_masked", "cp_warm_full", "cp_warm_masked", "gap_srgnn_minus_cp",
             "competition_part_cp", "representation_part")


def rows(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_sd(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")


def main():
    e9 = {}
    for r in rows(E9):
        e9[tuple(r[k] for k in KEY)] = dict(r, **{k: float(r[k]) for k in E9_FLOATS})
    per = rows(os.path.join(RES, "b3_decomp_per_partition.csv"))
    failures, mx, n = [], 0.0, 0
    vals = {}
    for r in per:
        o = e9.get(tuple(r[k] for k in KEY))
        if o is None:
            failures.append("no E9 row for %s" % (tuple(r[k] for k in KEY),))
            continue
        for k, fn in DERIVED.items():
            d = abs(float(r[k]) - fn(o))
            mx, n = max(mx, d), n + 1
            if not d < TOL:
                failures.append("%s %s: %r vs %r" % (tuple(r[k2] for k2 in KEY), k, r[k], fn(o)))
            vals.setdefault((r["cp_variant"], r["dataset"], r["tie_policy"], r["sigma"]), {}).setdefault(k, []).append(fn(o))
        resid = DERIVED["gap"](o) - (DERIVED["competition_cp"](o) + DERIVED["representation_same_condition"](o)
                                     - DERIVED["srgnn_competition"](o))
        if not abs(resid) < 1e-9:
            failures.append("%s: identity residual %g" % (tuple(r[k2] for k2 in KEY), resid))
    mx_s, n_s = 0.0, 0
    for s in rows(os.path.join(RES, "b3_decomp_summary.csv")):
        v = vals.get((s["cp_variant"], s["dataset"], s["tie_policy"], s["sigma"]))
        if v is None:
            failures.append("summary row without per-partition rows: %s" % s["dataset"])
            continue
        for k, xs in v.items():
            if len(xs) != int(s["n_partitions"]):
                failures.append("%s %s: %d partitions, summary says %s" % (s["dataset"], k, len(xs), s["n_partitions"]))
            m, sd = mean_sd(xs)
            for col, x in ((k + "_mean", m), (k + "_std", sd)):
                d = abs(float(s[col]) - x)
                mx_s, n_s = max(mx_s, d), n_s + 1
                if not d < TOL:
                    failures.append("summary %s %s %s: %r vs %r" % (s["cp_variant"], s["dataset"], col, s[col], x))
    sc = max(abs(DERIVED["srgnn_competition"](o)) for o in e9.values())
    print("B3 check against %s" % os.path.relpath(E9, ROOT))
    print("  per-partition values: %d compared, max |diff| %.3g" % (n, mx))
    print("  summary means and SDs: %d compared, max |diff| %.3g" % (n_s, mx_s))
    print("  largest |SR-GNN competition| over every row of the E9 file: %.3g" % sc)
    print("RESULT: %s" % ("all checks passed" if not failures else "%d check(s) failed" % len(failures)))
    for f in failures[:20]:
        print("  FAILED: " + f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
