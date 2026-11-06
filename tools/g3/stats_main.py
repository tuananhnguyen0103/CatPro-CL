#!/usr/bin/env python3
"""
stats_main.py — statistics on the 10 partitions (plan v4 step 3.7, §8.5; protocol v2 draft §2.5)
------------------------------------------------------------------------------------------------
Main family, per dataset: d_p = Cold HR@20 of CatPro-CL at the main configuration (D2, from the
locked configuration) minus Cold HR@20 of the tuned M2TRec-style fallback, p = 1..10:
mean, sample SD (ddof = 1), 95% t-interval (n − 1 = 9 df), [min, max], k/10 (d_p > 0);
exact two-sided Wilcoxon signed-rank with zero_method = "wilcox" (zeros dropped); Holm across
the datasets of the family (4). Secondary family (descriptive, no test): the other CatPro-CL
configuration − M2TRec; CatPro-CL main − LetItGo (if run); CatPro-CL main − any method given in
--extra_values (e.g. SR-GNN + CatMean, CatPop, SessCat computed elsewhere); and for every
CatPro-CL configuration the Overall HR@20 difference and ratio to SR-GNN.

Exact p-value: complete enumeration of the 2^n sign vectors over the mid-ranks of |d| (zeros
dropped), adapted from revision/g1/E12/e12_winloss.py::wilcoxon_exact_enum. Without ties it
equals scipy.stats.wilcoxon(method="exact") (tested); with tied |d| the enumeration is the exact
conditional distribution while scipy's "exact" rounds the statistic (scipy gh-19872), so both are
written and `ties_in_abs_d` flags the case. d_p is rounded to 12 decimals before ranking so
floating-point noise cannot create or break a tie. Holm is applied to the enumeration p.

Inputs: E4 result JSONs (test block of the corrected branch) under --results_root; each must
pass tools/check_run.py (corrected branch), carry protocol v2, partition seed 101..110 and model
seed = partition seed − 90. The family must be complete (10 partitions × both methods) for
every dataset in --datasets, otherwise the script aborts. Outputs (--out): stats_main.csv,
stats_secondary.csv, stats_values.csv, stats_main.md; each records scipy and numpy versions.

Usage:
  python tools/g3/stats_main.py --results_root ~/catprocl_v4/results/g3/E4 \
      --locked_config revision/locked_config.json --out revision/g3/stats \
      [--extra_values heuristics.csv] [--datasets ...]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3_common as G  # noqa: E402

ALPHA = 0.05


# ─── statistics (unit-tested) ─────────────────────────────────────────────────
def wilcoxon_exact_enum(d):
    """Exact two-sided Wilcoxon signed-rank p by enumerating 2^n sign vectors; zeros dropped (wilcox).
    Adapted from revision/g1/E12/e12_winloss.py::wilcoxon_exact_enum (G1, verified against scipy
    1.15.3). Returns (p, n_nonzero, statistic = min(W+, W−))."""
    d = [float(v) for v in d if v != 0.0]
    n = len(d)
    if n == 0:
        return 1.0, 0, float("nan")
    a = np.abs(d)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    wp = float(sum(r for v, r in zip(d, ranks) if v > 0))
    total = ranks.sum()
    stat = min(wp, total - wp)
    cnt = 0
    for signs in itertools.product((0, 1), repeat=n):
        s = float(sum(r for b, r in zip(signs, ranks) if b))
        if min(s, total - s) <= stat + 1e-12:
            cnt += 1
    return min(1.0, cnt / 2 ** n), n, stat


def wilcoxon_scipy(d, zero_method="wilcox") -> float:
    """scipy's exact two-sided p (NaN if scipy refuses the input)."""
    try:
        return float(sps.wilcoxon(np.asarray(d, float), zero_method=zero_method,
                                  alternative="two-sided", method="exact").pvalue)
    except Exception:
        return float("nan")


def holm(ps):
    """Holm step-down adjusted p-values (copied from revision/g1/E12/e12_winloss.py::holm)."""
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def mean_sd(x):
    """(mean, sample SD ddof = 1); adapted from revision/g1/E12/e12_winloss.py::mean_sd."""
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), (float(x.std(ddof=1)) if len(x) > 1 else float("nan"))


def t_interval(x, level: float = 0.95) -> tuple:
    """Two-sided t-interval for the mean with n − 1 df."""
    m, sd = mean_sd(x)
    n = len(x)
    h = float(sps.t.ppf(0.5 + level / 2, n - 1)) * sd / math.sqrt(n)
    return m - h, m + h


def summarize(x) -> dict:
    x = [float(v) for v in x]
    m, sd = mean_sd(x)
    lo, hi = t_interval(x)
    return {"n": len(x), "mean": m, "sd": sd, "ci95_lo": lo, "ci95_hi": hi, "t_df": len(x) - 1,
            "min": min(x), "max": max(x), "k_higher": sum(v > 0 for v in x),
            "n_zero": sum(v == 0 for v in x), "n_lower": sum(v < 0 for v in x)}


def main_family(d_by_ds: dict) -> list:
    """d_by_ds: {dataset: [d_p in pp]} → one row per dataset with the test and Holm."""
    rows = []
    for ds, d in d_by_ds.items():
        d = [round(float(v), 12) for v in d]
        p, n_nz, stat = wilcoxon_exact_enum(d)
        nz = [abs(v) for v in d if v != 0]
        rows.append({"dataset": ds, **summarize(d), "wilcoxon_zero_method": "wilcox",
                     "wilcoxon_n_nonzero": n_nz, "wilcoxon_stat_min_Wpm": stat, "p_exact_enum": p,
                     "p_scipy_exact": wilcoxon_scipy(d), "ties_in_abs_d": len(set(nz)) < len(nz)})
    adj = holm([r["p_exact_enum"] for r in rows])
    for r, a in zip(rows, adj):
        r["holm_p"] = a
        r["holm_m"] = len(rows)
        r["holm_p_below_0.05"] = a < ALPHA
    return rows


# ─── inputs ───────────────────────────────────────────────────────────────────
def k6(x) -> float:
    return round(float(x), 6)


def load_values(a) -> dict:
    """{(ds, method, lam, rho, partition_seed): {"cold", "overall", "path"}} from E4 JSONs."""
    runs = [r for r in G.scan_result_jsons(a.results_root) if not r.get("vcp")
            and G.TAG_TO_KEY.get(r.get("dataset")) in a.datasets]
    runs = [r for r in runs if isinstance(r.get("partition_seed"), int)
            and 101 <= r["partition_seed"] <= 100 + G.N_PARTITIONS]
    if not runs:
        raise SystemExit(f"ABORT: no partition result JSON under {a.results_root}")
    G.validate_runs(runs, vcp=False, allow_fake=a.allow_fake)
    out = {}
    for r in runs:
        if r["model_seed"] != r["partition_seed"] - 90:
            raise SystemExit(f"ABORT: {r['_path']}: model_seed {r['model_seed']} != partition seed − 90")
        t = r["test"]
        for key in ("Cold_HR@20", "HR@20"):
            if not isinstance(t.get(key), (int, float)) or not math.isfinite(t[key]):
                raise SystemExit(f"ABORT: {r['_path']}: test[{key!r}] missing or not finite")
        out[(G.TAG_TO_KEY[r["dataset"]], r["method"], k6(r["lambda"]), k6(r["rho"]), r["partition_seed"])] = {
            "cold": float(t["Cold_HR@20"]), "overall": float(t["HR@20"]), "path": r["_path"]}
    if a.extra_values:
        for r in csv.DictReader(open(a.extra_values)):
            out[(r["dataset"], r["method"], 0.0, 0.0, int(r["partition_seed"]))] = {
                "cold": float(r["Cold_HR@20"]), "overall": float(r["HR@20"]), "path": a.extra_values}
    return out


def series(vals, ds, method, lam, rho) -> dict:
    """{p: value dict} for p = 1..10 where present."""
    return {p: v for p in range(1, G.N_PARTITIONS + 1)
            if (v := vals.get((ds, method, k6(lam), k6(rho), G.partition_seed(p))))}


def paired(a: dict, b: dict, fn) -> tuple:
    ps = sorted(set(a) & set(b))
    return ps, [fn(a[p], b[p]) for p in ps]


def fmt_pp(x) -> str:
    return f"{x:.2f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_root", required=True)
    ap.add_argument("--locked_config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra_values", default=None,
                    help="CSV dataset,partition_seed,method,Cold_HR@20,HR@20 (fractions) for "
                         "methods computed outside E4 (heuristics); descriptive only")
    ap.add_argument("--datasets", nargs="+", default=list(G.DATASETS), choices=list(G.DATASETS))
    ap.add_argument("--allow_fake", action="store_true", help="accept g3_fake JSONs (tests, dry runs)")
    a = ap.parse_args(argv)
    lock = G.validate_locked(a.locked_config, require_locked=True, datasets=a.datasets)
    vals = load_values(a)
    versions = {"scipy_version": scipy.__version__, "numpy_version": np.__version__}
    d_main, ctx, secondary, tidy, missing = {}, {}, [], [], []
    extra_methods = sorted({k[1] for k in vals if k[1] not in ("A11", "A1", "M2TRec", "LetItGo")})
    for ds in a.datasets:
        d = lock["datasets"][ds]
        m2 = d["M2TRec"]
        if m2 is None:
            raise SystemExit(f"ABORT: {ds}: no tuned M2TRec configuration in the locked configuration")
        cfgs = {c["role"]: c for c in d["e4_catprocl_configs"]}
        main_c = cfgs["main"]
        S = {"main": series(vals, ds, "A11", main_c["lambda"], main_c["rho"]),
             "M2TRec": series(vals, ds, "M2TRec", m2["lambda_mask"], m2["mask_prob"]),
             "SR-GNN": series(vals, ds, "A1", 0.0, 0.0),
             "LetItGo": series(vals, ds, "LetItGo", G.LETITGO_LAMBDA_DELTA, 0.0)}
        if "secondary" in cfgs:
            S["secondary"] = series(vals, ds, "A11", cfgs["secondary"]["lambda"], cfgs["secondary"]["rho"])
        for m in extra_methods:
            S[m] = series(vals, ds, m, 0.0, 0.0)
        for name in ("main", "M2TRec"):
            lack = [p for p in range(1, G.N_PARTITIONS + 1) if p not in S[name]]
            if lack:
                missing.append(f"{ds} {name}: partitions {lack}")
        for name, s in S.items():
            for p, v in s.items():
                tidy.append({"dataset": ds, "p": p, "partition_seed": G.partition_seed(p), "series": name,
                             "Cold_HR@20": v["cold"], "HR@20": v["overall"], "source": v["path"]})
        ps, dd = paired(S["main"], S["M2TRec"], lambda x, y: 100 * (x["cold"] - y["cold"]))
        d_main[ds] = dd
        ctx[ds] = {"partitions": ps, "main": main_c, "m2": m2}
        label = lambda c: f"CatPro-CL {'+'.join(c['criteria'])} (λ={c['lambda']}, ρ={c['rho']})"
        comps = []
        if "secondary" in S:
            comps.append((f"{label(cfgs['secondary'])} − M2TRec-style fallback", "Cold_HR@20",
                          S["secondary"], S["M2TRec"], "diff"))
        for other in ["LetItGo"] + extra_methods:
            if S[other]:
                comps.append((f"{label(main_c)} − {other}", "Cold_HR@20", S["main"], S[other], "diff"))
        for role, c in cfgs.items():
            if S.get(role) and S["SR-GNN"]:
                comps.append((f"{label(c)} − SR-GNN", "HR@20", S[role], S["SR-GNN"], "diff"))
                comps.append((f"{label(c)} / SR-GNN", "HR@20", S[role], S["SR-GNN"], "ratio"))
        for name, metric, x, y, kind in comps:
            key = "cold" if metric == "Cold_HR@20" else "overall"
            fn = (lambda u, v: 100 * (u[key] - v[key])) if kind == "diff" else (lambda u, v: u[key] / v[key])
            pp, vv = paired(x, y, fn)
            if len(vv) < 2:
                continue
            row = {"dataset": ds, "family": "secondary (descriptive, no test)", "comparison": name,
                   "metric": metric, "unit": "pp" if kind == "diff" else "ratio", **summarize(vv),
                   "partitions": " ".join(map(str, pp)),
                   "per_partition": " ".join(f"{v:.6f}" for v in vv), **versions}
            if kind == "ratio":
                row["k_higher"] = row["n_zero"] = row["n_lower"] = ""
            secondary.append(row)
    if missing:
        raise SystemExit("ABORT: main family incomplete:\n  " + "\n  ".join(missing))
    rows = main_family(d_main)
    out_rows = []
    for r in rows:
        c = ctx[r["dataset"]]
        out_rows.append({"family": "main", "comparison": "CatPro-CL main − tuned M2TRec-style fallback",
                         "metric": "Cold_HR@20", "unit": "pp", **r,
                         "per_partition_d": " ".join(f"{v:.6f}" for v in d_main[r["dataset"]]),
                         "main_criteria": "+".join(c["main"]["criteria"]), "main_lambda": c["main"]["lambda"],
                         "main_rho": c["main"]["rho"], "m2trec_mask_prob": c["m2"]["mask_prob"],
                         "m2trec_lambda_mask": c["m2"]["lambda_mask"], "primary_option": lock["primary_option"],
                         "locked_config_sha256": lock["_sha256"], **versions})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("stats_main.csv", out_rows), ("stats_secondary.csv", secondary), ("stats_values.csv", tidy)):
        keys = list(dict.fromkeys(k for r in data for k in r)) or ["empty"]
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(data)
    md = ["# Main family — Cold HR@20, CatPro-CL main configuration − tuned M2TRec-style fallback",
          "",
          f"Label: corrected branch; partitions 101–110 (model seed 10 + p); σ = 0; tie-aware expected "
          f"HR@20 (test). D2 option ({lock['primary_option']}). Exact two-sided Wilcoxon signed-rank, "
          f"zero_method = \"wilcox\"; Holm across {len(rows)} datasets. 95% t-intervals are not adjusted "
          f"for multiplicity (descriptive). scipy {scipy.__version__}, numpy {np.__version__}. "
          f"Locked configuration sha256 {lock['_sha256'][:16]}.",
          "",
          "| Dataset | Main config (λ, ρ) | k/n | Mean Δ (pp) | 95% CI (pp) | [min, max] (pp) | p exact | Holm p |",
          "|---|---|---|---|---|---|---|---|"]
    for r in out_rows:
        md.append(f"| {r['dataset']} | {r['main_criteria']} ({r['main_lambda']}, {r['main_rho']}) | "
                  f"{r['k_higher']}/{r['n']} | {fmt_pp(r['mean'])} | [{fmt_pp(r['ci95_lo'])}, {fmt_pp(r['ci95_hi'])}] | "
                  f"[{fmt_pp(r['min'])}, {fmt_pp(r['max'])}] | {r['p_exact_enum']:.4f} | {r['holm_p']:.4f} |")
    md += ["", "Wording (plan v4 §8.5): \"Higher in k of 10 partitions; mean Δ = x pp (95% CI [a, b]); "
           "Holm-adjusted p = …\". A claim of a statistical difference needs Holm p < 0.05.", ""]
    for r in out_rows:
        md.append(f"- {r['dataset']}: Higher in {r['k_higher']} of {r['n']} partitions; mean Δ = "
                  f"{fmt_pp(r['mean'])} pp (95% CI [{fmt_pp(r['ci95_lo'])}, {fmt_pp(r['ci95_hi'])}]); "
                  f"Holm-adjusted p = {r['holm_p']:.4f}.")
    if any(r["ties_in_abs_d"] for r in out_rows):
        md += ["", "Note: tied |d| values present; p exact = enumeration over mid-ranks "
                   "(scipy's exact value is in stats_main.csv, p_scipy_exact)."]
    (out / "stats_main.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"out": str(out), "main_rows": len(out_rows), "secondary_rows": len(secondary),
                      **versions}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
