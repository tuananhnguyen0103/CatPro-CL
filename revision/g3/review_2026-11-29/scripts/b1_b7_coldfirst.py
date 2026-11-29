"""B1 (cold-first controls) and B7 (RWPC with the prior category order) on the ten partitions. CPU only, no model.

Reuses the scratch copies of E3 (CatPop / SessCat / CatPop-Rand, partition mode) and of the tie-aware evaluator.
Decision rule: revision/g3/B1_coldfirst_rule.md (fixed 2026-11-29 before any cold-first result).

Controls (rule text):
  CatPop-ColdFirst  : category order of CatPop (training-target category counts); inside a category every cold item
                      before every warm item; the cold items of a category tie; warm items in CatPop item-popularity order.
                      Implemented as the lexicographic key (CatTargetCount[cat], is_cold, ItemPop). Categories with the
                      same CatTargetCount form one key level, exactly as in CatPop (whose warm items are then interleaved
                      by popularity); inside such a level all cold items come first and tie.
  SessCat-ColdFirst : key (PrefixCatCount_s[cat], CatTargetCount[cat], is_cold, ItemPop); queries without a categorised
                      prefix item fall back to CatPop-ColdFirst, as SessCat falls back to CatPop.
Metrics: tie-aware expected HR@K / MRR@K (Eq. 17) with optimistic / pessimistic bounds, Overall / Warm / Cold.
B1.5 : SessCat CategoryHit@K (category key (PrefixCatCount, CatTargetCount); E2 definition, ties in expectation).
B7   : RWPC with the CatPop category order: bounds as Table 5 (E2: tied categories after / before, random inside the
       category), expected value with the tied categories merged into one random block (= CatPop-Rand), and expected
       value under a uniformly random order of the tied categories as blocks (exact, enumerated by size).
Outputs (RUN/results): b1_partition_coldfirst_per_seed.csv, b1_partition_coldfirst_summary.csv, b1_coldfirst_stats.csv,
b1_decision.csv, b1_sesscat_cathit_per_partition.csv, b1_sesscat_cathit_summary.csv, b7_rwpc_prior_per_partition.csv,
b7_rwpc_prior_summary.csv, b1_b7_checks.json.
"""
import csv
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "orig"))
import tieaware as ta  # noqa: E402  (scratch copy; cached before e3 inserts the original path)
import e3_category_baselines as e3  # noqa: E402

assert os.path.dirname(os.path.abspath(ta.__file__)) == os.path.join(HERE, "orig") and e3.ta is ta

RUN = os.path.dirname(HERE)
OUT = os.path.join(RUN, "results")
MANIFEST = "/home/ds_server/catprocl_v4/results/g3/E4_dump/manifest_dump.csv"
G3A = "/home/ds_server/catprocl_v4/local_machine/CatPro-CL/revision/g3/analysis"
G3S = "/home/ds_server/catprocl_v4/local_machine/CatPro-CL/revision/g3/stats"
T975_DF9 = 2.2621571627982053  # Student t quantile 0.975, df 9 (scipy not installed; same value as stats_secondary.csv)
KS = (10, 20)
CAT_KS = (1, 5, 10, 20)
RULE_DS = ("retailrocket", "diginetica")


def load_sessions(p):
    with open(p) as f:
        return [list(map(int, l.split())) for l in f if l.strip()]


def summarize(g, e, is_cold):
    """E3 summarize plus MRR@20 bounds."""
    out = e3.summarize(g, e, is_cold)
    o = ta.bound_metrics(g, e, "optimistic", (20,))
    p = ta.bound_metrics(g, e, "pessimistic", (20,))
    for subset, mask in (("Overall", np.ones_like(is_cold)), ("Warm", ~is_cold), ("Cold", is_cold)):
        out["%s_MRR@20_opt" % subset] = float(o["MRR@20"][mask].mean())
        out["%s_MRR@20_pess" % subset] = float(p["MRR@20"][mask].mean())
    return out


def ge_sorted(keys_cand, keys_t):
    srt = np.sort(keys_cand)
    hi = np.searchsorted(srt, keys_t, side="right")
    lo = np.searchsorted(srt, keys_t, side="left")
    return (len(srt) - hi).astype(np.int64), (hi - lo - 1).astype(np.int64)


def block_random_hr(G_hi, sizes_tied, n_c, K=20):
    """E[HR@K] when the target category (n_c items, target uniform inside) and the m tied categories are put in a
    uniformly random order as blocks, after G_hi items of strictly higher categories. The set of tied categories
    before the target is a uniformly random k-subset given k ~ U{0..m}: P(A) = k!(m-k)!/(m+1)!."""
    R = K - int(G_hi)
    if R <= 0:
        return 0.0
    m = len(sizes_tied)
    small = [int(s) for s in sizes_tied if s < R]
    kmax = R - 1
    N = np.zeros((kmax + 1, R), np.float64)    # N[k, s]: # k-subsets of the small tied blocks with total size s < R
    N[0, 0] = 1.0
    for s in small:
        N[1:, s:] += N[:-1, :R - s].copy()
    tot = 0.0
    for k in range(min(kmax, m) + 1):
        w = math.exp(math.lgamma(k + 1) + math.lgamma(m - k + 1) - math.lgamma(m + 2))
        for s in range(R):
            if N[k, s]:
                tot += w * N[k, s] * min(1.0, max(0.0, (R - s) / n_c))
    return tot


def block_random_bruteforce(G_hi, sizes_tied, n_c, K=20):
    m = len(sizes_tied)
    blocks = list(sizes_tied) + [None]
    vals = []
    for perm in itertools.permutations(range(m + 1)):
        S = 0
        for b in perm:
            if blocks[b] is None:
                break
            S += blocks[b]
        vals.append(min(1.0, max(0.0, (K - G_hi - S) / n_c)))
    return float(np.mean(vals))


def coldfirst_unit(ds, ref, d, order, rng):
    """Cold-first controls, SessCat category level and prior-order RWPC for one partition (same inputs as E3)."""
    train = load_sessions(os.path.join(d, "sessions_train.txt"))
    test = load_sessions(os.path.join(d, "sessions_test.txt"))
    test = [test[i] for i in np.asarray(order, np.int64)]
    meta = json.load(open(os.path.join(d, "meta.json")))
    i2c = {int(k): int(v) for k, v in json.load(open(os.path.join(d, "item2cat.json"))).items()}
    n = int(meta["n_items"])
    item_cat = np.full(n + 1, -1, np.int64)
    for i, c in i2c.items():
        if 1 <= i <= n:
            item_cat[i] = c
    ic = np.zeros(n + 1, bool)
    ic[list(meta["cold_items"])] = True
    tgt = np.array([s[-1] for s in test], np.int64)
    chk = {"targets_eq_dump": bool(np.array_equal(tgt, ref["target"])),
           "is_cold_eq_dump": bool(np.array_equal(ic[tgt], ref["is_cold"].astype(bool))),
           "is_cold_item_eq_dump": bool(np.array_equal(ic, ref["is_cold_item"]))}
    pop = np.zeros(n + 1, np.int64)
    for s in train:
        np.add.at(pop, s, 1)
    chk["cold_items_with_train_pop"] = int(pop[ic].astype(bool).sum())
    has = item_cat >= 0
    chk["n_uncategorised"] = int((~has[1:]).sum())
    cats = np.unique(item_cat[1:][item_cat[1:] >= 0])
    cmax = int(cats.max()) + 1
    cat_tgt = np.zeros(cmax, np.int64)
    for s in train:
        if item_cat[s[-1]] >= 0:
            cat_tgt[item_cat[s[-1]]] += 1
    M2 = int(pop.max()) + 1
    cp_item = np.where(has, cat_tgt[np.clip(item_cat, 0, None)], -1)
    flag = ic.astype(np.int64)
    base_cf = (cp_item + 1) * (2 * M2) + flag * M2 + pop
    M1 = (int(cat_tgt.max()) + 2) * 2 * M2
    assert M1 * 60 < 2 ** 62
    cand = np.arange(1, n + 1)
    cat_c = item_cat[cand]
    bc = base_cf[cand]
    g_cp, e_cp = ge_sorted(bc, base_cf[tgt])
    nq = len(test)
    g_sc = np.empty(nq, np.int64)
    e_sc = np.empty(nq, np.int64)
    # category level (cold queries): categories that own >= 1 catalogue item, key (prefix count, CatTargetCount)
    sizes = np.bincount(item_cat[1:][has[1:]], minlength=cmax)[cats]
    ct_cats = cat_tgt[cats]
    BIGC = int(cat_tgt.max()) + 1
    cold_q = np.where(ref["is_cold"].astype(bool) & (ref["target_cat"] >= 1))[0]
    pos = {int(c): i for i, c in enumerate(cats)}
    gC = np.empty(len(cold_q), np.int64)
    eC = np.empty(len(cold_q), np.int64)
    gP = np.empty(len(cold_q), np.int64)
    eP = np.empty(len(cold_q), np.int64)
    qpos = {int(q): j for j, q in enumerate(cold_q)}
    for q, s in enumerate(test):
        pc = item_cat[np.array(s[:-1], np.int64)]
        pc = pc[pc >= 0]
        sc = np.zeros(cmax, np.int64)
        if len(pc):
            u, cnt = np.unique(pc, return_counts=True)
            sc[u] = cnt
            keys = bc + np.where(cat_c >= 0, sc[np.clip(cat_c, 0, None)], 0) * M1
            t = tgt[q]
            kt = base_cf[t] + (sc[item_cat[t]] if item_cat[t] >= 0 else 0) * M1
            g_sc[q] = int((keys > kt).sum())
            e_sc[q] = int((keys == kt).sum()) - 1
        else:
            g_sc[q], e_sc[q] = g_cp[q], e_cp[q]
        if q in qpos:
            j = qpos[q]
            ct = item_cat[tgt[q]]
            i = pos[int(ct)]
            v = sc[cats] * BIGC + ct_cats
            gC[j] = int((v > v[i]).sum())
            eC[j] = int((v == v[i]).sum()) - 1
            gP[j] = int((ct_cats > ct_cats[i]).sum())
            eP[j] = int((ct_cats == ct_cats[i]).sum()) - 1
    # analytic check for every cold target: g = # items of strictly higher categories, e + 1 = # cold items at the level
    cold_idx = np.where(ic[tgt])[0]
    cp_c = cp_item[cand]
    ok = True
    srt_cp = np.sort(cp_c)
    lvl_cold = {}
    for q in cold_idx:
        k = cp_item[tgt[q]]
        g_exp = len(srt_cp) - np.searchsorted(srt_cp, k, side="right")
        if k not in lvl_cold:
            lvl_cold[k] = int(((cp_c == k) & ic[cand]).sum())
        ok &= (g_cp[q] == g_exp) and (e_cp[q] == lvl_cold[k] - 1)
    chk["analytic_cold_CatPopColdFirst"] = bool(ok)
    # brute force on 200 random queries + 200 random cold queries with dense lexicographic ranks
    qs = np.unique(np.r_[rng.choice(nq, min(200, nq), replace=False), rng.choice(cold_idx, min(200, len(cold_idx)), replace=False)])
    ok_cp = ok_sc = True

    def dense(*cols):
        o = np.lexsort(cols[::-1])
        st = np.stack([c[o] for c in cols], 1)
        new = np.r_[True, (np.diff(st, axis=0) != 0).any(1)]
        r = np.empty(len(o), np.float64)
        r[o] = np.cumsum(new)
        return r

    ck = cp_item.astype(np.float64)
    fl = flag.astype(np.float64)
    pf = pop.astype(np.float64)
    r_cp = dense(ck, fl, pf)
    for q in qs:
        pcnt = np.zeros(cmax, np.int64)
        for it in test[q][:-1]:
            if item_cat[it] >= 0:
                pcnt[item_cat[it]] += 1
        sk = np.where(has, pcnt[np.clip(item_cat, 0, None)], 0).astype(np.float64)
        for arr, (gg, ee), name in ((r_cp, (g_cp, e_cp), "cp"), (dense(sk, ck, fl, pf), (g_sc, e_sc), "sc")):
            if name == "sc" and not (sk[np.array(test[q][:-1])] > 0).any():
                arr = r_cp
            a = arr.copy()
            a[0] = -np.inf
            g2, e2 = ta.counts_from_scores(a[None, :], np.array([tgt[q]]), ignore_index=0)
            good = int(g2[0]) == int(gg[q]) and int(e2[0]) == int(ee[q])
            if name == "cp":
                ok_cp &= good
            else:
                ok_sc &= good
    chk["bruteforce_CatPopColdFirst"] = bool(ok_cp)
    chk["bruteforce_SessCatColdFirst"] = bool(ok_sc)
    chk["n_bruteforce_queries"] = int(len(qs))
    # prior-order RWPC (B7) on the category-level cold query set
    tc = item_cat[tgt[cold_q]]
    G_hi = np.empty(len(cold_q), np.int64)
    G_tie = np.empty(len(cold_q), np.int64)
    n_c = np.empty(len(cold_q), np.int64)
    blk = np.empty(len(cold_q), np.float64)
    m_tied = np.empty(len(cold_q), np.int64)
    cache = {}
    for j, c in enumerate(tc):
        if c not in cache:
            i = pos[int(c)]
            hi = ct_cats > ct_cats[i]
            tie = ct_cats == ct_cats[i]
            tie[i] = False
            cache[c] = (int(sizes[hi].sum()), int(sizes[tie].sum()), int(sizes[i]), int(tie.sum()),
                        block_random_hr(int(sizes[hi].sum()), sizes[tie], int(sizes[i])))
        G_hi[j], G_tie[j], n_c[j], m_tied[j], blk[j] = cache[c]
    rw = {"opt": ta.expected_metrics(G_hi, n_c - 1, (20,))["HR@20"],
          "pess": ta.expected_metrics(G_hi + G_tie, n_c - 1, (20,))["HR@20"],
          "merged": ta.expected_metrics(G_hi, n_c + G_tie - 1, (20,))["HR@20"],
          "block": blk,
          "rand_opt": ta.bound_metrics(G_hi, n_c + G_tie - 1, "optimistic", (20,))["HR@20"],
          "rand_pess": ta.bound_metrics(G_hi, n_c + G_tie - 1, "pessimistic", (20,))["HR@20"]}
    diag = {"frac_target_cat_tied": float((m_tied > 0).mean()), "mean_tied_categories": float(m_tied.mean()),
            "frac_G_hi_lt_20": float((G_hi < 20).mean()), "n_cold_q_catlevel": int(len(cold_q)),
            "n_cold_q_all": int(ref["is_cold"].sum())}
    return {"CatPop-ColdFirst": (g_cp, e_cp), "SessCat-ColdFirst": (g_sc, e_sc)}, (gC, eC), (gP, eP), rw, chk, diag


def tstats(d):
    d = np.asarray(d, float)
    n = len(d)
    mu, sd = float(d.mean()), float(d.std(ddof=1))
    h = T975_DF9 * sd / math.sqrt(n)
    assert n == 10
    return dict(n=n, mean=mu, sd=sd, ci95_lo=mu - h, ci95_hi=mu + h, t_df=n - 1, min=float(d.min()), max=float(d.max()),
                k_higher=int((d > 0).sum()), n_zero=int((d == 0).sum()), n_lower=int((d < 0).sum()))


def wcsv(name, rows, keys=None):
    keys = keys or list(rows[0].keys())
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    e3rows = list(csv.DictReader(open(os.path.join(G3A, "partition_e3_per_seed.csv"))))
    e3head = list(e3rows[0].keys())
    e3idx = {(r["dataset"], r["method"], int(r["partition"])): r for r in e3rows}
    e2prior = {(r["dataset"], r["method"], r["K"], r["tie_policy"], int(r["partition"])): float(r["value"])
               for r in csv.DictReader(open(os.path.join(G3A, "partition_e2_catpop_prior.csv")))}
    unit_checks, rows, cat_rows, rw_rows = [], [], [], []
    checks = {"sanity_e3_reproduction": [], "unit": {}, "diag": {}}
    max_rep = 0.0
    labels = {"branch": "corrected", "evaluator": ta.EVALUATOR_VERSION + " expected_metrics", "sigma": 0,
              "tie_policy": "tie_aware_expected (opt/pess = optimistic/pessimistic bounds)"}
    cp_vals = {}
    for ds, p, us in e3.partition_units(MANIFEST, unit_checks, ("srgnn", "catprocl")):
        ref = [z for r, z in us if r["family"] == "srgnn"][0]
        data_dir = us[0][0]["data_dir"]
        is_cold = ref["is_cold"].astype(bool)
        heur, chk, diag = e3.heuristics(ds, ref, data_dir, order=ref["qid"])
        bad = [k for k in e3.QUERY_CHECKS if chk[k] is not True]
        if bad or chk["n_queries"][0] != chk["n_queries"][1]:
            raise SystemExit("ABORT %s p%d: E3 query checks fail %s" % (ds, p, bad))
        lab = {"unit": "partition", "partition": p, "partition_seed": 100 + p, "split": "p%d (partition seed %d)" % (p, 100 + p)}
        # (1) sanity: reproduce partition_e3_per_seed.csv for CatPop, SessCat, CatPop-Rand (every metric column)
        for name in ("CatPop", "SessCat", "CatPop-Rand (suppl.)"):
            s = e3.summarize(*heur[name], is_cold)
            old = e3idx[(ds, name, p)]
            diffs = {k: abs(float(old[k]) - v) for k, v in s.items()}
            mx = max(diffs.values())
            max_rep = max(max_rep, mx)
            checks["sanity_e3_reproduction"].append({"dataset": ds, "partition": p, "method": name, "max_abs_diff_all_metrics": mx,
                                                     "Cold_HR@20": [float(old["Cold_HR@20"]), s["Cold_HR@20"]],
                                                     "Overall_HR@20": [float(old["Overall_HR@20"]), s["Overall_HR@20"]]})
            if mx != 0.0:
                raise SystemExit("STOP: %s p%d %s does not reproduce partition_e3_per_seed.csv exactly (max diff %g)" % (ds, p, name, mx))
        cf, (gC, eC), (gP, eP), rw, chk2, diag2 = coldfirst_unit(ds, ref, data_dir, ref["qid"], rng)
        if not all(v is True for k, v in chk2.items() if isinstance(v, bool)) or chk2["cold_items_with_train_pop"] or chk2["n_uncategorised"]:
            raise SystemExit("ABORT %s p%d: cold-first checks %s" % (ds, p, chk2))
        checks["unit"]["%s/p%d" % (ds, p)] = chk2
        checks["diag"]["%s/p%d" % (ds, p)] = diag2
        for name in ("CatPop", "SessCat"):
            r = {"dataset": ds, "method": name + " (reproduced)", "variant": "n/a", "mode": "heuristic", "model_seed": "NA (deterministic)",
                 "ckpt_path": "NA (no model; frequencies from %s/sessions_train.txt)" % data_dir, **lab, "run_stem": "", **labels}
            r.update(summarize(*heur[name], is_cold))
            rows.append(r)
        for name, (g, e) in cf.items():
            r = {"dataset": ds, "method": name, "variant": "n/a", "mode": "heuristic", "model_seed": "NA (deterministic)",
                 "ckpt_path": "NA (no model; frequencies from %s/sessions_train.txt)" % data_dir, **lab, "run_stem": "", **labels}
            r.update(summarize(g, e, is_cold))
            rows.append(r)
        # CatPro-CL S-Cold: value used by the manuscript (partition_e3_per_seed.csv) and recomputed from the dump
        cpz = [(r, z) for r, z in us if r["family"] == "catprocl" and r["variant"] == "scold"][0]
        s_cp = summarize(cpz[1]["g__proto_s0"], cpz[1]["e__proto_s0"], is_cold)
        old = e3idx[(ds, "CatPro-CL (scold)", p)]
        assert abs(float(old["Cold_HR@20"]) - s_cp["Cold_HR@20"]) == 0.0 and abs(float(old["Overall_HR@20"]) - s_cp["Overall_HR@20"]) == 0.0
        cp_vals[(ds, p)] = s_cp
        r = {"dataset": ds, "method": "CatPro-CL (scold)", "variant": "scold", "mode": "proto_s0", "model_seed": cpz[0]["model_seed"],
             "ckpt_path": cpz[1]["meta"].get("ckpt_path", ""), **lab, "run_stem": cpz[0]["run_stem"], **labels}
        r.update(s_cp)
        rows.append(r)
        # SessCat CategoryHit@K and the recomputed prior (check against partition_e2_catpop_prior.csv)
        for meth, (g, e) in (("SessCat", (gC, eC)), ("CatPop (prior, recomputed)", (gP, eP))):
            pol = {"tie_aware_expected": ta.expected_metrics(g, e, CAT_KS), "optimistic": ta.bound_metrics(g, e, "optimistic", CAT_KS),
                   "pessimistic": ta.bound_metrics(g, e, "pessimistic", CAT_KS)}
            for tp, mets in pol.items():
                for k in CAT_KS:
                    v = float(mets["HR@%d" % k].mean())
                    cat_rows.append({"branch": "corrected", **lab, "evaluator": ta.EVALUATOR_VERSION + " + e2 CatHit definition", "sigma": 0.0,
                                     "dataset": ds, "method": meth, "quantity": "CatHit", "K": k, "tie_policy": tp, "value": v,
                                     "n_queries": len(g), "query_set": "cold queries with target_cat >= 1 (category-level set)",
                                     "source": data_dir + "/sessions_train.txt; prefix of sessions_test.txt"})
                    if meth.startswith("CatPop"):
                        ev = e2prior[(ds, "CatPop", str(k), tp, p)]
                        if abs(ev - v) > 1e-12:
                            raise SystemExit("ABORT %s p%d: prior CatHit@%d %s %r != E2 %r" % (ds, p, k, tp, v, ev))
        # B7 prior-order RWPC
        rr = {"branch": "corrected", **lab, "dataset": ds, "n_queries": len(rw["opt"]),
              "query_set": "cold queries with target_cat >= 1 (category-level set)"}
        for k, v in rw.items():
            rr["RWPC_prior_HR@20_" + k] = float(v.mean())
        rr["E2_CatPop-RWPC_opt"] = e2prior[(ds, "CatPop-RWPC", "20", "optimistic", p)]
        rr["E2_CatPop-RWPC_pess"] = e2prior[(ds, "CatPop-RWPC", "20", "pessimistic", p)]
        cr = e3idx[(ds, "CatPop-Rand (suppl.)", p)]
        rr["E3_CatPop-Rand_Cold_HR@20"] = float(cr["Cold_HR@20"])
        rr["E3_CatPop-Rand_Cold_HR@20_opt"] = float(cr["Cold_HR@20_opt"])
        rr["E3_CatPop-Rand_Cold_HR@20_pess"] = float(cr["Cold_HR@20_pess"])
        rr["check_opt_pess_eq_E2"] = abs(rr["E2_CatPop-RWPC_opt"] - rr["RWPC_prior_HR@20_opt"]) < 1e-12 and \
            abs(rr["E2_CatPop-RWPC_pess"] - rr["RWPC_prior_HR@20_pess"]) < 1e-12
        same_set = rr["n_queries"] == int(cr["Cold_n"])
        rr["check_merged_eq_CatPopRand"] = same_set and abs(rr["RWPC_prior_HR@20_merged"] - rr["E3_CatPop-Rand_Cold_HR@20"]) < 1e-12
        rr["check_randbounds_eq_E3"] = same_set and abs(rr["RWPC_prior_HR@20_rand_opt"] - rr["E3_CatPop-Rand_Cold_HR@20_opt"]) < 1e-12 and \
            abs(rr["RWPC_prior_HR@20_rand_pess"] - rr["E3_CatPop-Rand_Cold_HR@20_pess"]) < 1e-12
        rr["check_block_within_bounds"] = bool(np.all(rw["block"] >= np.minimum(rw["opt"], rw["pess"]) - 1e-12) and
                                               np.all(rw["block"] <= np.maximum(rw["opt"], rw["pess"]) + 1e-12))
        rw_rows.append(rr)
        print(ds, p, "CF Cold %.4f / %.4f" % (rows[-3]["Cold_HR@20"], rows[-2]["Cold_HR@20"]), flush=True)
    checks["max_abs_diff_e3_reproduction"] = max_rep
    checks["run_json_checks_all_pass"] = all(c["pass"] for c in unit_checks)
    # unit test of the block-random enumeration against full permutation enumeration
    rng2 = np.random.default_rng(1)
    bt = []
    for _ in range(300):
        m = int(rng2.integers(0, 6))
        st = rng2.integers(1, 12, m)
        nc = int(rng2.integers(1, 15))
        gh = int(rng2.integers(0, 22))
        bt.append(abs(block_random_hr(gh, st, nc) - block_random_bruteforce(gh, st, nc)))
    checks["block_random_vs_permutation_enumeration_max_abs_diff"] = float(max(bt))
    # ---- outputs ----
    keys = e3head + [k for k in rows[0] if k not in e3head]
    wcsv("b1_partition_coldfirst_per_seed.csv", rows, keys)
    mets = [k for k in rows[0] if k.endswith(("HR@20", "MRR@20", "HR@10", "MRR@10", "_opt", "_pess"))]
    summ = []
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for meth in dict.fromkeys(r["method"] for r in rows):
            rr = [r for r in rows if r["dataset"] == ds and r["method"] == meth]
            s = {"dataset": ds, "method": meth, "variant": rr[0]["variant"], "mode": rr[0]["mode"], "n_seeds": len(rr),
                 "model_seed": ";".join(str(r["model_seed"]) for r in rr), **labels, "unit": "partition",
                 "split": "partition seeds " + ";".join(str(r["partition_seed"]) for r in rr),
                 "n_partitions": len(rr), "partitions": ";".join(str(r["partition"]) for r in rr)}
            for k in mets:
                v = np.array([r[k] for r in rr])
                s[k + "_mean"] = float(v.mean())
                s[k + "_std"] = float(v.std(ddof=1))
            for k in ("Overall_n", "Warm_n", "Cold_n"):
                s[k] = ";".join(str(r[k]) for r in rr)
            summ.append(s)
    wcsv("b1_partition_coldfirst_summary.csv", summ)
    # paired statistics, stats_secondary.csv style
    srows, dec = [], []
    sec = {(r["dataset"], r["comparison"]): r for r in csv.DictReader(open(os.path.join(G3S, "stats_secondary.csv")))}
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        ps = sorted({r["partition"] for r in rows if r["dataset"] == ds})
        lam_rho = {"retailrocket": "λ=0.3, ρ=0.5", "diginetica": "λ=0.3, ρ=0.5", "yoochoose": "λ=0.5, ρ=0.5", "cellphones": "λ=0.1, ρ=0.5"}[ds]
        for ctrl in ("CatPop-ColdFirst", "SessCat-ColdFirst", "SessCat (reproduced)", "CatPop (reproduced)"):
            cv = {r["partition"]: r for r in rows if r["dataset"] == ds and r["method"] == ctrl}
            for metric, scale in (("Cold_HR@20", 100.0), ("Overall_HR@20", 100.0), ("Cold_MRR@20", 100.0)):
                d = [scale * (cp_vals[(ds, p)][metric] - cv[p][metric]) for p in ps]
                st = tstats(d)
                comp = "CatPro-CL S-Cold (%s) − %s" % (lam_rho, ctrl)
                srows.append({"dataset": ds, "family": "secondary (descriptive, no test)" if not ctrl.startswith(("CatPop-Cold", "SessCat-Cold"))
                              else "B1 cold-first control (decision rule B1_coldfirst_rule.md)", "comparison": comp,
                              "metric": metric.replace("Overall_", ""), "unit": "pp", **st, "partitions": " ".join(map(str, ps)),
                              "per_partition": " ".join("%.6f" % x for x in d), "numpy_version": np.__version__})
                if ctrl.endswith("(reproduced)") and metric == "Cold_HR@20":
                    key = (ds, "CatPro-CL S-Cold (%s) − %s" % (lam_rho, ctrl.replace(" (reproduced)", "")))
                    o = sec[key]
                    checks.setdefault("stats_secondary_reproduction", []).append(
                        {"dataset": ds, "comparison": key[1], "mean": [float(o["mean"]), st["mean"]], "ci95": [[float(o["ci95_lo"]), float(o["ci95_hi"])], [st["ci95_lo"], st["ci95_hi"]]],
                         "k": [int(o["k_higher"]), st["k_higher"]], "pass": abs(float(o["mean"]) - st["mean"]) < 1e-9 and abs(float(o["ci95_lo"]) - st["ci95_lo"]) < 1e-9})
                if not ctrl.endswith("(reproduced)") and metric == "Cold_HR@20":
                    holds = st["ci95_lo"] > 0 and st["k_higher"] >= 9
                    dec.append({"dataset": ds, "control": ctrl, "mean_diff_pp": st["mean"], "ci95_lo": st["ci95_lo"], "ci95_hi": st["ci95_hi"],
                                "k_higher_of_10": st["k_higher"], "ci_above_0": st["ci95_lo"] > 0, "k_ge_9": st["k_higher"] >= 9,
                                "both_conditions": holds, "outcome": "outperforms" if holds else "does not outperform",
                                "rule_dataset": ds in RULE_DS})
    wcsv("b1_coldfirst_stats.csv", srows)
    for ctrl in ("CatPop-ColdFirst", "SessCat-ColdFirst"):
        dd = [r for r in dec if r["control"] == ctrl and r["rule_dataset"]]
        verdict = "outperforms" if all(r["both_conditions"] for r in dd) else "does not outperform"
        for r in dec:
            if r["control"] == ctrl:
                r["rule_verdict_RR_and_Digi"] = verdict
    wcsv("b1_decision.csv", dec)
    wcsv("b1_sesscat_cathit_per_partition.csv", cat_rows)
    cs = []
    for ds in dict.fromkeys(r["dataset"] for r in cat_rows):
        for meth in ("SessCat", "CatPop (prior, recomputed)"):
            for tp in ("tie_aware_expected", "optimistic", "pessimistic"):
                for k in CAT_KS:
                    v = np.array([r["value"] for r in cat_rows if r["dataset"] == ds and r["method"] == meth and r["tie_policy"] == tp and r["K"] == k])
                    cs.append({"branch": "corrected", "unit": "partition", "dataset": ds, "method": meth, "quantity": "CatHit", "K": k,
                               "tie_policy": tp, "mean": float(v.mean()), "sample_std": float(v.std(ddof=1)), "n_partitions": len(v)})
    wcsv("b1_sesscat_cathit_summary.csv", cs)
    wcsv("b7_rwpc_prior_per_partition.csv", rw_rows)
    rs = []
    for ds in dict.fromkeys(r["dataset"] for r in rw_rows):
        rr = [r for r in rw_rows if r["dataset"] == ds]
        s = {"dataset": ds, "n_partitions": len(rr), "query_set": rr[0]["query_set"]}
        for k in rr[0]:
            if k.startswith(("RWPC_", "E2_", "E3_")):
                v = np.array([r[k] for r in rr], float)
                s[k + "_mean"] = float(v.mean())
                s[k + "_std"] = float(v.std(ddof=1))
        for k in rr[0]:
            if k.startswith("check_"):
                s[k] = all(r[k] for r in rr)
        rs.append(s)
    wcsv("b7_rwpc_prior_summary.csv", rs)
    json.dump(checks, open(os.path.join(OUT, "b1_b7_checks.json"), "w"), indent=1, default=str)
    print("max |diff| E3 reproduction:", max_rep, "| run JSON checks pass:", checks["run_json_checks_all_pass"])
    for r in dec:
        print("%-12s %-18s d=%+.2f [%.2f, %.2f] k=%d -> %s" % (r["dataset"], r["control"], r["mean_diff_pp"], r["ci95_lo"], r["ci95_hi"],
                                                            r["k_higher_of_10"], r["outcome"]))


if __name__ == "__main__":
    main()
