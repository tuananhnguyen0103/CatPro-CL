#!/usr/bin/env python3
"""Cold-first controls (Table 6), SessCat CategoryHit@K (Table 5) and the prior-order RWPC expected value (B7), rebuilt
from the partition files of the ten cold-item partitions. CPU only; no model is run and no per-query dump is read.

    python revision/g3/review_2026-11-29/scripts/coldfirst_controls.py --data-root <data> --out <out>
        [--datasets retailrocket diginetica yoochoose cellphones] [--partitions 1 2 ... 10] [--check-dumps <dir>]

Inputs
  <data>/<dataset>_unified/cold_20_p1xx/ (p = 1..10, partition seed 100 + p), built by preprocessing/ from the public
  datasets with the cold-item lists of artifacts/partitions/<dataset>/p1xx/meta.json. Read from each folder:
    sessions_train.txt  CatTargetCount (category of the last item of every training session) and ItemPop (occurrences)
    sessions_test.txt   test queries: prefix = session[:-1], target = session[-1], in file order
    meta.json           n_items and cold_items (cold flag of every item and of every target)
    item2cat.json       category of every item (target category, prefix categories)
  From this release (read-only): the CatPro-CL S-Cold run files artifacts/results/<run>.json, found through
  revision/runs_manifest.csv (E4, A11, criteria=S-Cold, role=main), and, for the consistency checks only,
  revision/g3/analysis/partition_e3_per_seed.csv, partition_e2_catpop_prior.csv and revision/g3/stats/stats_secondary.csv.

Definitions (rule fixed before the run: revision/g3/B1_coldfirst_rule.md). Candidates = the full catalogue 1..n_items.
  CatPop            : lexicographic key (CatTargetCount[cat], ItemPop).                      [E3, revision/g1/E3]
  SessCat           : key (PrefixCatCount_s[cat], CatTargetCount[cat], ItemPop); prefix = every prefix item, cold
                      included; a query without a categorised prefix item falls back to CatPop.          [E3]
  CatPop-Rand       : key CatTargetCount[cat] only (every item of a category ties); supplementary.        [E3]
  CatPop-ColdFirst  : key (CatTargetCount[cat], is_cold, ItemPop): category order of CatPop; inside a category every
                      cold item before every warm item; the cold items of a category tie (ItemPop 0); warm items in
                      CatPop item-popularity order. Categories with equal CatTargetCount form one key level, as in
                      CatPop; inside such a level all cold items come first and tie.                         [B1]
  SessCat-ColdFirst : key (PrefixCatCount_s[cat], CatTargetCount[cat], is_cold, ItemPop); queries without a
                      categorised prefix item fall back to CatPop-ColdFirst.                                 [B1]
  Items without a category rank below every categorised item (category key -1).
  Metrics: tie-aware expected HR@K / MRR@K (Eq. 17, evaluation/tieaware.py) with optimistic (rank g+1) and pessimistic
  (rank g+e+1) bounds, Overall / Warm / Cold.
  CategoryHit@K (E2 definition, revision/g1/E2/e2_category_level.py): categories that own >= 1 catalogue item, ranked by
  (PrefixCatCount_s, CatTargetCount) for SessCat and by CatTargetCount for the CatPop prior; tie-aware expected value
  (K - g) / (e + 1) clipped to [0, 1] with optimistic / pessimistic bounds. Query set: cold queries whose target has a
  category ("target_cat >= 1" of the dumps, where --cat_offset shifts category ids by one; on the ten partitions it is
  every cold query).
  B7, RWPC with the CatPop category order: bounds as Table 5 (tied categories after / before the target category, random
  order inside the category), expected value with the tied categories merged into one random block (= CatPop-Rand),
  and expected value under a uniformly random order of the tied categories as blocks (exact enumeration).
  Tie sensitivity (b1_tie_sensitivity.csv): Cold HR@20 of the cold-first controls when categories with equal keys are
  put in a uniformly random order as whole blocks instead of one merged key level.

Outputs (--out; same columns as revision/g3/review_2026-11-29/results/):
  b1_partition_coldfirst_per_seed.csv, b1_partition_coldfirst_summary.csv, b1_coldfirst_stats.csv, b1_decision.csv,
  b1_sesscat_cathit_per_partition.csv, b1_sesscat_cathit_summary.csv, b7_rwpc_prior_per_partition.csv,
  b7_rwpc_prior_summary.csv, b1_tie_sensitivity.csv, coldfirst_checks.json, coldfirst_tables.md.
  The paired statistics and the decision need all ten partitions and are skipped otherwise.

--check-dumps DIR (optional): DIR holds manifest_dump.csv of tools/g3/dump_partition.py (columns dataset, family, variant,
partition, ..., npz). Checks that the dumps of SR-GNN and of CatPro-CL S-Cold agree with the partition files (query order,
targets, cold flags, category-level query set, item categories) and that the CatPro-CL S-Cold metrics recomputed from the
dumped g, e equal the run file. The outputs never depend on the dumps.

Exit code 0 when every check passes; the outputs are written either way.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))  # release root
sys.path.insert(0, ROOT)
from evaluation import tieaware as ta  # noqa: E402

DATASETS = ("retailrocket", "diginetica", "yoochoose", "cellphones")
DATA_DIR = {"retailrocket": "retailrocket_unified", "diginetica": "diginetica_unified", "yoochoose": "yoochoose_unified",
            "cellphones": "amazon_cellphones_unified"}
ARTIFACT_DIR = {"retailrocket": "retailrocket", "diginetica": "diginetica", "yoochoose": "yoochoose",
                "cellphones": "amazon_cellphones"}
DS_TAG = {"yoochoose_1_64": "yoochoose"}  # dataset tag of runs_manifest.csv / dump manifests
PARTITIONS = tuple(range(1, 11))
T975_DF9 = 2.2621571627982053  # Student t quantile 0.975, df 9 (no scipy; the value used by b1_coldfirst_stats.csv)
KS = (10, 20)
CAT_KS = (1, 5, 10, 20)
RULE_DS = ("retailrocket", "diginetica")
CONTROLS = ("CatPop-ColdFirst", "SessCat-ColdFirst")
HEURISTICS = ("CatPop", "SessCat", "CatPop-Rand (suppl.)") + CONTROLS
QS_CAT = "cold queries with target_cat >= 1 (category-level set)"
LABELS = {"branch": "corrected", "evaluator": ta.EVALUATOR_VERSION + " expected_metrics", "sigma": 0,
          "tie_policy": "tie_aware_expected (opt/pess = optimistic/pessimistic bounds)"}
HEAD = ["dataset", "method", "variant", "mode", "model_seed", "ckpt_path", "unit", "partition", "partition_seed", "split",
        "run_stem"] + list(LABELS)
TOL = 1e-12


# ---- partition data -------------------------------------------------------------------------------------------------
def load_sessions(p):
    """One session per non-empty line, item ids separated by blanks (from E3 e3_category_baselines.py)."""
    with open(p) as f:
        return [list(map(int, line.split())) for line in f if line.strip()]


def sha256(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def partition_dir(data_root, ds, p):
    return os.path.join(data_root, DATA_DIR[ds], "cold_20_p%d" % (100 + p))


# ---- metrics (from E3 summarize, plus MRR@20 bounds as in b1_b7_coldfirst.py) ---------------------------------------
def summarize(g, e, is_cold):
    """Mean tie-aware HR@K / MRR@K, HR@20 and MRR@20 bounds and n, Overall / Warm / Cold.
    Origin: revision/g1/E3/e3_category_baselines.py::summarize, extended with the MRR@20 bounds of
    revision/g3/review_2026-11-29/scripts/b1_b7_coldfirst.py::summarize (same key order)."""
    out = {}
    m = ta.expected_metrics(g, e, KS)
    o = ta.bound_metrics(g, e, "optimistic", KS)
    p = ta.bound_metrics(g, e, "pessimistic", KS)
    masks = (("Overall", np.ones_like(is_cold)), ("Warm", ~is_cold), ("Cold", is_cold))
    for subset, mask in masks:
        for k in KS:
            out["%s_HR@%d" % (subset, k)] = float(m["HR@%d" % k][mask].mean())
            out["%s_MRR@%d" % (subset, k)] = float(m["MRR@%d" % k][mask].mean())
        out["%s_HR@20_opt" % subset] = float(o["HR@20"][mask].mean())
        out["%s_HR@20_pess" % subset] = float(p["HR@20"][mask].mean())
        out["%s_n" % subset] = int(mask.sum())
    for subset, mask in masks:
        out["%s_MRR@20_opt" % subset] = float(o["MRR@20"][mask].mean())
        out["%s_MRR@20_pess" % subset] = float(p["MRR@20"][mask].mean())
    return out


def run_file_metrics(test):
    """The same keys from the test block of a run file (evaluation/evaluator.py names)."""
    out = {}
    for subset, pre, nk in (("Overall", "", "n_overall"), ("Warm", "Warm_", "n_warm"), ("Cold", "Cold_", "n_cold")):
        for k in KS:
            out["%s_HR@%d" % (subset, k)] = float(test[pre + "HR@%d" % k])
            out["%s_MRR@%d" % (subset, k)] = float(test[pre + "MRR@%d" % k])
        out["%s_HR@20_opt" % subset] = float(test[pre + "HR@20_optimistic"])
        out["%s_HR@20_pess" % subset] = float(test[pre + "HR@20_pessimistic"])
        out["%s_n" % subset] = int(test[nk])
    for subset, pre in (("Overall", ""), ("Warm", "Warm_"), ("Cold", "Cold_")):
        out["%s_MRR@20_opt" % subset] = float(test[pre + "MRR@20_optimistic"])
        out["%s_MRR@20_pess" % subset] = float(test[pre + "MRR@20_pessimistic"])
    return out


# ---- B7 / tie sensitivity: random block order (from b1_b7_coldfirst.py, unchanged) ----------------------------------
def block_random_hr(G_hi, sizes_tied, n_c, K=20):
    """E[HR@K] when the target category (n_c items, target uniform inside) and the m tied categories are put in a
    uniformly random order as blocks, after G_hi items of strictly higher categories. The set of tied categories
    before the target is a uniformly random k-subset given k ~ U{0..m}: P(A) = k!(m-k)!/(m+1)!.
    Origin: revision/g3/review_2026-11-29/scripts/b1_b7_coldfirst.py::block_random_hr (v2.0-resubmission)."""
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
    """Full permutation enumeration of block_random_hr (unit test; origin: b1_b7_coldfirst.py)."""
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


def dense(*cols):
    """Dense lexicographic rank (primary key = cols[0]); independent brute-force scores (origin: E3 / b1_b7_coldfirst.py)."""
    o = np.lexsort(cols[::-1])
    st = np.stack([c[o] for c in cols], 1)
    new = np.r_[True, (np.diff(st, axis=0) != 0).any(1)]
    r = np.empty(len(o), np.float64)
    r[o] = np.cumsum(new)
    return r


# ---- one partition --------------------------------------------------------------------------------------------------
def partition_unit(d, rng, n_brute):
    """CatPop, SessCat, CatPop-Rand, CatPop-ColdFirst, SessCat-ColdFirst (g, e per test query), SessCat / prior
    CategoryHit counts, prior-order RWPC and the tie sensitivity of the cold-first controls for one partition folder.
    Combines revision/g1/E3/e3_category_baselines.py::heuristics and b1_b7_coldfirst.py::coldfirst_unit, with the
    targets, cold flags and target categories taken from the partition files instead of a dump."""
    train = load_sessions(os.path.join(d, "sessions_train.txt"))
    test = load_sessions(os.path.join(d, "sessions_test.txt"))
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(d, "item2cat.json")) as f:
        i2c = {int(k): int(v) for k, v in json.load(f).items()}
    n = int(meta["n_items"])
    item_cat = np.full(n + 1, -1, np.int64)
    for i, c in i2c.items():
        if 1 <= i <= n:
            item_cat[i] = c
    ic = np.zeros(n + 1, bool)
    ic[list(meta["cold_items"])] = True
    has = item_cat >= 0
    tgt = np.array([s[-1] for s in test], np.int64)
    is_cold = ic[tgt]
    chk = {"n_test_queries": len(test), "n_cold_queries": int(is_cold.sum()),
           "test_sessions_len_lt2": int(sum(1 for s in test if len(s) < 2)),
           "train_sessions_len_lt2": int(sum(1 for s in train if len(s) < 2))}
    pop = np.bincount(np.concatenate([np.asarray(s, np.int64) for s in train]), minlength=n + 1).astype(np.int64)
    if len(pop) != n + 1:
        raise SystemExit("ABORT: %s: item id > n_items in sessions_train.txt" % d)
    chk["cold_items_with_train_pop"] = int(pop[ic].astype(bool).sum())
    chk["n_uncategorised"] = int((~has[1:]).sum())
    cats = np.unique(item_cat[1:][has[1:]])
    cmax = int(cats.max()) + 1
    last_cat = item_cat[np.array([s[-1] for s in train], np.int64)]
    cat_tgt = np.bincount(last_cat[last_cat >= 0], minlength=cmax).astype(np.int64)
    M2 = int(pop.max()) + 1
    cp_item = np.where(has, cat_tgt[np.clip(item_cat, 0, None)], -1)  # -1 for uncategorised
    # E3 keys: CatPop = (cp_item, pop), SessCat adds the prefix count on top (factor M1)
    base = (cp_item + 1) * M2 + pop
    M1 = (int(cat_tgt.max()) + 2) * M2
    # B1 keys: CatPop-ColdFirst = (cp_item, is_cold, pop), SessCat-ColdFirst adds the prefix count (factor M1cf)
    flag = ic.astype(np.int64)
    base_cf = (cp_item + 1) * (2 * M2) + flag * M2 + pop
    M1cf = (int(cat_tgt.max()) + 2) * 2 * M2
    assert M1cf * 60 < 2 ** 62 and M1 * 60 < 2 ** 62
    cand = np.arange(1, n + 1)
    cat_c = item_cat[cand]
    has_c = cat_c >= 0
    cat_c0 = np.clip(cat_c, 0, None)
    base_c = base[cand]
    bcf_c = base_cf[cand]

    def ge_sorted(keys_cand, keys_t):
        srt = np.sort(keys_cand)
        hi = np.searchsorted(srt, keys_t, side="right")
        lo = np.searchsorted(srt, keys_t, side="left")
        return (len(srt) - hi).astype(np.int64), (hi - lo - 1).astype(np.int64)

    ge = {"CatPop": ge_sorted(base_c, base[tgt]), "CatPop-Rand (suppl.)": ge_sorted(cp_item[cand], cp_item[tgt]),
          "CatPop-ColdFirst": ge_sorted(bcf_c, base_cf[tgt])}
    nq = len(test)
    g_sc, e_sc = np.empty(nq, np.int64), np.empty(nq, np.int64)
    g_sf, e_sf = np.empty(nq, np.int64), np.empty(nq, np.int64)
    # category level: categories that own >= 1 catalogue item; SessCat key (prefix count, CatTargetCount)
    sizes = np.bincount(item_cat[1:][has[1:]], minlength=cmax)[cats]
    ncold = np.bincount(item_cat[1:][has[1:] & ic[1:]], minlength=cmax)[cats]
    ct_cats = cat_tgt[cats]
    BIGC = int(cat_tgt.max()) + 1
    pos = {int(c): i for i, c in enumerate(cats)}
    cold_q = np.where(is_cold & (item_cat[tgt] >= 0))[0]
    qpos = {int(q): j for j, q in enumerate(cold_q)}
    nc = len(cold_q)
    gC, eC, gP, eP = (np.empty(nc, np.int64) for _ in range(4))
    tie_blk = {"CatPop-ColdFirst": np.empty(nc, np.float64), "SessCat-ColdFirst": np.empty(nc, np.float64)}
    cache_prior = {}
    no_prefix_cat = 0
    for q, s in enumerate(test):
        t = tgt[q]
        pc = item_cat[np.asarray(s[:-1], np.int64)]
        pc = pc[pc >= 0]
        sc = np.zeros(cmax, np.int64)
        if len(pc):
            u, cnt = np.unique(pc, return_counts=True)
            sc[u] = cnt
            sci = np.where(has_c, sc[cat_c0], 0)
            sct = sc[item_cat[t]] if item_cat[t] >= 0 else 0
            k = base_c + sci * M1
            kt = base[t] + sct * M1
            g_sc[q] = int((k > kt).sum())
            e_sc[q] = int((k == kt).sum()) - 1
            k = bcf_c + sci * M1cf
            kt = base_cf[t] + sct * M1cf
            g_sf[q] = int((k > kt).sum())
            e_sf[q] = int((k == kt).sum()) - 1
        else:
            no_prefix_cat += 1
            g_sc[q], e_sc[q] = ge["CatPop"][0][q], ge["CatPop"][1][q]
            g_sf[q], e_sf[q] = ge["CatPop-ColdFirst"][0][q], ge["CatPop-ColdFirst"][1][q]
        j = qpos.get(q)
        if j is None:
            continue
        c = int(item_cat[t])
        i = pos[c]
        v = sc[cats] * BIGC + ct_cats
        gC[j] = int((v > v[i]).sum())
        eC[j] = int((v == v[i]).sum()) - 1
        if c not in cache_prior:
            hi = ct_cats > ct_cats[i]
            tie = ct_cats == ct_cats[i]
            tie[i] = False
            cache_prior[c] = (int(hi.sum()), int(tie.sum()),
                              block_random_hr(int(sizes[hi].sum()), sizes[tie], int(ncold[i])))
        gP[j], eP[j], tie_blk["CatPop-ColdFirst"][j] = cache_prior[c]
        hi = v > v[i]
        Ghi = int(sizes[hi].sum())
        if Ghi >= 20:
            tie_blk["SessCat-ColdFirst"][j] = 0.0
        else:
            tie = v == v[i]
            tie[i] = False
            tie_blk["SessCat-ColdFirst"][j] = block_random_hr(Ghi, sizes[tie], int(ncold[i]))
    ge["SessCat"] = (g_sc, e_sc)
    ge["SessCat-ColdFirst"] = (g_sf, e_sf)
    chk["n_cold_queries_catlevel"] = int(nc)
    # analytic check for every cold target of CatPop-ColdFirst: g = # items of strictly higher categories,
    # e + 1 = # cold items at the key level of the target category
    g_cp, e_cp = ge["CatPop-ColdFirst"]
    cp_c = cp_item[cand]
    srt_cp = np.sort(cp_c)
    ok = True
    lvl_cold = {}
    for q in np.where(is_cold)[0]:
        kk = cp_item[tgt[q]]
        if kk not in lvl_cold:
            lvl_cold[kk] = int(((cp_c == kk) & ic[cand]).sum())
        ok &= bool(g_cp[q] == len(srt_cp) - np.searchsorted(srt_cp, kk, side="right")) and bool(e_cp[q] == lvl_cold[kk] - 1)
    chk["analytic_cold_CatPopColdFirst"] = bool(ok)
    # brute force: dense lexicographic scores per query counted with tieaware.counts_from_scores
    if n_brute:
        cold_idx = np.where(is_cold)[0]
        qs = np.unique(np.r_[rng.choice(nq, min(n_brute, nq), replace=False),
                             rng.choice(cold_idx, min(n_brute, len(cold_idx)), replace=False) if len(cold_idx) else []]).astype(np.int64)
        ck, fl, pf = cp_item.astype(np.float64), flag.astype(np.float64), pop.astype(np.float64)
        fixed = {"CatPop": dense(ck, pf), "CatPop-Rand (suppl.)": ck.copy(), "CatPop-ColdFirst": dense(ck, fl, pf)}
        good = {m: True for m in HEURISTICS}
        for q in qs:
            pcnt = np.zeros(cmax, np.int64)
            for it in test[q][:-1]:
                if item_cat[it] >= 0:
                    pcnt[item_cat[it]] += 1
            sk = np.where(has, pcnt[np.clip(item_cat, 0, None)], 0).astype(np.float64)
            no_cat = not (pcnt > 0).any()
            scores = dict(fixed)
            scores["SessCat"] = fixed["CatPop"] if no_cat else dense(sk, ck, pf)
            scores["SessCat-ColdFirst"] = fixed["CatPop-ColdFirst"] if no_cat else dense(sk, ck, fl, pf)
            for m, arr in scores.items():
                a = arr.copy()
                a[0] = -np.inf
                g2, e2 = ta.counts_from_scores(a[None, :], np.array([tgt[q]]), ignore_index=0)
                good[m] &= int(g2[0]) == int(ge[m][0][q]) and int(e2[0]) == int(ge[m][1][q])
        for m in HEURISTICS:
            chk["bruteforce_" + m.split(" ")[0]] = bool(good[m])
        chk["n_bruteforce_queries"] = int(len(qs))
    # prior-order RWPC (B7) on the category-level cold query set (from b1_b7_coldfirst.py::coldfirst_unit)
    tc = item_cat[tgt[cold_q]]
    G_hi, G_tie, n_c, m_tied = (np.empty(nc, np.int64) for _ in range(4))
    blk = np.empty(nc, np.float64)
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
            "frac_G_hi_lt_20": float((G_hi < 20).mean()), "n_cold_q_catlevel": int(nc), "n_cold_q_all": int(is_cold.sum()),
            "n_categories": int(len(cats)), "queries_without_prefix_category": int(no_prefix_cat)}
    part = {"tgt": tgt, "is_cold": is_cold, "ic": ic, "item_cat": item_cat, "cold_q": cold_q,
            "sess_len": np.array([len(s) - 1 for s in test], np.int64)}
    return ge, (gC, eC), (gP, eP), rw, tie_blk, chk, diag, part


# ---- statistics -----------------------------------------------------------------------------------------------------
def tstats(d):
    """Paired-difference summary over the ten partitions (origin: b1_b7_coldfirst.py::tstats)."""
    d = np.asarray(d, float)
    n = len(d)
    assert n == 10
    mu, sd = float(d.mean()), float(d.std(ddof=1))
    h = T975_DF9 * sd / math.sqrt(n)
    return dict(n=n, mean=mu, sd=sd, ci95_lo=mu - h, ci95_hi=mu + h, t_df=n - 1, min=float(d.min()), max=float(d.max()),
                k_higher=int((d > 0).sum()), n_zero=int((d == 0).sum()), n_lower=int((d < 0).sum()))


def std1(v):
    v = np.asarray(v, float)
    return float(v.std(ddof=1)) if len(v) > 1 else float("nan")


def wcsv(out, name, rows, keys=None):
    keys = keys or list(rows[0].keys())
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:  # λ, ρ, − in b1_coldfirst_stats.csv
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---- release inputs -------------------------------------------------------------------------------------------------
def catprocl_runs(root):
    """(dataset, partition) -> runs_manifest.csv row of the CatPro-CL S-Cold run (E4, A11, criteria=S-Cold, role=main)."""
    out = {}
    for r in read_csv(os.path.join(root, "revision", "runs_manifest.csv")):
        flags = r["flags"].split(";")
        if r["exp_code"] == "E4" and r["method"] == "A11" and r["branch"] == "corrected" and \
                "criteria=S-Cold" in flags and "role=main" in flags:
            key = (DS_TAG.get(r["dataset"], r["dataset"]), int(r["partition_seed"]) - 100)
            if key in out:
                raise SystemExit("ABORT: two CatPro-CL S-Cold runs for %s p%d in runs_manifest.csv" % key)
            out[key] = r
    return out


def check_dumps(dump_dir, ds, p, part, cp_row, checks):
    """Consistency of the per-query dumps (tools/g3/dump_partition.py) with the partition files and the run file."""
    man = os.path.join(dump_dir, "manifest_dump.csv")
    rows = [r for r in read_csv(man) if DS_TAG.get(r["dataset"], r["dataset"]) == ds and int(r["partition"]) == p]
    res = {}
    for fam, var in (("srgnn", "base"), ("catprocl", "scold")):
        rr = [r for r in rows if r["family"] == fam and r["variant"] == var]
        if len(rr) != 1:
            res[fam] = "no single dump row"
            checks["failures"].append("dumps %s p%d: %d %s/%s rows" % (ds, p, len(rr), fam, var))
            continue
        npz = os.path.join(dump_dir, os.path.expanduser(rr[0]["npz"]))
        z = np.load(npz, allow_pickle=False)
        qid = z["qid"]
        perm = len(qid) == len(part["tgt"]) and np.array_equal(np.sort(qid), np.arange(len(part["tgt"])))
        c = {"qid_is_permutation": bool(perm), "qid_is_file_order": bool(perm and np.array_equal(qid, np.arange(len(qid))))}
        if perm:
            c["targets_equal"] = bool(np.array_equal(part["tgt"][qid], z["target"]))
            c["sess_len_equal"] = bool(np.array_equal(part["sess_len"][qid], z["sess_len"]))
            c["is_cold_equal"] = bool(np.array_equal(part["is_cold"][qid], z["is_cold"].astype(bool)))
            c["is_cold_item_equal"] = bool(np.array_equal(part["ic"], z["is_cold_item"]))
            cl = np.zeros(len(qid), bool)
            cl[part["cold_q"]] = True
            c["catlevel_set_equal_target_cat_ge_1"] = bool(np.array_equal(cl[qid], z["is_cold"].astype(bool) & (z["target_cat"] >= 1)))
            ic_ = part["item_cat"]
            offs = [o for o in (0, 1) if np.array_equal(np.where(ic_ >= 0, ic_ + o, -1), z["item_cat"])]
            c["item_cat_equal_with_offset"] = offs[0] if offs else None
        if fam == "catprocl" and perm:
            s = summarize(z["g__proto_s0"][np.argsort(qid)], z["e__proto_s0"][np.argsort(qid)], part["is_cold"])
            c["catprocl_dump_vs_run_file_max_abs_diff"] = max(abs(s[k] - cp_row[k]) for k in s)
        bad = [k for k, v in c.items() if v is False or v is None or (k.endswith("max_abs_diff") and v >= TOL)]
        if bad:
            checks["failures"].append("dumps %s p%d %s: %s" % (ds, p, fam, bad))
        res[fam] = c
    checks["dumps"]["%s/p%d" % (ds, p)] = res


# ---- main -----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", required=True, help="folder holding <dataset>_unified/cold_20_p1xx/")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    ap.add_argument("--partitions", nargs="+", type=int, default=list(PARTITIONS), choices=PARTITIONS)
    ap.add_argument("--check-dumps", default=None, metavar="DIR", help="optional: folder with manifest_dump.csv")
    ap.add_argument("--bruteforce", type=int, default=200, help="random queries (and random cold queries) per partition "
                    "checked by brute force; 0 disables")
    a = ap.parse_args()
    t0 = time.time()
    data_root = os.path.abspath(a.data_root)
    os.makedirs(a.out, exist_ok=True)
    datasets = [d for d in DATASETS if d in a.datasets]
    parts = sorted(set(a.partitions))
    runs = catprocl_runs(ROOT)
    an = os.path.join(ROOT, "revision", "g3", "analysis")
    e3idx = {(r["dataset"], r["method"], int(r["partition"])): r for r in read_csv(os.path.join(an, "partition_e3_per_seed.csv"))}
    e2prior = {(r["dataset"], r["method"], r["K"], r["tie_policy"], int(r["partition"])): float(r["value"])
               for r in read_csv(os.path.join(an, "partition_e2_catpop_prior.csv"))}
    sec = {(r["dataset"], r["comparison"]): r for r in read_csv(os.path.join(ROOT, "revision", "g3", "stats", "stats_secondary.csv"))}
    checks = {"inputs": {}, "unit": {}, "diag": {}, "e3_reproduction": [], "failures": [], "dumps": {},
              "release_root": ROOT, "data_root": data_root, "numpy_version": np.__version__}
    rows, cat_rows, rw_rows, tie_rows = [], [], [], []
    cp_vals, lam_rho = {}, {}
    max_rep = 0.0

    def fail(msg):
        checks["failures"].append(msg)
        print("CHECK FAILED: " + msg, flush=True)

    for ds in datasets:
        for p in parts:
            d = partition_dir(data_root, ds, p)
            if not os.path.isdir(d):
                raise SystemExit("ABORT: partition folder %s not found (see README: build it with preprocessing/)" % d)
            unit = "%s/p%d" % (ds, p)
            rng = np.random.default_rng(1000 * (DATASETS.index(ds) + 1) + p)
            ge, (gC, eC), (gP, eP), rw, tie_blk, chk, diag, part = partition_unit(d, rng, a.bruteforce)
            is_cold = part["is_cold"]
            # inputs: released cold-item list, and the data files the CatPro-CL run was trained and tested on
            inp = {}
            rel_meta = os.path.join(ROOT, "artifacts", "partitions", ARTIFACT_DIR[ds], "p%d" % (100 + p), "meta.json")
            with open(os.path.join(d, "meta.json")) as f:
                cold_d = sorted(json.load(f)["cold_items"])
            if os.path.isfile(rel_meta):
                with open(rel_meta) as f:
                    inp["cold_items_equal_released_list"] = sorted(json.load(f)["cold_items"]) == cold_d
            else:
                inp["cold_items_equal_released_list"] = None
            rr = runs.get((ds, p))
            if rr is None:
                raise SystemExit("ABORT: no CatPro-CL S-Cold run for %s p%d in revision/runs_manifest.csv" % (ds, p))
            rf = os.path.join(ROOT, rr["release_file"])
            inp["run_file"] = rr["release_file"]
            inp["run_file_sha256_equal_manifest"] = sha256(rf) == rr["release_sha256"]
            with open(rf, encoding="utf-8") as f:
                rj = json.load(f)
            inp["run_partition_folder_name_equal"] = os.path.basename(os.path.normpath(rj["data_dir"])) == os.path.basename(d)
            for fn in ("sessions_train.txt", "sessions_test.txt", "item2cat.json", "meta.json"):
                inp["sha256_16_equal_run_file:" + fn] = sha256(os.path.join(d, fn))[:16] == rj["data_files_sha256"][fn]
            cp = run_file_metrics(rj["test"])
            inp["run_file_n_equal_partition"] = (cp["Overall_n"], cp["Cold_n"]) == (len(is_cold), int(is_cold.sum()))
            checks["inputs"][unit] = inp
            for k, v in inp.items():
                if v is False or v is None:
                    fail("%s: input check %s = %s" % (unit, k, v))
            for k in ("cold_items_with_train_pop", "n_uncategorised", "test_sessions_len_lt2", "train_sessions_len_lt2"):
                if chk[k]:
                    fail("%s: %s = %d" % (unit, k, chk[k]))
            for k, v in chk.items():
                if v is False:
                    fail("%s: %s" % (unit, k))
            checks["unit"][unit] = chk
            checks["diag"][unit] = diag
            lab = {"unit": "partition", "partition": p, "partition_seed": 100 + p, "split": "p%d (partition seed %d)" % (p, 100 + p)}
            src = "NA (no model; frequencies from %s/sessions_train.txt)" % d
            summ = {m: summarize(*ge[m], is_cold) for m in HEURISTICS}
            # (1) CatPop / SessCat / CatPop-Rand and CatPro-CL S-Cold against revision/g3/analysis/partition_e3_per_seed.csv
            for name, s in (("CatPop", summ["CatPop"]), ("SessCat", summ["SessCat"]),
                            ("CatPop-Rand (suppl.)", summ["CatPop-Rand (suppl.)"]), ("CatPro-CL (scold)", cp)):
                old = e3idx.get((ds, name, p))
                if old is None:
                    fail("%s: %s missing from partition_e3_per_seed.csv" % (unit, name))
                    continue
                mx = max(abs(float(old[k]) - v) for k, v in s.items() if k in old)
                max_rep = max(max_rep, mx)
                checks["e3_reproduction"].append({"dataset": ds, "partition": p, "method": name, "max_abs_diff_all_metrics": mx})
                if not mx < TOL:
                    fail("%s: %s differs from partition_e3_per_seed.csv (max |diff| %g)" % (unit, name, mx))
            for name in ("CatPop", "SessCat") + CONTROLS:
                r = {"dataset": ds, "method": name + " (reproduced)" if name in ("CatPop", "SessCat") else name,
                     "variant": "n/a", "mode": "heuristic", "model_seed": "NA (deterministic)", "ckpt_path": src, **lab,
                     "run_stem": "", **LABELS}
                r.update(summ[name])
                rows.append(r)
            lam_rho.setdefault(ds, set()).add("λ=%g, ρ=%g" % (rj["lambda"], rj["rho"]))
            cp_vals[(ds, p)] = cp
            r = {"dataset": ds, "method": "CatPro-CL (scold)", "variant": "scold", "mode": "proto_s0", "model_seed": rj["model_seed"],
                 "ckpt_path": rj.get("checkpoint_path", ""), **lab, "run_stem": rj["run_stem"], **LABELS}
            r.update(cp)
            rows.append(r)
            if a.check_dumps:
                check_dumps(a.check_dumps, ds, p, part, cp, checks)
            # (2) SessCat CategoryHit@K and the recomputed CatPop prior (checked against partition_e2_catpop_prior.csv)
            for meth, (g, e) in (("SessCat", (gC, eC)), ("CatPop (prior, recomputed)", (gP, eP))):
                pol = {"tie_aware_expected": ta.expected_metrics(g, e, CAT_KS), "optimistic": ta.bound_metrics(g, e, "optimistic", CAT_KS),
                       "pessimistic": ta.bound_metrics(g, e, "pessimistic", CAT_KS)}
                for tp, mets in pol.items():
                    for k in CAT_KS:
                        v = float(mets["HR@%d" % k].mean())
                        cat_rows.append({"branch": "corrected", **lab, "evaluator": ta.EVALUATOR_VERSION + " + e2 CatHit definition",
                                         "sigma": 0.0, "dataset": ds, "method": meth, "quantity": "CatHit", "K": k, "tie_policy": tp,
                                         "value": v, "n_queries": len(g), "query_set": QS_CAT,
                                         "source": d + "/sessions_train.txt; prefix of sessions_test.txt"})
                        if meth.startswith("CatPop"):
                            ev = e2prior.get((ds, "CatPop", str(k), tp, p))
                            if ev is None or not abs(ev - v) < TOL:
                                fail("%s: prior CatHit@%d %s %r != partition_e2_catpop_prior.csv %r" % (unit, k, tp, v, ev))
            # (3) B7 prior-order RWPC
            rr7 = {"branch": "corrected", **lab, "dataset": ds, "n_queries": len(rw["opt"]), "query_set": QS_CAT}
            for k, v in rw.items():
                rr7["RWPC_prior_HR@20_" + k] = float(v.mean())
            rr7["E2_CatPop-RWPC_opt"] = e2prior[(ds, "CatPop-RWPC", "20", "optimistic", p)]
            rr7["E2_CatPop-RWPC_pess"] = e2prior[(ds, "CatPop-RWPC", "20", "pessimistic", p)]
            cr = e3idx[(ds, "CatPop-Rand (suppl.)", p)]
            rr7["E3_CatPop-Rand_Cold_HR@20"] = float(cr["Cold_HR@20"])
            rr7["E3_CatPop-Rand_Cold_HR@20_opt"] = float(cr["Cold_HR@20_opt"])
            rr7["E3_CatPop-Rand_Cold_HR@20_pess"] = float(cr["Cold_HR@20_pess"])
            rr7["check_opt_pess_eq_E2"] = abs(rr7["E2_CatPop-RWPC_opt"] - rr7["RWPC_prior_HR@20_opt"]) < TOL and \
                abs(rr7["E2_CatPop-RWPC_pess"] - rr7["RWPC_prior_HR@20_pess"]) < TOL
            same_set = rr7["n_queries"] == int(cr["Cold_n"])
            rr7["check_merged_eq_CatPopRand"] = same_set and abs(rr7["RWPC_prior_HR@20_merged"] - rr7["E3_CatPop-Rand_Cold_HR@20"]) < TOL
            rr7["check_randbounds_eq_E3"] = same_set and abs(rr7["RWPC_prior_HR@20_rand_opt"] - rr7["E3_CatPop-Rand_Cold_HR@20_opt"]) < TOL \
                and abs(rr7["RWPC_prior_HR@20_rand_pess"] - rr7["E3_CatPop-Rand_Cold_HR@20_pess"]) < TOL
            rr7["check_block_within_bounds"] = bool(np.all(rw["block"] >= np.minimum(rw["opt"], rw["pess"]) - TOL) and
                                                    np.all(rw["block"] <= np.maximum(rw["opt"], rw["pess"]) + TOL))
            for k in [k for k in rr7 if k.startswith("check_")]:
                if not rr7[k]:
                    fail("%s: B7 %s" % (unit, k))
            rw_rows.append(rr7)
            # (4) tie sensitivity of the cold-first controls
            for name in CONTROLS:
                m = summ[name]["Cold_HR@20"]
                v = tie_blk[name]
                tie_rows.append({"dataset": ds, "partition": p, "partition_seed": 100 + p, "control": name, "n_cold_queries": len(v),
                                 "Cold_HR@20_merged_level": m, "Cold_HR@20_block_random": float(np.mean(v)),
                                 "diff_pp": 100 * (float(np.mean(v)) - m)})
            print("%-12s p%-2d Cold HR@20  CatPop-ColdFirst %.4f  SessCat-ColdFirst %.4f  CatPro-CL %.4f  (%.0f s)"
                  % (ds, p, summ["CatPop-ColdFirst"]["Cold_HR@20"], summ["SessCat-ColdFirst"]["Cold_HR@20"], cp["Cold_HR@20"],
                     time.time() - t0), flush=True)
    checks["max_abs_diff_e3_reproduction"] = max_rep
    rng2 = np.random.default_rng(1)
    bt = []
    for _ in range(300):
        m = int(rng2.integers(0, 6))
        st = rng2.integers(1, 12, m)
        nc_ = int(rng2.integers(1, 15))
        gh = int(rng2.integers(0, 22))
        bt.append(abs(block_random_hr(gh, st, nc_) - block_random_bruteforce(gh, st, nc_)))
    checks["block_random_vs_permutation_enumeration_max_abs_diff"] = float(max(bt))
    if not max(bt) < 1e-9:
        fail("block_random_hr differs from the permutation enumeration (%g)" % max(bt))
    for ds, lr in lam_rho.items():
        if len(lr) != 1:
            fail("%s: CatPro-CL S-Cold runs with different (λ, ρ): %s" % (ds, sorted(lr)))
    lam_rho = {ds: sorted(lr)[0] for ds, lr in lam_rho.items()}

    # ---- outputs ----
    keys = HEAD + [k for k in rows[0] if k not in HEAD]
    wcsv(a.out, "b1_partition_coldfirst_per_seed.csv", rows, keys)
    mets = [k for k in rows[0] if k.endswith(("HR@20", "MRR@20", "HR@10", "MRR@10", "_opt", "_pess"))]
    summ_rows = []
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for meth in dict.fromkeys(r["method"] for r in rows):
            rr = [r for r in rows if r["dataset"] == ds and r["method"] == meth]
            s = {"dataset": ds, "method": meth, "variant": rr[0]["variant"], "mode": rr[0]["mode"], "n_seeds": len(rr),
                 "model_seed": ";".join(str(r["model_seed"]) for r in rr), **LABELS, "unit": "partition",
                 "split": "partition seeds " + ";".join(str(r["partition_seed"]) for r in rr),
                 "n_partitions": len(rr), "partitions": ";".join(str(r["partition"]) for r in rr)}
            for k in mets:
                v = np.array([r[k] for r in rr])
                s[k + "_mean"] = float(v.mean())
                s[k + "_std"] = std1(v)
            for k in ("Overall_n", "Warm_n", "Cold_n"):
                s[k] = ";".join(str(r[k]) for r in rr)
            summ_rows.append(s)
    wcsv(a.out, "b1_partition_coldfirst_summary.csv", summ_rows)
    wcsv(a.out, "b1_sesscat_cathit_per_partition.csv", cat_rows)
    cs = []
    for ds in dict.fromkeys(r["dataset"] for r in cat_rows):
        for meth in ("SessCat", "CatPop (prior, recomputed)"):
            for tp in ("tie_aware_expected", "optimistic", "pessimistic"):
                for k in CAT_KS:
                    v = np.array([r["value"] for r in cat_rows if r["dataset"] == ds and r["method"] == meth and r["tie_policy"] == tp and r["K"] == k])
                    cs.append({"branch": "corrected", "unit": "partition", "dataset": ds, "method": meth, "quantity": "CatHit", "K": k,
                               "tie_policy": tp, "mean": float(v.mean()), "sample_std": std1(v), "n_partitions": len(v)})
    wcsv(a.out, "b1_sesscat_cathit_summary.csv", cs)
    wcsv(a.out, "b7_rwpc_prior_per_partition.csv", rw_rows)
    rs = []
    for ds in dict.fromkeys(r["dataset"] for r in rw_rows):
        rr = [r for r in rw_rows if r["dataset"] == ds]
        s = {"dataset": ds, "n_partitions": len(rr), "query_set": rr[0]["query_set"]}
        for k in rr[0]:
            if k.startswith(("RWPC_", "E2_", "E3_")):
                v = np.array([r[k] for r in rr], float)
                s[k + "_mean"] = float(v.mean())
                s[k + "_std"] = std1(v)
        for k in rr[0]:
            if k.startswith("check_"):
                s[k] = all(r[k] for r in rr)
        rs.append(s)
    wcsv(a.out, "b7_rwpc_prior_summary.csv", rs)
    # rows by dataset name, then partition: the order of the original b1_tie_sensitivity.py (dump manifest order)
    wcsv(a.out, "b1_tie_sensitivity.csv", sorted(tie_rows, key=lambda r: (r["dataset"], r["partition"])))
    # paired statistics (stats_secondary.csv style) and the decision of B1_coldfirst_rule.md: ten partitions only
    srows, dec = [], []
    if parts == list(PARTITIONS):
        for ds in datasets:
            for ctrl in CONTROLS + ("SessCat (reproduced)", "CatPop (reproduced)"):
                cv = {r["partition"]: r for r in rows if r["dataset"] == ds and r["method"] == ctrl}
                for metric in ("Cold_HR@20", "Overall_HR@20", "Cold_MRR@20"):
                    dd = [100.0 * (cp_vals[(ds, p)][metric] - cv[p][metric]) for p in parts]
                    st = tstats(dd)
                    comp = "CatPro-CL S-Cold (%s) − %s" % (lam_rho[ds], ctrl)
                    srows.append({"dataset": ds, "family": "secondary (descriptive, no test)" if ctrl not in CONTROLS
                                  else "B1 cold-first control (decision rule B1_coldfirst_rule.md)", "comparison": comp,
                                  "metric": metric.replace("Overall_", ""), "unit": "pp", **st, "partitions": " ".join(map(str, parts)),
                                  "per_partition": " ".join("%.6f" % x for x in dd), "numpy_version": np.__version__})
                    if ctrl not in CONTROLS and metric == "Cold_HR@20":
                        key = (ds, "CatPro-CL S-Cold (%s) − %s" % (lam_rho[ds], ctrl.replace(" (reproduced)", "")))
                        o = sec.get(key)
                        ok = o is not None and abs(float(o["mean"]) - st["mean"]) < 1e-9 and abs(float(o["ci95_lo"]) - st["ci95_lo"]) < 1e-9 \
                            and int(o["k_higher"]) == st["k_higher"]
                        checks.setdefault("stats_secondary_reproduction", []).append(
                            {"dataset": ds, "comparison": key[1], "mean": [o and float(o["mean"]), st["mean"]], "pass": bool(ok)})
                        if not ok:
                            fail("%s: %s does not reproduce stats_secondary.csv" % (ds, key[1]))
                    if ctrl in CONTROLS and metric == "Cold_HR@20":
                        holds = st["ci95_lo"] > 0 and st["k_higher"] >= 9
                        dec.append({"dataset": ds, "control": ctrl, "mean_diff_pp": st["mean"], "ci95_lo": st["ci95_lo"], "ci95_hi": st["ci95_hi"],
                                    "k_higher_of_10": st["k_higher"], "ci_above_0": st["ci95_lo"] > 0, "k_ge_9": st["k_higher"] >= 9,
                                    "both_conditions": holds, "outcome": "outperforms" if holds else "does not outperform",
                                    "rule_dataset": ds in RULE_DS})
        wcsv(a.out, "b1_coldfirst_stats.csv", srows)
        for ctrl in CONTROLS:
            dd = [r for r in dec if r["control"] == ctrl and r["rule_dataset"]]
            verdict = ("outperforms" if all(r["both_conditions"] for r in dd) else "does not outperform") \
                if {r["dataset"] for r in dd} == set(RULE_DS) else "n/a (RetailRocket and Diginetica not both run)"
            for r in dec:
                if r["control"] == ctrl:
                    r["rule_verdict_RR_and_Digi"] = verdict
        wcsv(a.out, "b1_decision.csv", dec)
    else:
        print("paired statistics and decision skipped: they need partitions 1-10", flush=True)
    # readable tables: Table 6 (cold-first rows) and Table 5 (SessCat CategoryHit)
    pct = lambda v: "%.2f ± %.2f" % (100 * np.mean(v), 100 * std1(v))
    lines = ["# Cold-first controls (Table 6) and SessCat CategoryHit (Table 5)", "",
             "Rebuilt by `revision/g3/review_2026-11-29/scripts/coldfirst_controls.py` from the partition files under `%s`. "
             "Values in %%, mean ± sample SD over partitions %s." % (data_root, ",".join(map(str, parts))), "",
             "| Dataset | Method | Cold HR@20 | Overall HR@20 | Cold MRR@20 | Δ Cold HR@20 = CatPro-CL − control (pp) [95% CI] "
             "| k/10 (CatPro-CL higher) |",
             "|---|---|---|---|---|---|---|"]
    st_idx = {(r["dataset"], r["comparison"].split(" − ")[1], r["metric"]): r for r in srows}
    for ds in datasets:
        for meth in ("CatPro-CL (scold)",) + CONTROLS:
            rr = [r for r in rows if r["dataset"] == ds and r["method"] == meth]
            dcol, kcol = "", ""
            s = st_idx.get((ds, meth, "Cold_HR@20"))
            if s:
                dcol = "%+.2f [%.2f, %.2f]" % (s["mean"], s["ci95_lo"], s["ci95_hi"])
                kcol = "%d/10" % s["k_higher"]
            lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (ds, meth, pct([r["Cold_HR@20"] for r in rr]),
                         pct([r["Overall_HR@20"] for r in rr]), pct([r["Cold_MRR@20"] for r in rr]), dcol, kcol))
    lines += ["", "SessCat CategoryHit@K on cold queries (tie-aware expected; CatPop prior for reference):", "",
              "| Dataset | Method | CatHit@1 | CatHit@5 | CatHit@20 |", "|---|---|---|---|---|"]
    for ds in datasets:
        for meth in ("SessCat", "CatPop (prior, recomputed)"):
            vals = [pct([r["value"] for r in cat_rows if r["dataset"] == ds and r["method"] == meth and r["K"] == k
                         and r["tie_policy"] == "tie_aware_expected"]) for k in (1, 5, 20)]
            lines.append("| %s | %s | %s |" % (ds, meth, " | ".join(vals)))
    with open(os.path.join(a.out, "coldfirst_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    checks["run_seconds"] = round(time.time() - t0, 1)
    checks["all_checks_pass"] = not checks["failures"]
    with open(os.path.join(a.out, "coldfirst_checks.json"), "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=1, default=str, ensure_ascii=False)
    print("\n".join(lines))
    print("\nmax |diff| vs partition_e3_per_seed.csv: %g | checks: %s | %.0f s"
          % (max_rep, "all pass" if not checks["failures"] else "%d FAILED" % len(checks["failures"]), time.time() - t0))
    return 0 if not checks["failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
