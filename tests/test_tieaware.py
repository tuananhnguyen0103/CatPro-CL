"""Tests for evaluation/tieaware.py (plan v4 step 1.2; protocol.md part 1 section 1.3.6).

Copied unchanged from revision/g1/WP1.2_eval/test_tieaware.py (G2 prep, 2026-10-30); only the
import of the module under test changed (evaluation.tieaware instead of a sibling file).

Run:  python tools/run_tests.py tests/test_tieaware.py   (stdlib runner, no pytest in ai310)
      python -m pytest tests/test_tieaware.py           (if pytest is available)
      python tests/test_tieaware.py                     (plain runner)
All tests run on CPU; no GPU is used.
"""
import math
import os
import sys
import traceback
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from evaluation import tieaware as ta  # noqa: E402

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _brute(g, e, k):
    """Average over every rank in g+1..g+e+1 (exact enumeration)."""
    rs = range(g + 1, g + e + 2)
    hr = sum(1.0 for r in rs if r <= k) / (e + 1)
    mrr = sum(1.0 / r for r in rs if r <= k) / (e + 1)
    ndcg = sum(1.0 / math.log2(r + 1) for r in rs if r <= k) / (e + 1)
    return hr, mrr, ndcg


def _one(g, e, k=20):
    m = ta.expected_metrics([g], [e], ks=(k,))
    return m["HR@%d" % k][0], m["MRR@%d" % k][0], m["NDCG@%d" % k][0]


# ---- 1-3: the three protocol cases at K = 20 (to 6 decimals) -------------------------
def test_protocol_case_inside_top20():
    hr, mrr, ndcg = _one(3, 5)
    assert round(hr, 6) == 1.0
    assert round(mrr, 6) == 0.165939, mrr
    assert round(ndcg, 6) == 0.353927, ndcg


def test_protocol_case_starts_after_20():
    hr, mrr, ndcg = _one(20, 4)
    assert (hr, mrr, ndcg) == (0.0, 0.0, 0.0)


def test_protocol_case_straddles_20():
    hr, mrr, ndcg = _one(19, 3)
    assert round(hr, 6) == 0.25
    assert round(mrr, 6) == 0.0125, mrr
    assert round(ndcg, 6) == 0.056918, ndcg


# ---- 4: e = 0 reduces to standard metrics ---------------------------------------------
def test_e0_reduces_to_standard():
    g = np.arange(0, 60)
    exp = ta.expected_metrics(g, np.zeros_like(g), ks=(1, 5, 10, 20))
    std = ta.rank_metrics(g + 1, ks=(1, 5, 10, 20))
    for key in exp:
        assert np.array_equal(exp[key], std[key]), key
    # and against the legacy formula of evaluation/evaluator.py (hit, 1/r, 1/log2(r+1))
    for r in (1, 2, 7, 20, 21):
        hr, mrr, ndcg = _one(r - 1, 0)
        assert hr == (1.0 if r <= 20 else 0.0)
        assert mrr == ((1.0 / r) if r <= 20 else 0.0)
        assert ndcg == ((1.0 / np.log2(r + 1)) if r <= 20 else 0.0)


# ---- 5: closed form == exact enumeration on a grid ------------------------------------
def test_closed_form_matches_enumeration():
    for k in (1, 5, 10, 20):
        for g in range(0, 30):
            for e in range(0, 30):
                got = _one(g, e, k)
                ref = _brute(g, e, k)
                for a, b in zip(got, ref):
                    assert abs(a - b) <= 1e-12, (g, e, k, a, b)


# ---- 6: Monte-Carlo random tie-break, 200k draws, within 3 sigma ----------------------
def test_monte_carlo_random_tiebreak():
    rng = np.random.default_rng(20261027)
    n = 200_000
    for g, e in [(3, 5), (19, 3), (20, 4), (10, 25), (0, 40), (15, 9)]:
        rank = g + 1 + rng.integers(0, e + 1, size=n)        # uniform on g+1..g+e+1
        sim = ta.rank_metrics(rank, ks=(20,))
        exp = ta.expected_metrics([g], [e], ks=(20,))
        for key in ("HR@20", "MRR@20", "NDCG@20"):
            mu, sd = sim[key].mean(), sim[key].std(ddof=1)
            se = sd / math.sqrt(n)
            assert abs(mu - exp[key][0]) <= 3 * se + 1e-12, (g, e, key, mu, exp[key][0], se)


# ---- 7: optimistic >= expected >= pessimistic ----------------------------------------
def test_bounds_order():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 50, 5000)
    e = rng.integers(0, 50, 5000)
    ex = ta.expected_metrics(g, e, ks=(5, 20))
    op = ta.bound_metrics(g, e, "optimistic", ks=(5, 20))
    pe = ta.bound_metrics(g, e, "pessimistic", ks=(5, 20))
    for key in ex:
        assert np.all(op[key] >= ex[key] - 1e-15), key
        assert np.all(ex[key] >= pe[key] - 1e-15), key
    eq0 = e == 0
    for key in ex:   # no tie -> all three coincide
        assert np.array_equal(op[key][eq0], pe[key][eq0])
        assert np.allclose(ex[key][eq0], op[key][eq0], rtol=0, atol=1e-15)


# ---- 8: counts_from_scores on hand-built tensors, bit-exact ties ----------------------
def _check_counts(backend):
    S = [[-np.inf, 0.5, 0.9, 0.5, 0.1, 0.5],      # target 1 (0.5): > {2}; tie {3,5}
         [-np.inf, 0.2, 0.2, 0.2, 0.2, 0.2],      # target 4: all tied (4 others)
         [-np.inf, 0.3, 0.1, 0.0, -0.0, 0.7]]     # target 3 (0.0): tie with -0.0 col 4
    T = [1, 4, 3]
    if backend == "torch":
        s = torch.tensor(S, dtype=torch.float32)
        t = torch.tensor(T)
    else:
        s = np.asarray(S, dtype=np.float32)
        t = np.asarray(T)
    g, e, el = ta.counts_from_scores(s, t, ignore_index=0, return_e_lower=True)
    g, e, el = [np.asarray(x.cpu() if hasattr(x, "cpu") else x).tolist() for x in (g, e, el)]
    assert g == [1, 0, 3], g
    assert e == [2, 4, 1], e
    assert el == [0, 3, 0], el
    # without ignore_index the -inf padding is a (losing) candidate: g, e unchanged here
    g2, e2 = ta.counts_from_scores(s, t)
    g2 = np.asarray(g2.cpu() if hasattr(g2, "cpu") else g2).tolist()
    assert g2 == [1, 0, 3]


def test_counts_from_scores_numpy():
    _check_counts("numpy")


def test_counts_from_scores_torch():
    if torch is None:
        return
    _check_counts("torch")
    # Category broadcast gives bit-identical scores for items of one category.
    gen = torch.Generator().manual_seed(0)
    h = torch.randn(64, 16, generator=gen)                 # session reprs
    proto = torch.randn(5, 16, generator=gen)               # category prototypes
    warm = torch.randn(30, 16, generator=gen)
    cat_of_cold = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 4])   # 11 cold items
    cat_scores = h @ proto.T                                 # computed once per category
    scores = torch.cat([torch.full((64, 1), float("-inf")), h @ warm.T,
                        cat_scores[:, cat_of_cold]], dim=1)  # broadcast to items
    first_cold = 31
    tgt = first_cold + torch.arange(64) % 11
    g, e = ta.counts_from_scores(scores, tgt, ignore_index=0, chunk_size=7)
    size = torch.bincount(cat_of_cold)
    exp_e = size[cat_of_cold[tgt - first_cold]] - 1
    assert torch.equal(e, exp_e), (e, exp_e)
    # g against an independent loop
    for b in range(64):
        st = scores[b, tgt[b]].item()
        assert int(g[b]) == int((scores[b, 1:] > st).sum())
    # numpy path gives the same counts
    gn, en = ta.counts_from_scores(scores.numpy(), tgt.numpy(), ignore_index=0)
    assert np.array_equal(gn, g.numpy()) and np.array_equal(en, e.numpy())


# ---- 9: tiny dataset, 12 items, 3 categories, hand-computed ---------------------------
TINY_CAT = {i: ("A" if i <= 4 else "B" if i <= 8 else "C") for i in range(1, 13)}
TINY_COLD = {3, 4, 8, 11, 12}


def _tiny_scores():
    """Columns 0..12 (0 = padding, -inf). Cold items get their category score broadcast."""
    queries = [  # (target, category scores, warm item scores)
        (3, {"A": 0.75, "B": 0.5, "C": 0.25},
         {1: 1.0, 2: 0.625, 5: 0.875, 6: 0.125, 7: 0.75, 9: 0.0625, 10: 0.5}),
        (11, {"A": 0.25, "B": 0.75, "C": 0.375},
         {1: 0.875, 2: 0.625, 5: 0.125, 6: 0.0, 7: 0.3125, 9: 0.375, 10: 0.375}),
        (6, {"A": 0.25, "B": 0.5, "C": 0.125},
         {1: 0.375, 2: 0.0625, 5: 0.75, 6: 0.625, 7: 0.4375, 9: 0.1875, 10: 0.03125}),
        (8, {"A": 0.5, "B": 0.0625, "C": 0.25},
         {1: 0.75, 2: 0.625, 5: 0.0625, 6: 0.375, 7: 0.125, 9: 0.875, 10: 0.3125}),
    ]
    S = np.full((len(queries), 13), -np.inf)
    T = []
    for q, (t, cs, ws) in enumerate(queries):
        for i in range(1, 13):
            S[q, i] = cs[TINY_CAT[i]] if i in TINY_COLD else ws[i]
        T.append(t)
    return S, np.asarray(T)


def test_tiny_dataset_hand_computed():
    """Tiny catalogue: items 1..12; A = {1,2,3,4}, B = {5,6,7,8}, C = {9,10,11,12};
    cold = {3,4,8,11,12} (score = category score, broadcast). K = 5.

    q1 target 3 (cold, A=0.75). Higher: 1 (1.0), 5 (0.875) -> g=2. Ties: 4 (cold A), 7 (warm
       0.75) -> e=2. Rank uniform on {3,4,5}. HR@5 = 1. MRR@5 = (1/3+1/4+1/5)/3 = 47/180.
       Optimistic rank 3, pessimistic rank 5, both hits.
    q2 target 11 (cold, C=0.375). Higher: 1 (0.875), 2 (0.625), 8 (B=0.75) -> g=3. Ties: 12
       (cold C), 9, 10 (warm 0.375) -> e=3. Rank uniform on {4,5,6,7}. HR@5 = 2/4 = 1/2.
       MRR@5 = (1/4+1/5)/4 = 9/80. Optimistic rank 4 (hit), pessimistic rank 7 (miss).
    q3 target 6 (warm, 0.625). Higher: 5 (0.75) -> g=1, e=0. Rank 2. HR@5 = 1, MRR@5 = 1/2.
    q4 target 8 (cold, B=0.0625). Higher: 1,2,3,4,6,7,9,10,11,12 -> g=10; tie 5 -> e=1.
       Ranks {11,12}: HR@5 = 0, MRR@5 = 0.
    Overall (4 queries): HR@5 = (1+1/2+1+0)/4 = 5/8 = 0.625;
       MRR@5 = (47/180 + 9/80 + 1/2 + 0)/4 = (629/720)/4 = 629/2880 = 0.218402777...
    Cold (q1,q2,q4): HR@5 = 1.5/3 = 1/2; MRR@5 = (269/720)/3 = 269/2160 = 0.124537037...
    Warm (q3): HR@5 = 1, MRR@5 = 1/2.
    Optimistic Overall HR@5 = 3/4; pessimistic Overall HR@5 = 2/4.
    """
    S, T = _tiny_scores()
    g, e = ta.counts_from_scores(S, T, ignore_index=0)
    assert g.tolist() == [2, 3, 1, 10] and e.tolist() == [2, 3, 0, 1], (g, e)
    is_cold = np.array([t in TINY_COLD for t in T])
    ex = ta.expected_metrics(g, e, ks=(5,))
    sm = ta.summarize_splits(ex, is_cold)
    tol = 1e-15
    assert abs(sm["Overall"]["HR@5"] - 0.625) <= tol
    assert abs(sm["Overall"]["MRR@5"] - float(Fraction(629, 2880))) <= tol
    assert abs(sm["Cold"]["HR@5"] - 0.5) <= tol
    assert abs(sm["Cold"]["MRR@5"] - float(Fraction(269, 2160))) <= tol
    assert sm["Warm"]["HR@5"] == 1.0 and sm["Warm"]["MRR@5"] == 0.5
    assert sm["Overall"]["n"] == 4 and sm["Cold"]["n"] == 3 and sm["Warm"]["n"] == 1
    assert abs(ex["MRR@5"][0] - 47 / 180) <= tol and abs(ex["MRR@5"][1] - 9 / 80) <= tol
    op = ta.summarize(ta.bound_metrics(g, e, "optimistic", ks=(5,)))
    pe = ta.summarize(ta.bound_metrics(g, e, "pessimistic", ks=(5,)))
    assert op["HR@5"] == 0.75 and pe["HR@5"] == 0.5


# ---- 10: K boundary cases --------------------------------------------------------------
def test_k_boundaries():
    K = 20
    assert _one(K - 1, 0)[0] == 1.0          # rank exactly K -> hit
    assert _one(K, 0) == (0.0, 0.0, 0.0)     # rank K+1 -> miss
    hr, mrr, _ = _one(0, K - 1)              # tie block exactly fills 1..K
    assert hr == 1.0 and abs(mrr - sum(1 / r for r in range(1, K + 1)) / K) < 1e-15
    hr, mrr, _ = _one(0, K)                  # block 1..K+1
    assert abs(hr - K / (K + 1)) < 1e-15
    assert abs(mrr - sum(1 / r for r in range(1, K + 1)) / (K + 1)) < 1e-15
    hr, mrr, ndcg = _one(K - 1, 10)          # only rank K inside
    assert abs(hr - 1 / 11) < 1e-15 and abs(mrr - 1 / (11 * K)) < 1e-15
    assert abs(ndcg - 1 / (11 * math.log2(K + 1))) < 1e-15
    assert _one(10 ** 6, 10 ** 6) == (0.0, 0.0, 0.0)   # huge g, e
    hr, _, _ = _one(0, 10 ** 6)
    assert abs(hr - K / (10 ** 6 + 1)) < 1e-18
    for k in (1,):
        assert _one(0, 0, k) == (1.0, 1.0, 1.0) and _one(1, 0, k) == (0.0, 0.0, 0.0)
    try:
        ta.expected_metrics([-1], [0])
        raise AssertionError("negative g accepted")
    except ValueError:
        pass


def test_version_and_policies():
    assert ta.EVALUATOR_VERSION == "tieaware@1.0"
    g, e, el = np.array([3, 19]), np.array([5, 3]), np.array([2, 0])
    io = ta.policy_metrics("index_order", g, e, ks=(20,), e_lower=el)
    assert io["HR@20"].tolist() == [1.0, 1.0] and io["MRR@20"][0] == 1 / 6


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items(), key=lambda x: x[0]) if n.startswith("test_")]
    order = [n for n in globals() if n.startswith("test_")]
    tests = [(n, globals()[n]) for n in order]
    failed = 0
    for n, f in tests:
        try:
            f()
            print("PASS", n)
        except Exception:
            failed += 1
            print("FAIL", n)
            traceback.print_exc()
    print("%d passed, %d failed (evaluator=%s, numpy %s, torch %s)" % (
        len(tests) - failed, failed, ta.EVALUATOR_VERSION, np.__version__,
        torch.__version__ if torch is not None else "n/a"))
    sys.exit(1 if failed else 0)
