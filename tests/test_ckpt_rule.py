"""Unit tests for evaluation/ckpt_rule.py (common checkpoint rule, protocol.md §1.1.1) and the
P1-Q4 provisional default (bounds locked for the three protocol cases).

Hand-computed fixture: n_items = 6, cold = {5, 6}; item2cat 1,2,5 -> cat 1; 3,4,6 -> cat 2.
Three queries, targets [1, 3, 5]; S = item scores (column = item id, column 0 = padding), C =
per-category cold scores (cats 0..2) that full_eval broadcasts onto the cold columns 5, 6.

  S row (cols 0..6)                      C (cats 0..2)    target
  q0  [0, .5, .9, .5, .1, .0, .0]        [0, .95, .95]    1 (warm)
  q1  [0, .2, .2, .7, .7, .3, .3]        [0, .70, .10]    3 (warm)
  q2  [0, .8, .1, .1, .1, .0, .0]        [0, .60, .60]    5 (cold, cat 1)

Selection pass (warm targets q0, q1; candidates 1..4):
  q0: g = 1 (item 2), e = 1 (item 3)  -> HR@1 = 0,   HR@2 = 1/2, MRR@2 = (1/2)/2 = 1/4
  q1: g = 0,          e = 1 (item 4)  -> HR@1 = 1/2, HR@2 = 1,   MRR@2 = (1 + 1/2)/2 = 3/4
  means: HR@1 = 1/4, HR@2 = 3/4, MRR@2 = 1/2; n = 2, excluded cold target = 1, candidates = 4
Full catalogue after broadcast (cols 5, 6 := C[:, 1], C[:, 2]; column 0 never a candidate):
  q0: s_t = .5 -> g = 3 (2, 5, 6), e = 1 (3)  -> HR@2 = 0
  q1: s_t = .7 -> g = 0, e = 2 (4, 5)         -> HR@2 = 2/3, HR@1 = 1/3
  q2: s_t = .6 -> g = 1 (1), e = 1 (6)        -> HR@2 = 1/2
  Overall HR@2 = 7/18, Cold HR@2 = 1/2, Warm HR@2 = 1/3
  optimistic HR@2 (rank g+1 = 4, 1, 2) = 2/3; pessimistic (rank g+e+1 = 5, 3, 3) = 0
Without broadcast (C = None), q1 sees col 5 = .3, so e = 1 and HR@2 = 1.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation import ckpt_rule as CR  # noqa: E402
from evaluation import tieaware as ta  # noqa: E402

N_ITEMS = 6
COLD = {5, 6}
ITEM2CAT = {1: 1, 2: 1, 3: 2, 4: 2, 5: 1, 6: 2}
S = torch.tensor([[0, .5, .9, .5, .1, .0, .0],
                  [0, .2, .2, .7, .7, .3, .3],
                  [0, .8, .1, .1, .1, .0, .0]], dtype=torch.float32)
C = torch.tensor([[0, .95, .95], [0, .70, .10], [0, .60, .60]], dtype=torch.float32)
T = torch.tensor([1, 3, 5])


def _loader(batch_rows=((0, 1), (2,))):
    """Two batches (q0, q1) and (q2); each carries the row indices so score_fn can look them up."""
    return [{"targets": T[list(r)], "rows": torch.tensor(r)} for r in batch_rows]


def _score_fn(batch):
    return S[batch["rows"]].clone()


def _scorer(batch):
    return S[batch["rows"]].clone(), C[batch["rows"]].clone()


def test_selection_columns():
    cols, pos = CR.selection_columns(N_ITEMS, COLD)
    assert cols.tolist() == [1, 2, 3, 4]
    assert pos.tolist() == [-1, 0, 1, 2, 3, -1, -1]
    assert CR.cold_mask(N_ITEMS, COLD).tolist() == [False] * 5 + [True, True]


def test_selection_metrics_hand_values():
    m = CR.selection_metrics(_score_fn, _loader(), N_ITEMS, COLD, ks=(1, 2))
    assert m["HR@1"] == 0.25 and m["HR@2"] == 0.75 and m["MRR@2"] == 0.5
    assert (m["n"], m["n_val_total"], m["n_val_cold_target_excluded"], m["n_candidates"]) == (2, 3, 1, 4)
    # a cold item scoring above the target cannot change the selection value
    def boosted(batch):
        s = _score_fn(batch); s[:, 5:] = 99.0; return s
    assert CR.selection_metrics(boosted, _loader(), N_ITEMS, COLD, ks=(1, 2)) == m
    # batch boundaries do not matter
    assert CR.selection_metrics(_score_fn, _loader(((0,), (1,), (2,))), N_ITEMS, COLD, ks=(1, 2)) == m


def test_selector_strict_improvement_and_patience():
    sel = CR.Selector(patience=5)
    vals = [0.1, 0.3, 0.3, 0.2, 0.25, 0.3, 0.29, 0.1]
    trace = [sel.step(v, e) for e, v in enumerate(vals, start=1)]
    assert [t[0] for t in trace[:7]] == [True, True, False, False, False, False, False]
    assert trace[6] == (False, True)               # 5th non-improvement at epoch 7 -> stop
    assert sel.best == 0.3 and sel.best_epoch == 2  # equal value at epoch 6 keeps epoch 2
    s2 = CR.Selector(patience=5)
    assert s2.step(0.0, 1) == (True, False)          # first epoch always becomes the best
    assert s2.step(float("nan"), 2) == (False, False)
    try:
        CR.Selector(0)
        raise AssertionError("patience 0 accepted")
    except ValueError:
        pass


def test_full_eval_broadcast_hand_values():
    flat, arr = CR.full_eval(_scorer, _loader(), N_ITEMS, COLD, ITEM2CAT, ks=(1, 2))
    assert arr["g"].tolist() == [3, 0, 1] and arr["e"].tolist() == [1, 2, 1]
    assert arr["is_cold"].tolist() == [False, False, True] and arr["target"].tolist() == [1, 3, 5]
    assert math.isclose(flat["HR@2"], 7 / 18, rel_tol=0, abs_tol=1e-15)
    assert math.isclose(flat["HR@1"], 1 / 9, rel_tol=0, abs_tol=1e-15)
    assert flat["Cold_HR@2"] == 0.5 and math.isclose(flat["Warm_HR@2"], 1 / 3, abs_tol=1e-15)
    assert math.isclose(flat["HR@2_optimistic"], 2 / 3, abs_tol=1e-15) and flat["HR@2_pessimistic"] == 0.0
    assert (flat["n_overall"], flat["n_cold"], flat["n_warm"]) == (3, 1, 2)
    assert flat["n_candidates"] == 6 and flat["n_cold_broadcast_columns"] == 2
    assert flat["evaluator_version"] == "tieaware@1.0" and flat["sigma"] == 0.0
    assert not any(k.lower().startswith("test") for k in flat)
    # no broadcast: q1 no longer ties with the cold column 5
    flat2, arr2 = CR.full_eval(lambda b: (_score_fn(b), None), _loader(), N_ITEMS, COLD, ITEM2CAT, ks=(1, 2))
    assert arr2["e"].tolist()[1] == 1 and flat2["n_cold_broadcast_columns"] == 0


def test_broadcast_ties_bit_exact_on_matmul():
    """Two cold items of one category get the same column even when matmul rows would differ."""
    torch.manual_seed(0)
    z = torch.randn(64, 16)
    P = torch.randn(3, 16)
    W = torch.randn(N_ITEMS + 1, 16)
    W[5] = P[1]; W[6] = P[1]
    item2cat = {**ITEM2CAT, 6: 1}
    def scorer(b):
        return z @ W.T, z @ P.T
    loader = [{"targets": torch.full((64,), 5)}]
    flat, arr = CR.full_eval(scorer, loader, N_ITEMS, COLD, item2cat, ks=(20,))
    assert (arr["e"] >= 1).all()                   # item 6 always ties with target 5


def test_rule_id_and_rules():
    assert CR.RULES == ("legacy", "corrected")
    rid = CR.corrected_rule_id(5)
    assert rid.startswith("corrected:tieaware@1.0:expected_HR@20") and rid.endswith("patience5")


def test_protocol_cases_bounds_locked():
    """P1-Q4 provisional default: optimistic / pessimistic values of the three cases (K = 20)."""
    g, e = np.array([3, 20, 19]), np.array([5, 4, 3])
    opt = ta.bound_metrics(g, e, "optimistic", ks=(20,))
    pes = ta.bound_metrics(g, e, "pessimistic", ks=(20,))
    r6 = lambda a: [round(float(x), 6) for x in a]
    assert r6(opt["HR@20"]) == [1.0, 0.0, 1.0]
    assert r6(opt["MRR@20"]) == [0.25, 0.0, 0.05]
    assert r6(opt["NDCG@20"]) == [0.430677, 0.0, 0.22767]
    assert r6(pes["HR@20"]) == [1.0, 0.0, 0.0]
    assert r6(pes["MRR@20"]) == [0.111111, 0.0, 0.0]
    assert r6(pes["NDCG@20"]) == [0.30103, 0.0, 0.0]
