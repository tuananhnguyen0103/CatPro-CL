"""Tie-aware ranking metrics (plan v4 step 1.2, protocol.md part 1 section 1.3).

Copied byte-for-byte (apart from this paragraph) from revision/g1/WP1.2_eval/tieaware.py
(sha256 prefix c118ef59d3cab23b) at G2 prep, 2026-10-30. EVALUATOR_VERSION is unchanged.

For a query with target t and score s_t over the candidate catalogue:
    g = #candidates with score >  s_t
    e = #candidates other than t with score == s_t   (exact float equality)
Under uniformly random tie-breaking the rank of t is uniform on {g+1, ..., g+e+1}
(McSherry and Najork, ECIR 2008). Closed forms, K = cut-off:
    E[HR@K]   = min(1, max(0, (K - g) / (e + 1)))
    E[MRR@K]  = 1/(e+1) * sum_{r=g+1}^{min(g+e+1, K)} 1/r
    E[NDCG@K] = 1/(e+1) * sum_{r=g+1}^{min(g+e+1, K)} 1/log2(r+1)
Empty sum (g+1 > K) is 0. Optimistic bound = metric at rank g+1, pessimistic
bound = metric at rank g+e+1. Index order (P1-Q3 draft) = rank g+1+e_lower, where
e_lower = #tied candidates with a smaller column (item id) than t.

Pure numpy; torch is optional and only used by counts_from_scores when given tensors.
All results are float64; nothing is rounded.
"""
from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

try:  # optional
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None

EVALUATOR_VERSION = "tieaware@1.0"
TIE_POLICIES = ("tie_aware_expected", "optimistic", "pessimistic", "index_order", "noise_sigma")
METRICS = ("HR", "MRR", "NDCG")


def _as_int64(x) -> np.ndarray:
    if torch is not None and torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    if a.dtype.kind == "f":
        if not np.all(np.isfinite(a)) or not np.all(a == np.floor(a)):
            raise ValueError("counts must be finite integers")
    a = a.astype(np.int64)
    if (a < 0).any():
        raise ValueError("counts g, e must be >= 0")
    return a


def _check_ks(ks) -> Tuple[int, ...]:
    ks = tuple(int(k) for k in (ks if isinstance(ks, Iterable) else (ks,)))
    if not ks or min(ks) < 1:
        raise ValueError("ks must be positive integers")
    return ks


def expected_metrics(g, e, ks: Sequence[int] = (10, 20)) -> Dict[str, np.ndarray]:
    """Expected HR@K, MRR@K, NDCG@K per query (rank uniform on g+1..g+e+1).

    Returns {"HR@K": arr, "MRR@K": arr, "NDCG@K": arr} for every K, float64 arrays with the
    broadcast shape of g and e. Closed form, vectorised over queries (loop over at most K offsets)."""
    ks = _check_ks(ks)
    g, e = np.broadcast_arrays(_as_int64(g), _as_int64(e))
    n = (e + 1).astype(np.float64)
    gf = g.astype(np.float64)
    out: Dict[str, np.ndarray] = {}
    for k in ks:
        hr = np.clip((k - g) / n, 0.0, 1.0)
        # Direct sum over the at most K in-cut ranks r = g+1+j, j = 0..min(e, K-1), in
        # ascending order (no cumulative-sum differences, so e = 0 is bit-identical to 1/r).
        s_rr = np.zeros(g.shape, np.float64)
        s_dcg = np.zeros(g.shape, np.float64)
        for j in range(k):
            r = gf + 1.0 + j
            inc = (j <= e) & (r <= k)
            if not inc.any():
                continue
            s_rr += np.where(inc, 1.0 / r, 0.0)
            s_dcg += np.where(inc, 1.0 / np.log2(r + 1.0), 0.0)
        out["HR@%d" % k] = hr.astype(np.float64)
        out["MRR@%d" % k] = s_rr / n
        out["NDCG@%d" % k] = s_dcg / n
    return out


def rank_metrics(rank, ks: Sequence[int] = (10, 20)) -> Dict[str, np.ndarray]:
    """Metrics for a fixed 1-based rank r: HR = 1[r<=K], MRR = 1[r<=K]/r, NDCG = 1[r<=K]/log2(r+1)."""
    ks = _check_ks(ks)
    r = _as_int64(rank)
    if (r < 1).any():
        raise ValueError("ranks must be >= 1")
    rf = r.astype(np.float64)
    out: Dict[str, np.ndarray] = {}
    for k in ks:
        hit = r <= k
        out["HR@%d" % k] = hit.astype(np.float64)
        out["MRR@%d" % k] = np.where(hit, 1.0 / rf, 0.0)
        out["NDCG@%d" % k] = np.where(hit, 1.0 / np.log2(rf + 1.0), 0.0)
    return out


def bound_metrics(g, e, which: str, ks: Sequence[int] = (10, 20)) -> Dict[str, np.ndarray]:
    """Optimistic (rank g+1) or pessimistic (rank g+e+1) bound under tied scores."""
    g, e = np.broadcast_arrays(_as_int64(g), _as_int64(e))
    if which == "optimistic":
        return rank_metrics(g + 1, ks)
    if which == "pessimistic":
        return rank_metrics(g + e + 1, ks)
    raise ValueError("which must be 'optimistic' or 'pessimistic'")


def index_order_metrics(g, e_lower, ks: Sequence[int] = (10, 20)) -> Dict[str, np.ndarray]:
    """Index-order policy (protocol P1-Q3 draft): rank = g + 1 + e_lower."""
    g, el = np.broadcast_arrays(_as_int64(g), _as_int64(e_lower))
    return rank_metrics(g + 1 + el, ks)


def policy_metrics(policy: str, g, e, ks: Sequence[int] = (10, 20), e_lower=None):
    if policy == "tie_aware_expected":
        return expected_metrics(g, e, ks)
    if policy in ("optimistic", "pessimistic"):
        return bound_metrics(g, e, policy, ks)
    if policy == "index_order":
        if e_lower is None:
            raise ValueError("index_order needs e_lower")
        return index_order_metrics(g, e_lower, ks)
    raise ValueError("unknown policy %r (noise_sigma is computed from perturbed scores)" % policy)


def counts_from_scores(scores, target, ignore_index: Optional[int] = None,
                       return_e_lower: bool = False, chunk_size: int = 4096):
    """Exact (g, e[, e_lower]) for each row.

    scores : [B, C] float (torch tensor on CPU/GPU, or numpy array)
    target : [B] int column index of the target in `scores`
    ignore_index : column that is never a candidate (legacy padding 0); excluded from counts.
    g = #{c != ignore : scores[b,c] > s_t};  e = #{c != t, c != ignore : scores[b,c] == s_t}
    e_lower = #{tied c < t}.  Equality is exact (bit-level for finite floats; +0.0 == -0.0).
    Returns int64 arrays of the input kind (torch on the same device, or numpy).
    """
    is_torch = torch is not None and torch.is_tensor(scores)
    if not is_torch:
        scores = np.asarray(scores)
        target = np.asarray(target, dtype=np.int64)
    elif not torch.is_tensor(target):
        target = torch.as_tensor(np.asarray(target), dtype=torch.long, device=scores.device)
    else:
        target = target.to(device=scores.device, dtype=torch.long)
    if scores.ndim != 2 or target.ndim != 1 or target.shape[0] != scores.shape[0]:
        raise ValueError("scores must be [B, C] and target [B]")
    B, C = scores.shape
    if B and (int(target.min()) < 0 or int(target.max()) >= C):
        raise ValueError("target index out of range")
    if ignore_index is not None and B and bool((target == ignore_index).any()):
        raise ValueError("a target equals ignore_index")
    gs, es, els = [], [], []
    for s in range(0, B, chunk_size):
        sc, tg = scores[s:s + chunk_size], target[s:s + chunk_size]
        if is_torch:
            if bool(torch.isnan(sc).any()):
                raise ValueError("NaN in scores")
            st = sc.gather(1, tg[:, None])
            gt, eq = sc > st, sc == st
            if ignore_index is not None:
                gt[:, ignore_index] = False
                eq[:, ignore_index] = False
            g = gt.sum(1)
            e = eq.sum(1) - 1                     # remove the target itself
            gs.append(g); es.append(e)
            if return_e_lower:
                col = torch.arange(C, device=sc.device)[None, :]
                els.append((eq & (col < tg[:, None])).sum(1))
        else:
            if np.isnan(sc).any():
                raise ValueError("NaN in scores")
            st = np.take_along_axis(sc, tg[:, None], 1)
            gt, eq = sc > st, sc == st
            if ignore_index is not None:
                gt[:, ignore_index] = False
                eq[:, ignore_index] = False
            gs.append(gt.sum(1).astype(np.int64)); es.append(eq.sum(1).astype(np.int64) - 1)
            if return_e_lower:
                col = np.arange(C)[None, :]
                els.append((eq & (col < tg[:, None])).sum(1).astype(np.int64))
    cat = (lambda xs: torch.cat(xs).long()) if is_torch else \
          (lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64))
    if is_torch and not gs:
        z = torch.zeros(0, dtype=torch.long, device=scores.device)
        return (z, z, z) if return_e_lower else (z, z)
    out = (cat(gs), cat(es))
    return out + (cat(els),) if return_e_lower else out


def summarize(arrays: Mapping[str, np.ndarray], mask=None) -> Dict[str, float]:
    """Mean of each per-query array over `mask` (bool, None = all) + 'n'. Empty -> NaN."""
    out: Dict[str, float] = {}
    n = None
    for name, a in arrays.items():
        a = np.asarray(a, dtype=np.float64)
        m = np.ones(a.shape, bool) if mask is None else np.asarray(mask, bool)
        if m.shape != a.shape:
            raise ValueError("mask shape %s != %s for %s" % (m.shape, a.shape, name))
        n = int(m.sum())
        out[name] = float(a[m].mean()) if n else float("nan")
    out["n"] = n if n is not None else 0
    return out


def summarize_splits(arrays: Mapping[str, np.ndarray], is_cold) -> Dict[str, Dict[str, float]]:
    """Overall / Cold / Warm means (legacy convention: mean of per-query values)."""
    c = np.asarray(is_cold, bool)
    return {"Overall": summarize(arrays), "Cold": summarize(arrays, c), "Warm": summarize(arrays, ~c)}
