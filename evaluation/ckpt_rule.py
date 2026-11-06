"""
ckpt_rule.py — common checkpoint rule of the corrected branch (protocol.md v1 §1.1.1, plan v4 §8.1)
---------------------------------------------------------------------------------------------------
Used by catprocl/train.py, baselines/m2trec.py and baselines/letitgo.py when `--ckpt_rule corrected` is given. The default
`--ckpt_rule legacy` never imports or calls anything here, so the legacy path is unchanged.

Corrected rule (P1-Q1 provisional default, G0 minutes 2026-10-30; confirmed only when protocol v2 is
approved):
  1. Early stopping and checkpoint selection use the tie-aware EXPECTED HR@20 (protocol §1.3,
     McSherry & Najork 2008) on the validation queries whose target is warm.
  2. For this selection pass every cold candidate (every id in meta.cold_items of the evaluated
     directory; for VCP this is C_val ∪ C_test) is removed from the ranking, and the padding id 0
     is never a candidate.
  3. Patience 5 (the configs and m2trec.py default); an epoch replaces the current best only on a
     STRICT improvement (an equal value keeps the earlier epoch). The first evaluated epoch always
     becomes the first best (strict improvement over -inf), so a checkpoint always exists.

Reported metrics (not used for selection) are computed by `full_eval` on the FULL catalogue
(protocol §1.2), at σ = 0, tie-aware, with optimistic / pessimistic bounds. Cold-item scores are
computed once per category and broadcast to the items of that category (protocol §1.3.1), so two
cold items of the same category tie exactly.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, Optional, Tuple

import numpy as np
import torch

from evaluation import tieaware

EVALUATOR_VERSION = tieaware.EVALUATOR_VERSION          # "tieaware@1.0"
RULES = ("legacy", "corrected")
SELECTION_K = 20


def corrected_rule_id(patience: int) -> str:
    """Self-describing value written to the JSON field `ckpt_rule` (protocol §1.8)."""
    return (f"corrected:{EVALUATOR_VERSION}:expected_HR@{SELECTION_K}"
            f"|val_warm_targets|cold_candidates_removed|strict_gt|patience{int(patience)}")


# ─── Candidate sets ───────────────────────────────────────────────────────────
def cold_mask(n_items: int, cold_items: Iterable[int], device="cpu") -> torch.Tensor:
    """Bool (n_items+1,): True for every cold id in 1..n_items. Index 0 (padding) is False."""
    m = torch.zeros(n_items + 1, dtype=torch.bool, device=device)
    ids = [int(i) for i in cold_items if 1 <= int(i) <= n_items]
    if ids:
        m[torch.tensor(ids, dtype=torch.long, device=device)] = True
    return m


def selection_columns(n_items: int, cold_items: Iterable[int], device="cpu"
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Candidate columns of the selection pass: ids 1..n_items that are not cold (ascending).

    Returns (cols, pos): cols (n_cand,) long; pos (n_items+1,) long with pos[cols[j]] = j and -1
    for the padding id and for every cold id."""
    cm = cold_mask(n_items, cold_items, device)
    keep = ~cm
    keep[0] = False
    cols = torch.nonzero(keep, as_tuple=True)[0]
    pos = torch.full((n_items + 1,), -1, dtype=torch.long, device=device)
    pos[cols] = torch.arange(cols.numel(), dtype=torch.long, device=device)
    return cols, pos


def _to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


# ─── Selection pass ───────────────────────────────────────────────────────────
@torch.no_grad()
def selection_metrics(score_fn: Callable[[dict], torch.Tensor], loader, n_items: int,
                      cold_items: Iterable[int], device="cpu", ks=(10, 20)) -> Dict[str, float]:
    """Tie-aware expected metrics on warm-target queries with every cold candidate removed.

    score_fn(batch) -> (B, n_items+1) scores (column = item id). Rows whose target is cold are
    skipped; the remaining rows are restricted to the warm candidate columns before g, e are
    counted (so a cold item can neither outrank nor tie with the target)."""
    cols, pos = selection_columns(n_items, cold_items, device)
    is_cold = cold_mask(n_items, cold_items, device)
    gs, es = [], []
    n_total = n_cold_skipped = 0
    for batch in loader:
        batch = _to_device(batch, device)
        t = batch["targets"].long()
        n_total += int(t.numel())
        warm = ~is_cold[t]
        n_cold_skipped += int((~warm).sum())
        if not bool(warm.any()):
            continue
        S = score_fn(batch)
        S = S[warm][:, cols].float()
        tp = pos[t[warm]]
        if bool((tp < 0).any()):
            raise ValueError("warm target outside the candidate columns (padding id as target?)")
        g, e = tieaware.counts_from_scores(S, tp)
        gs.append(g.cpu())
        es.append(e.cpu())
    g = torch.cat(gs).numpy() if gs else np.zeros(0, np.int64)
    e = torch.cat(es).numpy() if es else np.zeros(0, np.int64)
    m = tieaware.expected_metrics(g, e, ks)
    out = {k: (float(v.mean()) if v.size else float("nan")) for k, v in m.items()}
    out["n"] = int(g.size)                     # warm-target queries used for selection
    out["n_val_total"] = int(n_total)
    out["n_val_cold_target_excluded"] = int(n_cold_skipped)
    out["n_candidates"] = int(cols.numel())
    return out


class Selector:
    """Strict-improvement best tracker with patience (protocol §1.1.1 items 1–3)."""

    def __init__(self, patience: int):
        if int(patience) < 1:
            raise ValueError("patience must be >= 1")
        self.patience = int(patience)
        self.best = -math.inf
        self.best_epoch = 0
        self.no_improve = 0

    def step(self, value: float, epoch: int) -> Tuple[bool, bool]:
        """Returns (improved, stop). NaN never improves."""
        v = float(value)
        if v > self.best:                     # strict: equal keeps the earlier epoch
            self.best, self.best_epoch, self.no_improve = v, int(epoch), 0
            return True, False
        self.no_improve += 1
        return False, self.no_improve >= self.patience


# ─── Full-catalogue evaluation at the selected checkpoint ────────────────────
def broadcast_plan(item2cat: dict, cold_items: Iterable[int], n_items: int, device="cpu"
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
    """(cold_cols, cold_cats): cold ids 1..n_items that have a category, and that category id."""
    pairs = sorted((int(i), int(item2cat[int(i)])) for i in cold_items
                   if 1 <= int(i) <= n_items and int(i) in item2cat)
    cols = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    cats = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
    return cols, cats


@torch.no_grad()
def full_eval(scorer: Callable[[dict], Tuple[torch.Tensor, Optional[torch.Tensor]]], loader,
              n_items: int, cold_items: Iterable[int], item2cat: dict, device="cpu",
              ks=(10, 20)) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Tie-aware metrics on the full catalogue (padding 0 excluded), σ = 0.

    scorer(batch) -> (S, C): S (B, n_items+1) item scores; C (B, n_cats+1) per-category cold scores
    or None. When C is given, the column of every cold item with category c is overwritten with
    C[:, c] (computed once per category, broadcast), so same-category cold items tie bit-exactly.
    Returns (flat metrics dict, per-query arrays)."""
    is_cold = cold_mask(n_items, cold_items, device)
    bcols, bcats = broadcast_plan(item2cat, cold_items, n_items, device)
    ts, gs, es, cs = [], [], [], []
    n_broadcast = 0
    for batch in loader:
        batch = _to_device(batch, device)
        t = batch["targets"].long()
        S, C = scorer(batch)
        S = S.float().clone()
        if C is not None and bcols.numel():
            S[:, bcols] = C.float()[:, bcats]
            n_broadcast = int(bcols.numel())
        S[:, 0] = float("-inf")
        g, e = tieaware.counts_from_scores(S, t, ignore_index=0)
        ts.append(t.cpu()); gs.append(g.cpu()); es.append(e.cpu()); cs.append(is_cold[t].cpu())
    cat = (lambda xs, dt: torch.cat(xs).numpy() if xs else np.zeros(0, dt))
    arr = {"target": cat(ts, np.int64), "g": cat(gs, np.int64), "e": cat(es, np.int64),
           "is_cold": cat(cs, bool)}
    flat: Dict[str, float] = {}
    pols = {"": tieaware.expected_metrics(arr["g"], arr["e"], ks),
            "_optimistic": tieaware.bound_metrics(arr["g"], arr["e"], "optimistic", ks),
            "_pessimistic": tieaware.bound_metrics(arr["g"], arr["e"], "pessimistic", ks)}
    for suffix, m in pols.items():
        sp = tieaware.summarize_splits(m, arr["is_cold"])
        for split, prefix in (("Overall", ""), ("Cold", "Cold_"), ("Warm", "Warm_")):
            for name, val in sp[split].items():
                if name != "n":
                    flat[f"{prefix}{name}{suffix}"] = val
    flat["n_overall"] = int(arr["g"].size)
    flat["n_cold"] = int(arr["is_cold"].sum())
    flat["n_warm"] = int(arr["g"].size - arr["is_cold"].sum())
    flat["n_candidates"] = int(n_items)
    flat["n_cold_broadcast_columns"] = n_broadcast
    flat["tie_policy"] = "tie_aware_expected (bounds: *_optimistic, *_pessimistic)"
    flat["sigma"] = 0.0
    flat["evaluator_version"] = EVALUATOR_VERSION
    return flat, arr


def save_query_npz(path: str, arr: Dict[str, np.ndarray], meta: dict) -> str:
    """Per-query arrays next to the result JSON (never overwrites; see run_meta.unique_path)."""
    import json
    np.savez_compressed(path, target=arr["target"].astype(np.int64), g=arr["g"].astype(np.int64),
                        e=arr["e"].astype(np.int64), is_cold=arr["is_cold"].astype(bool),
                        meta=np.array(json.dumps(meta)))
    return path
