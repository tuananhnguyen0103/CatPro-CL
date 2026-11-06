#!/usr/bin/env python3
"""
select_e5.py — E5 / E5b selection on the VCP (plan v4 steps 3.2–3.3; protocol v2 draft §2.2–2.3)
-------------------------------------------------------------------------------------------------
Reads only validation numbers (`val_at_best` of VCP JSONs). Every input JSON must pass
tools/check_run.py (--skip_test, corrected branch, partition vcp4242) and contain NO test key;
otherwise the script aborts before computing anything. Values are fractions (HR@20 in [0, 1]).

  stage2  Stage-1 JSONs (seed 42; SR-GNN seeds --srgnn_seeds) → per dataset:
            SR-GNN reference = mean Val-Overall HR@20 of SR-GNN over the reference seeds;
            S-Cold  = the 3 configurations with the highest Val-Cold HR@20;
            S-Con90 = the 3 highest Val-Cold among configurations with
                      Val-Overall ≥ 0.90 × reference;
            the union (≤ 6) gets seeds 0 and 1 (E5-s2); M2TRec (--include_e5b): top 3 by
            Val-Cold, seeds 0 and 1 (E5b-s2). Writes stage1_table.csv,
            stage2_candidates.{csv,json}, inputs_stage2.csv to --out and the stage-2 task files
            to --queue_out (staging only).
  final   Stage-1 + stage-2 JSONs (3 seeds 42, 0, 1) → per dataset and criterion, the near-tie
            rule of §2.2.5: s = sqrt(mean over the criterion's final candidates of the sample
            variance (ddof = 1) of Val-Cold over the 3 seeds); near-tie group = candidates whose
            mean Val-Cold is at most s below the leader; choose the highest mean Val-Overall,
            then smaller λ, then smaller ρ (M2TRec: λ_mask, then mask_prob; P2-Q5 draft).
            S-Con90 feasibility is re-checked on 3-seed mean Val-Overall; the S-Con90 final
            candidates (and so its s) are the ones that pass the re-check. Writes
            final_candidates.csv, stability_table.csv, pareto.csv, inputs_final.csv and
            locked_config.draft.json to --out. It never writes revision/locked_config.json:
            locking is a human step (copy the draft, set locked, approved_by, approval_record).

--primary {a,b} (D2) is required by both subcommands. It only labels which configuration is
the main result; both criteria are always computed. It is required at stage 2 too, because the
stage-1 table already shows VCP numbers and the G0 minutes ask for D2 before any VCP number is
read. Unresolved P2-Q4 / P2-Q5 cases run the draft behaviour, chosen by explicit flags whose text
is recorded in every output (`rule_variants`). Comparisons use an absolute tolerance of 1e-12
(g3_common.TOL) and sort keys round values to 12 decimals, so floating-point noise never
decides a tie.

Usage:
  python tools/g3/select_e5.py stage2 --results_root ~/catprocl_v4/results/g3 --out <dir> \
      --primary a --p2q4_ties draft --p2q4_few_feasible draft [--include_e5b --p2q5 draft] \
      --code_dir ~/g1_work/patch --protocol_commit <hash> [--queue_out ~/g3_staging/queue]
  python tools/g3/select_e5.py final --results_root ~/catprocl_v4/results/g3 --out <dir> \
      --primary a --p2q4_ties draft --p2q4_few_feasible draft [--include_e5b --p2q5 draft] \
      [--candidates <dir>/stage2_candidates.json]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3_common as G  # noqa: E402

RULES = {
    "p2q4_ties": {"draft": "P2-Q4 (i) draft: exact ties in a stage-1 ranking are broken by smaller "
                           "lambda, then smaller rho (M2TRec: lambda_mask, then mask_prob)"},
    "p2q4_few_feasible": {"draft": "P2-Q4 (ii) draft: fewer than 3 S-Con90-feasible configurations at "
                                   "stage 1 -> take all feasible ones; if none, S-Con90 is not feasible "
                                   "unless an S-Cold candidate is feasible on its 3-seed means, which is "
                                   "then reported and not searched further"},
    "p2q5": {"draft": "P2-Q5 draft: in the M2TRec near-tie rule lambda_mask plays the role of lambda "
                      "and mask_prob the role of rho"},
}
PRIMARY = {"a": "D2 option (a): S-Cold is the main result; S-Con90 reported next to it if feasible",
           "b": "D2 option (b): S-Con90 is the main result; S-Cold if S-Con90 is not feasible"}
A11_KEYS = ("lambda", "rho")
M2_KEYS = ("lambda_mask", "mask_prob")      # P2-Q5 draft: lambda_mask first, then mask_prob


# ─── Pure selection rules (unit-tested) ───────────────────────────────────────
def r12(x: float) -> float:
    return round(float(x), 12)


def rank_stage1(rows: list, keys=A11_KEYS) -> list:
    """Highest Val-Cold first; exact ties by smaller keys[0], then smaller keys[1] (P2-Q4 (i))."""
    return sorted(rows, key=lambda r: (-r12(r["val_cold"]),) + tuple(r[k] for k in keys))


def top_k(ranked: list, k: int = 3) -> tuple[list, bool]:
    """First k of a ranked list (all of it when shorter) and whether the k-th value ties
    exactly with the (k+1)-th, i.e. whether the tie-break decided membership."""
    cut_tie = len(ranked) > k and r12(ranked[k - 1]["val_cold"]) == r12(ranked[k]["val_cold"])
    return ranked[:k], cut_tie


def sample_var(xs) -> float:
    xs = [float(x) for x in xs]
    m = G.mean(xs)
    return math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def near_tie(cands: list, keys=A11_KEYS) -> dict:
    """Near-tie rule (protocol v2 draft §2.2.5). cands: dicts with per-seed lists 'cold' and
    'overall' and the key fields. Adds means/SDs to each candidate (in place)."""
    if not cands:
        return {"feasible": False}
    for c in cands:
        c["cold_mean"], c["overall_mean"] = G.mean(c["cold"]), G.mean(c["overall"])
        c["cold_sd"], c["overall_sd"] = math.sqrt(sample_var(c["cold"])), math.sqrt(sample_var(c["overall"]))
    s = math.sqrt(G.mean(sample_var(c["cold"]) for c in cands))
    tk = lambda c: tuple(c[k] for k in keys)
    leader = sorted(cands, key=lambda c: (-r12(c["cold_mean"]),) + tk(c))[0]
    group = [c for c in cands if leader["cold_mean"] - c["cold_mean"] <= s + G.TOL]
    sel = sorted(group, key=lambda c: (-r12(c["overall_mean"]),) + tk(c))[0]
    return {"feasible": True, "s_pooled": s, "leader": leader, "group": group, "selected": sel,
            "keys": keys}


def pareto_flags(points: list) -> list:
    """Non-dominated (Val-Cold, Val-Overall) points: no other point is >= on both, > on one."""
    out = []
    for i, p in enumerate(points):
        dom = any(q[0] >= p[0] - G.TOL and q[1] >= p[1] - G.TOL and
                  (q[0] > p[0] + G.TOL or q[1] > p[1] + G.TOL) for j, q in enumerate(points) if j != i)
        out.append(not dom)
    return out


def comp_rank(values: list) -> list:
    """Competition ranking, highest first (equal values share the smaller rank)."""
    return [1 + sum(1 for w in values if w > v + G.TOL) for v in values]


# ─── Inputs ───────────────────────────────────────────────────────────────────
def k6(x) -> float:
    return round(float(x), 6)


def index_vcp(runs: list) -> dict:
    """{(ds, method, lam, rho, seed): run}; M2TRec lam = lambda_mask, rho = mask_prob (run_meta)."""
    idx = {}
    for r in runs:
        v = r.get("val_at_best") or {}
        for key in ("Cold_HR@20", "HR@20"):
            if not isinstance(v.get(key), (int, float)) or not math.isfinite(v[key]):
                raise SystemExit(f"ABORT: {r['_path']}: val_at_best[{key!r}] missing or not finite")
        ds = G.TAG_TO_KEY[r["dataset"]]
        idx[(ds, r["method"], k6(r["lambda"]), k6(r["rho"]), int(r["model_seed"]))] = r
    return idx


def val(idx, ds, method, lam, rho, seed, missing: list):
    r = idx.get((ds, method, k6(lam), k6(rho), int(seed)))
    if r is None:
        missing.append(f"{ds} {method} lambda={lam} rho={rho} seed={seed}")
        return None
    return {"val_cold": float(r["val_at_best"]["Cold_HR@20"]),
            "val_overall": float(r["val_at_best"]["HR@20"]), "stem": r["run_stem"]}


def load_inputs(a) -> tuple:
    runs = [r for r in G.scan_result_jsons(a.results_root)
            if (r.get("vcp") or r.get("partition_seed") == G.VCP_SLOT)   # a mismatch fails validation
            and G.TAG_TO_KEY.get(r.get("dataset")) in a.datasets
            and (r.get("method") in ("A11", "A1") or (a.include_e5b and r.get("method") == "M2TRec"))]
    if not runs:
        raise SystemExit(f"ABORT: no VCP result JSON under {a.results_root}")
    G.validate_runs(runs, vcp=True, allow_fake=a.allow_fake)
    return runs, index_vcp(runs)


def rule_variants(a) -> dict:
    out = {"p2q4_ties": RULES["p2q4_ties"][a.p2q4_ties],
           "p2q4_few_feasible": RULES["p2q4_few_feasible"][a.p2q4_few_feasible]}
    if a.include_e5b:
        out["p2q5"] = RULES["p2q5"][a.p2q5]
    return out


def stage1(a, idx) -> dict:
    """Stage-1 table and stage-2 candidates for every dataset (aborts on missing runs)."""
    missing, out = [], {}
    seeds = G.parse_int_list(a.srgnn_seeds)
    for ds in a.datasets:
        ref_runs = [val(idx, ds, "A1", 0.0, 0.0, s, missing) for s in seeds]
        rows = [{"lambda": l, "rho": r, **v} for l, r in G.CATPROCL_GRID
                if (v := val(idx, ds, "A11", l, r, G.STAGE1_SEED, missing))]
        m2 = [{"mask_prob": mp, "lambda_mask": lm, **v} for mp, lm in G.M2TREC_GRID
              if a.include_e5b and (v := val(idx, ds, "M2TRec", lm, mp, G.STAGE1_SEED, missing))]
        if missing:
            continue
        ref = G.mean(v["val_overall"] for v in ref_runs)
        thr = G.CON90_FRACTION * ref
        for r in rows:
            r["feasible_con90"] = r["val_overall"] >= thr - G.TOL
        ranked = rank_stage1(rows)
        feas = [r for r in ranked if r["feasible_con90"]]
        scold, tie_c = top_k(ranked)
        scon, tie_f = top_k(feas)
        for i, r in enumerate(ranked):
            r["rank_scold"] = i + 1
        for i, r in enumerate(feas):
            r["rank_scon90"] = i + 1
        union = list(dict.fromkeys((r["lambda"], r["rho"]) for r in scold + scon))
        res = {"srgnn_reference": {"seeds": seeds, "values": [v["val_overall"] for v in ref_runs],
                                   "stems": [v["stem"] for v in ref_runs], "mean": ref,
                                   "threshold_0.90": thr},
               "rows": ranked, "S-Cold": [(r["lambda"], r["rho"]) for r in scold],
               "S-Con90": [(r["lambda"], r["rho"]) for r in scon], "n_feasible_con90": len(feas),
               "union": union, "exact_tie_at_cut": {"S-Cold": tie_c, "S-Con90": tie_f}}
        if a.include_e5b:
            m2r = rank_stage1(m2, M2_KEYS)
            for i, r in enumerate(m2r):
                r["rank_scold"] = i + 1
            top, res["exact_tie_at_cut"]["M2TRec"] = top_k(m2r)
            res["M2TRec_rows"] = m2r
            res["M2TRec"] = [(r["lambda_mask"], r["mask_prob"]) for r in top]
        out[ds] = res
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} stage-1 run(s) missing, e.g. {missing[:5]}")
    return out


def write_csv(path: Path, rows: list) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def write_inputs(path: Path, runs: list) -> None:
    write_csv(path, [{"run_stem": r["run_stem"], "path": r["_path"], "sha256": G.sha256_file(r["_path"])}
                     for r in sorted(runs, key=lambda r: r["run_stem"])])


def header(a, sub: str) -> dict:
    return {"generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool": f"tools/g3/select_e5.py {sub}", "primary_option": a.primary,
            "primary_label": PRIMARY[a.primary], "rule_variants": rule_variants(a),
            "srgnn_seeds": G.parse_int_list(a.srgnn_seeds), "datasets_used": list(a.datasets),
            "include_e5b": bool(a.include_e5b),
            "values": "fractions (HR@20 in [0, 1]); validation (VCP) only"}


def pairs(lst, keys) -> list:
    return [{keys[0]: x, keys[1]: y} for x, y in lst]


# ─── stage2 ───────────────────────────────────────────────────────────────────
def cmd_stage2(a) -> int:
    G.staging_dir(a.queue_out)
    env = G.task_env(a, "select_e5.py stage2")
    runs, idx = load_inputs(a)
    s1 = stage1(a, idx)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    table, cands, t_runs = [], [], []
    cj = {**header(a, "stage2"), "n_input_jsons": len(runs), "train_commit": runs[0].get("train_commit"),
          "datasets": {}}
    for ds, res in s1.items():
        ref = res["srgnn_reference"]
        for r in res["rows"]:
            crit = "+".join(c for c in ("S-Cold", "S-Con90") if (r["lambda"], r["rho"]) in res[c])
            row = {"dataset": ds, "method": "A11", "lambda": r["lambda"], "rho": r["rho"],
                   "seed": G.STAGE1_SEED, "val_cold": r["val_cold"], "val_overall": r["val_overall"],
                   "srgnn_ref": ref["mean"], "threshold_0.90": ref["threshold_0.90"],
                   "feasible_con90": r["feasible_con90"], "rank_scold": r["rank_scold"],
                   "rank_scon90": r.get("rank_scon90", ""), "stage2": crit, "run_stem": r["stem"]}
            table.append(row)
            if crit:
                cands.append(row)
        for r in res.get("M2TRec_rows", []):
            top = (r["lambda_mask"], r["mask_prob"]) in res["M2TRec"]
            row = {"dataset": ds, "method": "M2TRec", "lambda_mask": r["lambda_mask"],
                   "mask_prob": r["mask_prob"], "seed": G.STAGE1_SEED, "val_cold": r["val_cold"],
                   "val_overall": r["val_overall"], "rank_scold": r["rank_scold"],
                   "stage2": "S-Cold" if top else "", "run_stem": r["stem"]}
            table.append(row)
            if top:
                cands.append(row)
        cj["datasets"][ds] = {"srgnn_reference": ref, "S-Cold": pairs(res["S-Cold"], A11_KEYS),
                              "S-Con90": pairs(res["S-Con90"], A11_KEYS),
                              "n_feasible_con90_stage1": res["n_feasible_con90"],
                              "union": pairs(res["union"], A11_KEYS),
                              "exact_tie_at_cut": res["exact_tie_at_cut"],
                              **({"M2TRec": pairs(res["M2TRec"], M2_KEYS)} if a.include_e5b else {})}
        for lam, rho in res["union"]:
            crit = "+".join(c for c in ("S-Cold", "S-Con90") if (lam, rho) in res[c])
            t_runs += [G.Run("E5-s2", ds, "A11", lam, rho, s, G.VCP_SLOT, flags={"stage": 2, "criteria": crit})
                       for s in G.STAGE2_SEEDS]
        for lm, mp in res.get("M2TRec", []):
            t_runs += [G.Run("E5b-s2", ds, "M2TRec", lm, mp, s, G.VCP_SLOT,
                             flags={"stage": 2, "criteria": "S-Cold", "pending": "D4"}) for s in G.STAGE2_SEEDS]
    write_csv(out / "stage1_table.csv", table)
    write_csv(out / "stage2_candidates.csv", cands)
    write_inputs(out / "inputs_stage2.csv", runs)
    (out / "stage2_candidates.json").write_text(json.dumps(cj, indent=1))
    rep = G.write_tasks(env, G.load_run_meta(env.code_dir), t_runs, a.queue_out, "INDEX_select_e5_stage2.csv")
    print(json.dumps({"selection_out": str(out), "tasks": rep}, indent=1))
    return 0


# ─── final ────────────────────────────────────────────────────────────────────
def final_rows(idx, ds, method, configs, keys, missing) -> list:
    """3-seed values of the given configurations (A11: (λ, ρ); M2TRec: (λ_mask, mask_prob))."""
    rows = []
    for x, y in configs:
        vs = [val(idx, ds, method, x, y, s, missing) for s in G.FINAL_SEEDS]
        if all(vs):
            rows.append({keys[0]: x, keys[1]: y, "cold": [v["val_cold"] for v in vs],
                         "overall": [v["val_overall"] for v in vs], "stems": [v["stem"] for v in vs]})
    return rows


def describe(sel: dict, extra=None) -> dict:
    if not sel.get("feasible"):
        return {"feasible": False, **(extra or {})}
    keys, row = sel["keys"], sel["selected"]
    pick = lambda c: {keys[0]: c[keys[0]], keys[1]: c[keys[1]]}
    return {"feasible": True, **pick(row), "s_pooled": sel["s_pooled"], "leader": pick(sel["leader"]),
            "near_tie_group": [pick(c) for c in sel["group"]],
            "val_cold_mean": row["cold_mean"], "val_overall_mean": row["overall_mean"],
            "val_cold_sd": row["cold_sd"], "val_overall_sd": row["overall_sd"],
            "run_stems": row["stems"], **(extra or {})}


def con90(res, by, thr) -> dict:
    """S-Con90 final candidates after the 3-seed feasibility re-check (P2-Q4 (ii) draft)."""
    for r in by.values():
        r["feasible_con90_3seed"] = G.mean(r["overall"]) >= thr - G.TOL
    pool = [by[c] for c in res["S-Con90"] if by[c]["feasible_con90_3seed"]]
    extra = {"n_feasible_stage1": res["n_feasible_con90"],
             "dropped_by_3seed_recheck": pairs([c for c in res["S-Con90"] if not by[c]["feasible_con90_3seed"]], A11_KEYS),
             "pool_origin": "stage-1 S-Con90 candidates feasible on 3-seed means"}
    if not res["S-Con90"]:
        pool = [by[c] for c in res["S-Cold"] if by[c]["feasible_con90_3seed"]]
        extra["pool_origin"] = ("P2-Q4 (ii) draft: none feasible at stage 1; S-Cold candidates feasible on "
                                "3-seed means (reported, not searched further)")
    elif not pool:
        resc = [c for c in res["S-Cold"] if by[c]["feasible_con90_3seed"]]
        extra["note"] = ("every stage-1 S-Con90 candidate failed the 3-seed re-check; S-Cold candidates "
                         f"feasible on 3-seed means (descriptive, not selected): {pairs(resc, A11_KEYS)}")
    return describe(near_tie([dict(r) for r in pool]), extra)


def lock_entry(a, ds, res, scold, scon) -> dict:
    main = "S-Cold" if a.primary == "a" or not scon["feasible"] else "S-Con90"
    e4 = [{"criteria": ["S-Cold"], "lambda": scold["lambda"], "rho": scold["rho"],
           "role": "main" if main == "S-Cold" else "secondary"}]
    if scon["feasible"]:
        if (scon["lambda"], scon["rho"]) == (scold["lambda"], scold["rho"]):
            e4[0]["criteria"].append("S-Con90")
        else:
            e4.append({"criteria": ["S-Con90"], "lambda": scon["lambda"], "rho": scon["rho"],
                       "role": "main" if main == "S-Con90" else "secondary"})
    m = scold if main == "S-Cold" else scon
    note = ({"note": "S-Con90 not feasible: S-Cold is the main result (option b, stated explicitly)"}
            if a.primary == "b" and main == "S-Cold" else {})
    return {"tag": G.DATASETS[ds]["tag"], "srgnn_reference": res["srgnn_reference"],
            "S-Cold": scold, "S-Con90": scon,
            "main": {"criterion": main, "lambda": m["lambda"], "rho": m["rho"], **note},
            "e4_catprocl_configs": e4,
            "on_grid_boundary": {"+".join(c["criteria"]): abs(c["lambda"] - 0.5) < 1e-9 or abs(c["rho"] - 0.5) < 1e-9
                                 for c in e4},
            "exact_tie_at_stage1_cut": res["exact_tie_at_cut"], "M2TRec": None}


def tables(ds, method, rows, keys, crit_of, groups, selected) -> tuple:
    """Rows of final_candidates.csv and stability_table.csv for one (dataset, method)."""
    cand, stab = [], []
    for r in rows:
        key = (r[keys[0]], r[keys[1]])
        cand.append({"dataset": ds, "method": method, keys[0]: key[0], keys[1]: key[1],
                     "criteria": "+".join(crit_of(key)),
                     **{f"val_cold_m{s}": v for s, v in zip(G.FINAL_SEEDS, r["cold"])},
                     **{f"val_overall_m{s}": v for s, v in zip(G.FINAL_SEEDS, r["overall"])},
                     "val_cold_mean": G.mean(r["cold"]), "val_cold_sd": math.sqrt(sample_var(r["cold"])),
                     "val_overall_mean": G.mean(r["overall"]),
                     "val_overall_sd": math.sqrt(sample_var(r["overall"])),
                     "feasible_con90_3seed": r.get("feasible_con90_3seed", ""),
                     "near_tie_group_of": "+".join(g for g, mem in groups.items() if key in mem),
                     "selected_as": "+".join(g for g, k in selected.items() if k == key)})
    for si, seed in enumerate(list(G.FINAL_SEEDS) + ["mean"]):
        vc = [r["cold"][si] if seed != "mean" else G.mean(r["cold"]) for r in rows]
        vo = [r["overall"][si] if seed != "mean" else G.mean(r["overall"]) for r in rows]
        for r, c, o, rc, ro in zip(rows, vc, vo, comp_rank(vc), comp_rank(vo)):
            stab.append({"dataset": ds, "method": method, keys[0]: r[keys[0]], keys[1]: r[keys[1]],
                         "seed": seed, "val_cold": c, "val_overall": o, "rank_val_cold": rc,
                         "rank_val_overall": ro, "n_candidates": len(rows)})
    return cand, stab


def cmd_final(a) -> int:
    runs, idx = load_inputs(a)
    s1 = stage1(a, idx)
    if a.candidates:
        cj = json.load(open(a.candidates))
        for ds, res in s1.items():
            want = cj["datasets"].get(ds, {})
            checks = [("S-Cold", pairs(res["S-Cold"], A11_KEYS)), ("S-Con90", pairs(res["S-Con90"], A11_KEYS))]
            if a.include_e5b:
                checks.append(("M2TRec", pairs(res["M2TRec"], M2_KEYS)))
            for crit, got in checks:
                if got != want.get(crit):
                    raise SystemExit(f"ABORT: {ds} {crit}: recomputed stage-1 candidates {got} != "
                                     f"{want.get(crit)} in {a.candidates}")
    missing, cand_csv, stab, pareto, lock_ds = [], [], [], [], {}
    for ds, res in s1.items():
        rows = final_rows(idx, ds, "A11", res["union"], A11_KEYS, missing)
        m_rows = final_rows(idx, ds, "M2TRec", res["M2TRec"], M2_KEYS, missing) if a.include_e5b else []
        if missing:
            continue
        by = {(r["lambda"], r["rho"]): r for r in rows}
        scon = con90(res, by, res["srgnn_reference"]["threshold_0.90"])
        scold = describe(near_tie([by[c] for c in res["S-Cold"]]))
        entry = lock_ds[ds] = lock_entry(a, ds, res, scold, scon)
        grp = lambda d, k: {(m[k[0]], m[k[1]]) for m in d.get("near_tie_group", [])}
        selected = {c: (entry[c]["lambda"], entry[c]["rho"]) for c in ("S-Cold", "S-Con90") if entry[c]["feasible"]}
        crit_of = lambda key: [c for c in ("S-Cold", "S-Con90") if key in res[c]]
        c1, t1 = tables(ds, "A11", rows, A11_KEYS, crit_of,
                        {"S-Cold": grp(scold, A11_KEYS), "S-Con90": grp(scon, A11_KEYS)}, selected)
        cand_csv += c1
        stab += t1
        if a.include_e5b:
            md = describe(near_tie(m_rows, M2_KEYS))
            entry["M2TRec"] = {**md, "tie_break_order": "lambda_mask, then mask_prob (P2-Q5 draft)"}
            c2, t2 = tables(ds, "M2TRec", m_rows, M2_KEYS, lambda key: ["S-Cold"],
                            {"M2TRec": grp(md, M2_KEYS)}, {"M2TRec": (md["lambda_mask"], md["mask_prob"])})
            cand_csv += c2
            stab += t2
        for basis, pts, cfgs in (
                ("stage 1, seed 42, all 20 configurations",
                 [(r["val_cold"], r["val_overall"]) for r in res["rows"]], res["rows"]),
                ("final candidates, 3-seed means",
                 [(G.mean(r["cold"]), G.mean(r["overall"])) for r in rows], rows)):
            for r, p, f in zip(cfgs, pts, pareto_flags(pts)):
                pareto.append({"dataset": ds, "basis": basis, "lambda": r["lambda"], "rho": r["rho"],
                               "val_cold": p[0], "val_overall": p[1], "pareto": f})
    if missing:
        raise SystemExit(f"ABORT: {len(missing)} final-candidate run(s) missing (stage 2 not finished?), "
                         f"e.g. {missing[:5]}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "final_candidates.csv", cand_csv)
    write_csv(out / "stability_table.csv", stab)
    write_csv(out / "pareto.csv", pareto)
    write_inputs(out / "inputs_final.csv", runs)
    draft = {"schema": G.LOCK_SCHEMA, "locked": False, "approved_by": None, "approval_record": None,
             "status": ("DRAFT computed by tools/g3/select_e5.py final; not the lock. After thầy Hậu "
                        "confirms (plan v4 step 3.3) a human copies it to revision/locked_config.json "
                        "and sets locked = true, approved_by and approval_record."),
             **header(a, "final"), "n_input_jsons": len(runs), "train_commit": runs[0].get("train_commit"),
             "inputs_listing": str(out / "inputs_final.csv"), "datasets": lock_ds}
    draft_path = out / "locked_config.draft.json"
    draft_path.write_text(json.dumps(draft, indent=1))
    print(f"draft written: {draft_path}")
    print("NOT locked. Copy it to revision/locked_config.json only after approval (human step).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stage2", "final"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True, help="directory for the selection outputs")
        p.add_argument("--primary", required=True, choices=["a", "b"], help="D2 option (labels the main result)")
        p.add_argument("--p2q4_ties", required=True, choices=sorted(RULES["p2q4_ties"]))
        p.add_argument("--p2q4_few_feasible", required=True, choices=sorted(RULES["p2q4_few_feasible"]))
        p.add_argument("--include_e5b", action="store_true", help="M2TRec selection too (D4)")
        p.add_argument("--p2q5", choices=sorted(RULES["p2q5"]), default=None)
        p.add_argument("--srgnn_seeds", default=",".join(map(str, G.SRGNN_SEEDS_DRAFT)))
        p.add_argument("--datasets", nargs="+", default=list(G.DATASETS), choices=list(G.DATASETS))
        p.add_argument("--allow_fake", action="store_true", help="accept g3_fake JSONs (tests, dry runs)")
        if name == "stage2":     # --results_root (read stage 1, write stage 2) comes with the task flags
            G.add_task_args(p, out_flag="--queue_out")
        else:
            p.add_argument("--results_root", default=str(G.DEFAULT_RESULTS))
            p.add_argument("--candidates", default=None, help="stage2_candidates.json to cross-check")
    a = ap.parse_args(argv)
    if a.include_e5b and not a.p2q5:
        ap.error("--include_e5b needs --p2q5 (the M2TRec tie-break order)")
    if Path(a.out).resolve().name == "locked_config.json":
        ap.error("--out is a directory; the lock file is written by a human")
    return cmd_stage2(a) if a.cmd == "stage2" else cmd_final(a)


if __name__ == "__main__":
    sys.exit(main())
