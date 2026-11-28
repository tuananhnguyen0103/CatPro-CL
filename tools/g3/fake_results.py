#!/usr/bin/env python3
"""
fake_results.py — SYNTHETIC result JSONs for tests and dry runs of the G3 tools. Not data.
------------------------------------------------------------------------------------------
Writes JSONs with the schema of catprocl/train.py / baselines/m2trec.py corrected-branch runs
(provenance of catprocl/run_meta.py, `val_at_best` on VCP, `test` on partitions) at the paths the
G3 tasks use (<root>/<E5|E5b|E4>/<ds>/<run_stem>/<tag>_<method>_seed<s>.json). Every file carries
"g3_fake": true; select_e5.py and stats_main.py reject such files unless --allow_fake is given.
Values come from a smooth synthetic model (Val-Cold rises and Val-Overall falls with λ and ρ) plus
a small seed-dependent offset; they mean nothing.

Usage (dry run in a scratch directory only):
  python tools/g3/fake_results.py vcp --root <scratch>/results [--include_e5b] [--seeds 42]
  python tools/g3/fake_results.py vcp --root <scratch>/results --candidates <sel>/stage2_candidates.json --seeds 0 1
  python tools/g3/fake_results.py partitions --root <scratch>/results --locked_config <fake lock>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3_common as G  # noqa: E402

FAKE_COMMIT = "f" * 40
_RM = None


def _rm():
    global _RM
    if _RM is None:
        _RM = G.load_run_meta(G.REPO_ROOT)
    return _RM


def fake_json(ds, method, lam, rho, partition, seed, val=None, test=None,
              commit=FAKE_COMMIT, data_hash=None, protocol_version="v2", max_epochs=G.MAX_EPOCHS) -> dict:
    """One result JSON that passes tools/check_run.py (corrected branch)."""
    tag = G.DATASETS[ds]["tag"]
    vcp = partition == G.VCP_SLOT
    dh = data_hash or hashlib.sha256(f"{ds}|{partition}".encode()).hexdigest()[:16]
    r = {"dataset": tag, "ablation": method, "seed": seed, "best_epoch": 8, "g3_fake": True,
         "method": method, "branch": "corrected", "model_seed": int(seed), "partition_seed": partition,
         "lambda": float(lam), "rho": float(rho), "sigma": 0.0,
         "run_stem": _rm().run_stem(tag, method, "corrected", lam, rho, 0.0, partition, seed),
         "data_hash": dh, "data_hash_full": dh * 4, "vcp": vcp, "use_amp": False,
         "ckpt_rule": "corrected:tieaware@1.0:expected_HR@20|val_warm_targets|cold_candidates_removed|strict_gt|patience5",
         "evaluator_version": "tieaware@1.0", "protocol_version": protocol_version, "commit": commit,
         "train_commit": commit, "code_sha256": "0" * 16, "cat_offset": True, "cat_offset_applied": ds == "retailrocket",
         "deterministic": False, "skip_test": vcp, "max_epochs": max_epochs, "checkpoint_path": None,
         "selection": {"rule": "corrected", "patience": 5}}
    if val is not None:
        r["val_at_best"] = {"HR@20": float(val[1]), "Cold_HR@20": float(val[0]), "evaluator_version": "tieaware@1.0"}
    if test is not None:
        r["test"] = {"HR@20": float(test[1]), "Cold_HR@20": float(test[0]), "evaluator_version": "tieaware@1.0"}
    return r


def write_fake(root, exp_group: str, ds: str, r: dict) -> Path:
    d = Path(root) / exp_group / ds / r["run_stem"]
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{r['dataset']}_{r['method']}_seed{r['model_seed']}.json"
    p.write_text(json.dumps(r, indent=1))
    return p


def synth(method, lam, rho, seed, ds) -> tuple:
    """(cold, overall) of the synthetic model."""
    rnd = random.Random(f"{ds}|{method}|{lam}|{rho}|{seed}")
    if method == "A1":
        return 0.0, 0.60 + rnd.uniform(-0.005, 0.005)
    if method == "M2TRec":                    # lam = lambda_mask, rho = mask_prob
        return 0.20 + 0.05 * lam + 0.1 * rho + rnd.uniform(-0.01, 0.01), 0.30 + rnd.uniform(-0.01, 0.01)
    return (0.10 + 0.50 * lam + 0.20 * rho + rnd.uniform(-0.01, 0.01),
            0.60 - 0.40 * lam - 0.30 * rho + rnd.uniform(-0.01, 0.01))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("vcp")
    v.add_argument("--root", required=True)
    v.add_argument("--seeds", nargs="+", type=int, default=[42])
    v.add_argument("--include_e5b", action="store_true")
    v.add_argument("--candidates", default=None, help="only the stage-2 candidates of this file")
    p = sub.add_parser("partitions")
    p.add_argument("--root", required=True)
    p.add_argument("--locked_config", required=True)
    p.add_argument("--include_letitgo", action="store_true")
    a = ap.parse_args(argv)
    n = 0
    if a.cmd == "vcp":
        for ds in G.DATASETS:
            if a.candidates:
                c = json.load(open(a.candidates))["datasets"][ds]
                a11 = [(x["lambda"], x["rho"]) for x in c["union"]]
                m2 = [(x["lambda_mask"], x["mask_prob"]) for x in c.get("M2TRec", [])]
                srgnn = []
            else:
                a11 = list(G.CATPROCL_GRID)
                m2 = [(lm, mp) for mp, lm in G.M2TREC_GRID] if a.include_e5b else []
                srgnn = list(G.SRGNN_SEEDS_DRAFT)
            for s in srgnn:
                write_fake(a.root, "E5", ds, fake_json(ds, "A1", 0, 0, G.VCP_SLOT, s, val=synth("A1", 0, 0, s, ds)))
                n += 1
            for s in a.seeds:
                for lam, rho in a11:
                    write_fake(a.root, "E5", ds, fake_json(ds, "A11", lam, rho, G.VCP_SLOT, s,
                                                           val=synth("A11", lam, rho, s, ds)))
                    n += 1
                for lm, mp in m2:
                    write_fake(a.root, "E5b", ds, fake_json(ds, "M2TRec", lm, mp, G.VCP_SLOT, s,
                                                            val=synth("M2TRec", lm, mp, s, ds)))
                    n += 1
    else:
        lock = G.validate_locked(a.locked_config, require_locked=True)
        for ds, d in lock["datasets"].items():
            for pi in range(1, G.N_PARTITIONS + 1):
                ps, ms = G.partition_seed(pi), G.model_seed(pi)
                runs = [("A11", c["lambda"], c["rho"]) for c in d["e4_catprocl_configs"]]
                runs += [("M2TRec", d["M2TRec"]["lambda_mask"], d["M2TRec"]["mask_prob"]), ("A1", 0.0, 0.0)]
                runs += [("LetItGo", G.LETITGO_LAMBDA_DELTA, 0.0)] if a.include_letitgo else []
                for m, lam, rho in runs:
                    write_fake(a.root, "E4", ds, fake_json(ds, m, lam, rho, ps, ms,
                                                           test=synth(m, lam, rho, ms, ds)))
                    n += 1
    print(f"wrote {n} synthetic (g3_fake) JSONs under {a.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
