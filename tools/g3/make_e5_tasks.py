#!/usr/bin/env python3
"""
make_e5_tasks.py — GPU-queue task files for E5 / E5b stage 1 on the VCP (plan v4 step 3.1)
-------------------------------------------------------------------------------------------
Writes, into a STAGING directory (default ~/g3_staging/queue/; anything under ~/g1_out is
refused), one bash task per run:

  E5-SRGNN  SR-GNN (A1) on Train VCP, seeds --srgnn_seeds (P2-Q3 draft: 42,0,1) × 4 datasets
            = 12; priority 20 (it is the S-Con90 reference, so it runs first)
  E5-s1     CatPro-CL (A11), 20 (λ, ρ) configurations (protocol v2 draft §2.2.1) × seed 42
            × 4 datasets = 80; priority 21
  E5b-s1    M2TRec-style fallback, 9 (mask_prob, λ_mask) configurations (§2.3) × seed 42 × 4
            = 36; priority 22; ONLY with --include_e5b (D4 pending)

Every run: data ~/data/<ds>_unified/vcp, σ = 0, --ckpt_rule corrected, --cat_offset,
--skip_test, use_amp false; output dir <results_root>/<E5|E5b>/<ds>/<run_stem>/ and checkpoint
<ckpt_root>/<E5|E5b>/<ds>/<run_stem>_best.pt, the stem encoding λ, ρ, σ, partition slot vcp4242
and the model seed (protocol v1 §1.9, P1-Q9). Each task refuses to run unless the code checkout
is clean at the generation commit and run_meta.PROTOCOL_VERSION == "v2", skips when its JSON
exists, runs tools/check_run.py, and appends one row to revision/runs_manifest.csv.

Usage:
  python tools/g3/make_e5_tasks.py --code_dir ~/g1_work/patch --protocol_commit <hash> \
      [--include_e5b] [--srgnn_seeds 42,0,1] [--datasets retailrocket diginetica ...] \
      [--out ~/g3_staging/queue]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3_common as G  # noqa: E402


def stage1_runs(datasets, srgnn_seeds, include_e5b: bool) -> list:
    runs = []
    for ds in datasets:
        for s in srgnn_seeds:
            runs.append(G.Run("E5-SRGNN", ds, "A1", 0.0, 0.0, s, G.VCP_SLOT,
                              flags={"stage": 1, "role": "S-Con90 reference"}))
    for ds in datasets:
        for lam, rho in G.CATPROCL_GRID:
            runs.append(G.Run("E5-s1", ds, "A11", lam, rho, G.STAGE1_SEED, G.VCP_SLOT,
                              flags={"stage": 1}))
    if include_e5b:
        for ds in datasets:
            for mp, lm in G.M2TREC_GRID:
                runs.append(G.Run("E5b-s1", ds, "M2TRec", lm, mp, G.STAGE1_SEED, G.VCP_SLOT,
                                  flags={"stage": 1, "pending": "D4"}))
    return runs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    G.add_task_args(ap)
    ap.add_argument("--include_e5b", action="store_true", help="also write the 36 M2TRec runs (D4)")
    ap.add_argument("--srgnn_seeds", default=",".join(map(str, G.SRGNN_SEEDS_DRAFT)),
                    help="SR-GNN reference seeds (P2-Q3 draft: 42,0,1)")
    ap.add_argument("--datasets", nargs="+", default=list(G.DATASETS), choices=list(G.DATASETS))
    a = ap.parse_args(argv)
    G.staging_dir(a.out)                      # refuse the live queue before anything else
    env = G.task_env(a, "make_e5_tasks.py")
    missing = G.require_flags(a.python, env.code_dir / "catprocl/train.py",
                              ["--ckpt_rule", "--skip_test", "--cat_offset", "--use_amp"])
    if a.include_e5b:
        missing += G.require_flags(a.python, env.code_dir / "baselines/m2trec.py",
                                   ["--ckpt_rule", "--skip_test", "--cat_offset", "--checkpoint_dir"])
    if missing:
        raise SystemExit(f"REFUSED: flags missing from the code in {env.code_dir}: {missing}")
    rm = G.load_run_meta(env.code_dir)
    runs = stage1_runs(a.datasets, G.parse_int_list(a.srgnn_seeds), a.include_e5b)
    rep = G.write_tasks(env, rm, runs, a.out, "INDEX_make_e5_tasks.csv")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
