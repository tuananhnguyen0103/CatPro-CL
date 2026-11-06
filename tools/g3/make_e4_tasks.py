#!/usr/bin/env python3
"""
make_e4_tasks.py — GPU-queue task files for E4 on the 10 partitions (plan v4 step 3.5)
--------------------------------------------------------------------------------------
From a LOCKED configuration (revision/locked_config.json, schema g3_locked_config@1, locked =
true), writes into a STAGING directory (anything under ~/g1_out is refused), for p = 1..10 and
every dataset, on ~/data/<ds>_unified/cold_20_p{100+p} with model seed 10 + p (protocol v2 §2.4):

  E4          CatPro-CL (A11) at the S-Cold configuration, tuned M2TRec-style fallback, SR-GNN
              (A1)                                                      = 3 × 4 × 10 = 120
  E4-SCon90   CatPro-CL at the S-Con90 configuration when it is feasible and differs from
              S-Cold (both D2 options run the same runs, §2.2.3)        ≤ 40
  E4-LetItGo  only with --include_letitgo, and only when `letitgo.py --help` shows --ckpt_rule
              (the common rule); otherwise the generator refuses        = 40

Final runs: test evaluation ON (no --skip_test), σ = 0, --ckpt_rule corrected, --cat_offset,
use_amp false; output <results_root>/E4/<ds>/<run_stem>/, checkpoint
<ckpt_root>/E4/<ds>/<run_stem>_best.pt. Each task has the same code guard as make_e5_tasks.py,
checks meta.partition_seed == 100 + p and, with --partitions_report (partitions_report.csv of
make_partitions.py), that the 7-file data_hash is the one recorded when the partition was made.

Heuristics (CatPop, SessCat, SR-GNN + CatMean): no task is written; at step 3.7 they come from
revision/g1/E3/e3_category_baselines.py --manifest on the dumps of dump_partition.py (CPU, seconds;
see README.md, "Analyses and E3 heuristics on the partitions").

Usage:
  python tools/g3/make_e4_tasks.py --locked_config revision/locked_config.json \
      --code_dir ~/g1_work/patch --protocol_commit <hash> \
      [--partitions_report revision/g3/partitions/partitions_report.csv] [--include_letitgo] \
      [--out ~/g3_staging/queue]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3_common as G  # noqa: E402


def e4_runs(lock: dict, datasets, partitions, include_letitgo: bool) -> list:
    runs = []
    for p in partitions:
        ps, ms = G.partition_seed(p), G.model_seed(p)
        for ds in datasets:
            d = lock["datasets"][ds]
            m2 = d["M2TRec"]
            for c in d["e4_catprocl_configs"]:
                exp = "E4" if "S-Cold" in c["criteria"] else "E4-SCon90"
                runs.append(G.Run(exp, ds, "A11", float(c["lambda"]), float(c["rho"]), ms, ps, p,
                                  flags={"criteria": "+".join(c["criteria"]), "role": c["role"]}))
            runs.append(G.Run("E4", ds, "M2TRec", float(m2["lambda_mask"]), float(m2["mask_prob"]),
                              ms, ps, p, flags={"role": "tuned M2TRec-style fallback"}))
            runs.append(G.Run("E4", ds, "A1", 0.0, 0.0, ms, ps, p, flags={"role": "SR-GNN"}))
            if include_letitgo:
                runs.append(G.Run("E4-LetItGo", ds, "LetItGo", G.LETITGO_LAMBDA_DELTA, 0.0, ms, ps, p,
                                  flags={"role": "LetItGo (secondary, descriptive)"}))
    return runs


def expected_hashes(path) -> dict:
    out = {}
    if path:
        for r in csv.DictReader(open(path)):
            if r.get("pass") not in ("True", "true", "1"):
                raise SystemExit(f"REFUSED: {path}: partition {r['dataset']} p={r['p']} did not pass its checks")
            if not re.fullmatch(r"[0-9a-f]{16}", r.get("data_hash") or ""):
                raise SystemExit(f"REFUSED: {path}: malformed data_hash {r.get('data_hash')!r}")
            out[(r["dataset"], int(r["partition_seed"]))] = r["data_hash"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    G.add_task_args(ap)
    ap.add_argument("--locked_config", required=True)
    ap.add_argument("--partitions_report", default=None,
                    help="partitions_report.csv of make_partitions.py (embeds the expected data_hash)")
    ap.add_argument("--include_letitgo", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=list(G.DATASETS), choices=list(G.DATASETS))
    ap.add_argument("--partitions", nargs="+", type=int, default=list(range(1, G.N_PARTITIONS + 1)))
    a = ap.parse_args(argv)
    G.staging_dir(a.out)
    lock = G.validate_locked(a.locked_config, require_locked=True, datasets=a.datasets)
    no_m2 = [ds for ds in a.datasets if lock["datasets"][ds].get("M2TRec") is None]
    if no_m2:
        raise SystemExit(f"REFUSED: no tuned M2TRec configuration for {no_m2} in the locked "
                         "configuration (E5b / D4); E4 needs it for the main family")
    env = G.task_env(a, "make_e4_tasks.py")
    missing = G.require_flags(a.python, env.code_dir / "catprocl/train.py",
                              ["--ckpt_rule", "--cat_offset", "--use_amp"])
    missing += G.require_flags(a.python, env.code_dir / "baselines/m2trec.py",
                               ["--ckpt_rule", "--cat_offset", "--checkpoint_dir"])
    if missing:
        raise SystemExit(f"REFUSED: flags missing from the code in {env.code_dir}: {missing}")
    if a.include_letitgo:
        lig = G.require_flags(a.python, env.code_dir / "baselines/letitgo.py",
                              ["--ckpt_rule", "--cat_offset", "--checkpoint_dir"])
        if lig:
            raise SystemExit(f"REFUSED: baselines/letitgo.py in {env.code_dir} has no {lig} "
                             "(`--help`), so LetItGo cannot use the common checkpoint rule "
                             "(protocol v1 §1.1.1, fairness line 4). Rerun without --include_letitgo, "
                             "or after the LetItGo patch is committed.")
    exp_dh = expected_hashes(a.partitions_report)
    if not exp_dh:
        print("WARNING: no --partitions_report; tasks will not compare the partition data_hash.",
              file=sys.stderr)
    runs = e4_runs(lock, a.datasets, a.partitions, a.include_letitgo)
    if exp_dh:
        miss = sorted({(r.ds, r.partition) for r in runs} - set(exp_dh))
        if miss:
            raise SystemExit(f"REFUSED: {a.partitions_report} has no row for {miss[:5]}")
    rep = G.write_tasks(env, G.load_run_meta(env.code_dir), runs, a.out, "INDEX_make_e4_tasks.csv",
                        expect_dh=exp_dh)
    rep["locked_config"] = lock["_path"]
    rep["locked_config_sha256"] = lock["_sha256"]
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
