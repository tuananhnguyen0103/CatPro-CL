#!/usr/bin/env python3
"""
make_partitions.py — the 10 new cold partitions, after the lock (plan v4 step 3.4; protocol v2 §2.4)
----------------------------------------------------------------------------------------------------
REFUSES to run unless --locked_config exists and parses as a locked configuration (schema
g3_locked_config@1 with locked = true, approved_by, approval_record): partitions are generated
only after the configuration is locked (CLAUDE.md §5.1).

For every dataset and p in --partitions (default 1..10), calls the patched
  preprocessing/cold_start_split.py --data_dir <data_root>/<ds>_unified --ratios 20 --seed 100+p
which writes <ds>_unified/cold_20_p{100+p}/ and refuses a non-empty directory. Before anything
is written, a preflight checks every dataset (the 7 unified base files exist, split 42
`cold_20/meta.json` exists, no target directory is non-empty) and aborts on any problem.
Note: on the server ~/data/retailrocket_unified/ has no base session files (only cold_20/,
vcp/, filter/), so RetailRocket is refused until the base is rebuilt.

Checks per partition (all must pass; the partitions are never modified afterwards):
  meta      partition_seed = 100+p, cold_ratio = 20, n_cold_items = |C|
  per_cat   every non-empty category c has exactly max(1, int(|c| * 20 / 100)) cold items
            (cold_start_split.py rule; categories with <= 9 items have exactly 1)
  rule      the 3 session files equal the documented rule applied to the base files
            (train/val: C removed everywhere, sessions < 2 dropped; test: C removed from the
            prefix, target kept, sessions with an empty prefix dropped)
  no_leak   no cold item anywhere in train or val, none in a test prefix
  cold_q    at least one test query has a cold target
Reported: cold ratio, test and cold-query counts, overlap with split 42 (cold items: |C_p ∩ C_42|,
share of C_p, Jaccard; cold queries, identified by their position in the base test file:
|Q_p ∩ Q_42| and share of Q_p), sha256 of each of the 7 files, run_meta.data_hash (16 and 64 hex),
sha256 of the sorted cold-item list, sha256 of the locked configuration.

Outputs (--report_dir): partitions_report.csv, partition_hashes.csv, partitions_report.json,
logs/<ds>_p<seed>.log. Exit 1 when any check fails.

Usage:
  python tools/g3/make_partitions.py --locked_config revision/locked_config.json \
      --report_dir revision/g3/partitions [--datasets diginetica yoochoose cellphones] \
      [--partitions 1 2 ... 10] [--data_root ~/data] [--code_dir <checkout>]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3_common as G  # noqa: E402

RATIO = 20


def load_sessions(p) -> list:
    with open(p) as f:
        return [list(map(int, line.split())) for line in f if line.strip()]


def apply_rule(sessions, cold: set, split: str) -> list:
    """cold_start_split.py::apply_cold_to_sessions, restated for an independent check."""
    out = []
    for s in sessions:
        if split == "test":
            prefix = [i for i in s[:-1] if i not in cold]
            if prefix:
                out.append(prefix + [s[-1]])
        else:
            f = [i for i in s if i not in cold]
            if len(f) >= 2:
                out.append(f)
    return out


def query_sets(test_base, cold: set) -> tuple[set, set]:
    """(kept, cold) query ids = positions in the base test file."""
    kept, cq = set(), set()
    for i, s in enumerate(test_base):
        if any(x not in cold for x in s[:-1]):
            kept.add(i)
            if s[-1] in cold:
                cq.add(i)
    return kept, cq


def n_cold_for(n: int) -> int:
    return max(1, int(n * RATIO / 100))


def check_partition(base: Path, part: Path, split42: Path, pseed: int, run_meta) -> tuple:
    meta = json.load(open(part / "meta.json"))
    cold = set(int(i) for i in meta["cold_items"])
    cat2items = {c: [int(i) for i in v] for c, v in json.load(open(base / "cat2items.json")).items()}
    n_items = int(meta["n_items"])
    base_s = {k: load_sessions(base / f"sessions_{k}.txt") for k in ("train", "val", "test")}
    part_s = {k: load_sessions(part / f"sessions_{k}.txt") for k in ("train", "val", "test")}
    checks = {}
    checks["meta"] = (meta.get("partition_seed") == pseed and meta.get("cold_ratio") == RATIO
                      and meta.get("n_cold_items") == len(cold))
    per_cat = all(len(cold & set(v)) == n_cold_for(len(v)) for v in cat2items.values() if v)
    all_items = {i for v in cat2items.values() for i in v}
    checks["per_cat"] = per_cat and cold <= all_items
    checks["rule"] = all(part_s[k] == apply_rule(base_s[k], cold, k) for k in part_s)
    leak = {i for k in ("train", "val") for s in part_s[k] for i in s} | \
           {i for s in part_s["test"] for i in s[:-1]}
    checks["no_leak"] = not (leak & cold)
    n_cold_q = sum(1 for s in part_s["test"] if s[-1] in cold)
    checks["cold_q"] = n_cold_q > 0
    c42 = set(int(i) for i in json.load(open(split42 / "meta.json"))["cold_items"])
    kept_p, cq_p = query_sets(base_s["test"], cold)
    kept_42, cq_42 = query_sets(base_s["test"], c42)
    files = {f: G.sha256_file(part / f) for f in run_meta.DATA_FILES}
    sizes = [len(v) for v in cat2items.values() if v]
    row = {"partition_seed": pseed, "dir": str(part), "n_items": n_items, "n_cats": len(sizes),
           "n_cold_items": len(cold), "cold_ratio": len(cold) / n_items,
           "n_cats_le9_items": sum(1 for n in sizes if n <= 9),
           "n_items_always_cold": sum(1 for n in sizes if n == 1),
           "n_train": len(part_s["train"]), "n_val": len(part_s["val"]), "n_test": len(part_s["test"]),
           "n_cold_queries": n_cold_q, "n_test_dropped_empty_prefix": len(base_s["test"]) - len(kept_p),
           "cold_items_overlap_42": len(cold & c42), "cold_items_share_in_42": len(cold & c42) / len(cold),
           "cold_items_jaccard_42": len(cold & c42) / len(cold | c42),
           "cold_queries_overlap_42": len(cq_p & cq_42),
           "cold_queries_share_in_42": (len(cq_p & cq_42) / len(cq_p)) if cq_p else float("nan"),
           "test_queries_kept_in_both": len(kept_p & kept_42),
           "cold_items_sha256": hashlib.sha256("\n".join(map(str, sorted(cold))).encode()).hexdigest(),
           "data_hash": run_meta.data_hash(str(part))[0],
           "data_hash_full": run_meta.data_hash(str(part), full=True)[0],
           **{f"check_{k}": v for k, v in checks.items()}}
    row["pass"] = all(checks.values())
    return row, files


def preflight(a, datasets) -> list:
    errs = []
    for ds in datasets:
        base = Path(a.data_root).expanduser() / G.DATASETS[ds]["data"]
        miss = [f for f in G.load_run_meta(a.code_dir).DATA_FILES if not (base / f).is_file()]
        if miss:
            errs.append(f"{ds}: unified base {base} lacks {miss} (cold_start_split.py needs the "
                        "unsplit 7 files)")
        if not (base / "cold_20" / "meta.json").is_file():
            errs.append(f"{ds}: split-42 {base / 'cold_20' / 'meta.json'} missing (overlap report)")
        for p in a.partitions:
            od = base / f"cold_{RATIO}_p{G.partition_seed(p)}"
            if od.is_dir() and any(od.iterdir()):
                errs.append(f"{ds}: {od} exists and is not empty (partitions are never regenerated)")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--locked_config", required=True)
    ap.add_argument("--report_dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(G.DATASETS), choices=list(G.DATASETS))
    ap.add_argument("--partitions", nargs="+", type=int, default=list(range(1, G.N_PARTITIONS + 1)))
    ap.add_argument("--data_root", default=str(G.DEFAULT_DATA_ROOT))
    ap.add_argument("--code_dir", default=str(G.REPO_ROOT), help="checkout whose cold_start_split.py runs")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    lock = G.validate_locked(a.locked_config, require_locked=True)
    if any(not 1 <= p <= G.N_PARTITIONS for p in a.partitions):
        ap.error(f"--partitions must lie in 1..{G.N_PARTITIONS}")
    errs = preflight(a, a.datasets)
    if errs:
        raise SystemExit("REFUSED (nothing written):\n  " + "\n  ".join(errs))
    rm = G.load_run_meta(a.code_dir)
    rep_dir = Path(a.report_dir)
    (rep_dir / "logs").mkdir(parents=True, exist_ok=True)
    split = Path(a.code_dir) / "preprocessing" / "cold_start_split.py"
    rows, hashes = [], []
    for ds in a.datasets:
        base = Path(a.data_root).expanduser() / G.DATASETS[ds]["data"]
        for p in a.partitions:
            ps = G.partition_seed(p)
            cmd = [a.python, str(split), "--data_dir", str(base), "--ratios", str(RATIO), "--seed", str(ps)]
            log = rep_dir / "logs" / f"{ds}_p{ps}.log"
            with open(log, "w") as f:
                f.write("$ " + " ".join(cmd) + "\n")
                f.flush()
                rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}).returncode
            if rc != 0:
                raise SystemExit(f"cold_start_split.py failed for {ds} p={p} (rc={rc}); see {log}")
            row, files = check_partition(base, base / f"cold_{RATIO}_p{ps}", base / "cold_20", ps, rm)
            rows.append({"dataset": ds, "p": p, "model_seed": G.model_seed(p), **row})
            hashes += [{"dataset": ds, "partition_seed": ps, "file": k, "sha256": v} for k, v in files.items()]
            print(f"{ds} p={p} seed={ps}: {'PASS' if row['pass'] else 'FAIL'} "
                  f"cold={row['n_cold_items']} cold_queries={row['n_cold_queries']}")
    for name, data in (("partitions_report.csv", rows), ("partition_hashes.csv", hashes)):
        with open(rep_dir / name, "w", newline="") as f:
            w = csv.DictWriter(f, list(data[0]))
            w.writeheader()
            w.writerows(data)
    meta = {"generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool": "tools/g3/make_partitions.py", "locked_config": lock["_path"],
            "locked_config_sha256": lock["_sha256"], "code_dir": str(a.code_dir),
            "code_commit": G.git_head(a.code_dir), "code_dirty": G.git_dirty(a.code_dir),
            "cold_start_split_sha256": G.sha256_file(split),
            "ratio": RATIO, "partitions": a.partitions, "datasets": a.datasets,
            "all_pass": all(r["pass"] for r in rows), "rows": rows}
    (rep_dir / "partitions_report.json").write_text(json.dumps(meta, indent=1))
    print(f"report: {rep_dir / 'partitions_report.csv'} | all checks pass: {meta['all_pass']}")
    return 0 if meta["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
