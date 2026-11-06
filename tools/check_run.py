#!/usr/bin/env python3
"""
check_run.py — validate the result JSON of one run (plan v4 step 1.1, protocol.md §1.8).

Checks (FAIL = exit 1; WARN does not fail):
  1. required provenance keys present (catprocl/run_meta.REQUIRED_KEYS)
  2. branch in {legacy, corrected}; branch == corrected  <=>  cat_offset is true
  3. data_hash is 16 hex chars; with --data_dir it equals the hash recomputed on disk
  4. use_amp is a bool; ckpt_rule is a non-empty string
  5. --skip_test runs (flag in JSON, or --skip_test given here): no test metric anywhere
     (no top-level "test" key, no key that starts with "test"/"Test" at any depth)
  6. --expect_branch / --expect_seed / --expect_partition_seed match when given
  7. run_stem matches the stem rebuilt from dataset, method, branch, λ, ρ, σ, p, m
  8. WARN: best_epoch == max_epochs (plan v4 §5); checkpoint file missing;
     commit is dirty or missing
  9. (G2 prep) corrected branch: REQUIRED_KEYS_CORRECTED present (train_commit, data_hash_full,
     vcp, selection); ckpt_rule is the common rule (starts with "corrected:", protocol §1.1.1);
     evaluator_version == tieaware@1.0; use_amp is false (P1-Q6 provisional default);
     sigma == 0 (D1). WARN when the selection patience is not 5.
 10. (G2 prep) VCP runs (JSON vcp == true): skip_test true, partition_seed == "vcp4242",
     and with --data_dir: sessions_test.txt of that directory is empty (plan v4 §8.2)

Usage:
  python tools/check_run.py RUN.json [RUN2.json ...] [--data_dir DIR] [--skip_test]
                            [--expect_branch legacy|corrected] [--json report.json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from catprocl import run_meta  # noqa: E402


def _test_keys(obj, path=""):
    """Every key (at any depth) that names a test metric/section."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if re.match(r"(?i)^test", str(k)):
                out.append(p)
            # the run config may legitimately hold the flag name skip_test; not a metric
            out.extend(_test_keys(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_test_keys(v, f"{path}[{i}]"))
    return out


def check(path: str, data_dir=None, skip_test=False, expect_branch=None,
          expect_seed=None, expect_partition_seed=None) -> dict:
    fails, warns = [], []
    try:
        r = json.load(open(path))
    except Exception as e:
        return {"json": path, "pass": False, "fails": [f"cannot read JSON: {e}"], "warns": []}

    missing = [k for k in run_meta.REQUIRED_KEYS if k not in r]
    if missing:
        fails.append(f"missing keys: {missing}")

    br = r.get("branch")
    if br not in ("legacy", "corrected"):
        fails.append(f"branch={br!r} not in {{legacy, corrected}}")
    if "cat_offset" in r and br in ("legacy", "corrected"):
        if (br == "corrected") != bool(r["cat_offset"]):
            fails.append(f"branch={br} inconsistent with cat_offset={r['cat_offset']}")

    dh = r.get("data_hash")
    if not (isinstance(dh, str) and re.fullmatch(r"[0-9a-f]{16}", dh)):
        fails.append(f"data_hash malformed: {dh!r}")
    elif data_dir:
        disk, _ = run_meta.data_hash(data_dir)
        if disk != dh:
            fails.append(f"data_hash {dh} != on-disk {disk} ({data_dir})")
        if r.get("data_hash_full"):
            disk_full, _ = run_meta.data_hash(data_dir, full=True)
            if disk_full != r["data_hash_full"]:
                fails.append(f"data_hash_full != on-disk ({data_dir})")

    if not isinstance(r.get("use_amp"), bool):
        fails.append(f"use_amp not bool: {r.get('use_amp')!r}")
    cr = r.get("ckpt_rule")
    if not (isinstance(cr, str) and cr):
        fails.append(f"ckpt_rule missing/empty: {cr!r}")
    elif br == "corrected" and not cr.startswith("corrected:"):
        fails.append(f"corrected branch must use the common checkpoint rule (protocol §1.1.1), "
                     f"got ckpt_rule={cr!r}")

    if br == "corrected":
        miss_c = [k for k in run_meta.REQUIRED_KEYS_CORRECTED if k not in r]
        if miss_c:
            fails.append(f"corrected branch: missing keys {miss_c}")
        if r.get("evaluator_version") != "tieaware@1.0":
            fails.append(f"corrected branch: evaluator_version={r.get('evaluator_version')!r} "
                         "!= 'tieaware@1.0'")
        if r.get("use_amp") is not False:
            fails.append(f"corrected branch: use_amp={r.get('use_amp')!r}, expected false "
                         "(P1-Q6 provisional default)")
        if r.get("sigma") not in (0, 0.0):
            fails.append(f"corrected branch: sigma={r.get('sigma')!r}, expected 0 (D1)")
        sel = r.get("selection") or {}
        if isinstance(sel, dict) and sel.get("patience") not in (None, 5):
            warns.append(f"selection patience={sel.get('patience')} (protocol §1.1.1 says 5)")

    if r.get("vcp"):
        if not r.get("skip_test"):
            fails.append("VCP run without skip_test (plan v4 §8.2)")
        if r.get("partition_seed") != run_meta.VCP_PARTITION_SLOT:
            fails.append(f"VCP run: partition_seed={r.get('partition_seed')!r} != "
                         f"{run_meta.VCP_PARTITION_SLOT!r} (P1-Q9 provisional default)")
        if data_dir:
            tf = Path(data_dir).expanduser() / "sessions_test.txt"
            if tf.exists() and tf.stat().st_size != 0:
                fails.append(f"VCP directory has a non-empty sessions_test.txt: {tf}")

    st = bool(r.get("skip_test")) or skip_test
    if skip_test and not r.get("skip_test"):
        fails.append("--skip_test expected but JSON skip_test is not true")
    if st:
        tk = [k for k in _test_keys(r) if not k.endswith("skip_test")]
        if tk:
            fails.append(f"skip_test run contains test keys: {tk[:5]}")
    else:
        if "test" not in r:
            warns.append("non-skip_test run has no 'test' key")

    if expect_branch and br != expect_branch:
        fails.append(f"branch={br} != expected {expect_branch}")
    if expect_seed is not None and r.get("model_seed") != expect_seed:
        fails.append(f"model_seed={r.get('model_seed')} != expected {expect_seed}")
    if expect_partition_seed is not None and str(r.get("partition_seed")) != str(expect_partition_seed):
        fails.append(f"partition_seed={r.get('partition_seed')} != expected {expect_partition_seed}")

    if not missing:
        stem = run_meta.run_stem(r["dataset"], r["method"], r["branch"], r["lambda"], r["rho"],
                                 r["sigma"], r["partition_seed"], r["model_seed"])
        if stem != r["run_stem"]:
            fails.append(f"run_stem {r['run_stem']} != rebuilt {stem}")

    me, be = r.get("max_epochs"), r.get("best_epoch")
    if me is not None and be is not None and be == me:
        warns.append(f"best_epoch == max_epochs ({me}): training may not have converged")
    cp = r.get("checkpoint_path")
    if cp and not Path(cp).exists():
        warns.append(f"checkpoint_path does not exist: {cp}")
    if not cp:
        warns.append("no checkpoint_path recorded")
    cm = r.get("commit")
    if not cm:
        warns.append("commit missing")
    elif cm.endswith("+dirty"):
        warns.append("commit is dirty (uncommitted code)")

    return {"json": path, "pass": not fails, "fails": fails, "warns": warns,
            "branch": br, "skip_test": st, "data_hash": dh}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--data_dir", default=None, help="recompute data_hash on this directory")
    ap.add_argument("--skip_test", action="store_true", help="require a test-free JSON")
    ap.add_argument("--expect_branch", choices=["legacy", "corrected"], default=None)
    ap.add_argument("--expect_seed", type=int, default=None)
    ap.add_argument("--expect_partition_seed", default=None, help="int, or vcp4242 for VCP runs")
    ap.add_argument("--json", default=None, help="write the report as JSON")
    a = ap.parse_args()

    reps = [check(p, a.data_dir, a.skip_test, a.expect_branch, a.expect_seed,
                  a.expect_partition_seed) for p in a.jsons]
    for rp in reps:
        print(f"{'PASS' if rp['pass'] else 'FAIL'}  {rp['json']}")
        for f in rp["fails"]:
            print(f"   FAIL: {f}")
        for w in rp["warns"]:
            print(f"   WARN: {w}")
    if a.json:
        Path(a.json).write_text(json.dumps(reps, indent=2))
    sys.exit(0 if all(rp["pass"] for rp in reps) else 1)


if __name__ == "__main__":
    main()
