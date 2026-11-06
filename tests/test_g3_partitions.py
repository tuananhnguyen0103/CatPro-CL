"""Tests for tools/g3/make_partitions.py on tests/fixtures/g3_tiny/ (hand facts in its README.md).

The fixture is copied to a temporary data root as `diginetica_unified/`; split 42 (`cold_20/`)
is made in the copy with the patched cold_start_split.py; then 2 partitions (seeds 101, 102)
are generated and checked. CPU only, no real data.
Run: python tools/run_tests.py tests/test_g3_partitions.py
"""
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "g3"))

import g3_common as G  # noqa: E402
import make_partitions as MP  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "g3_tiny"
DS = "diginetica"


def _setup(tmp: Path) -> Path:
    base = tmp / "data" / G.DATASETS[DS]["data"]
    shutil.copytree(FIX, base)
    (base / "README.md").unlink()
    r = subprocess.run([sys.executable, str(ROOT / "preprocessing/cold_start_split.py"), "--data_dir",
                        str(base), "--ratios", "20", "--seed", "42", "--legacy_dirname"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return base


def _lock(path: Path, locked=True) -> Path:
    path.write_text(json.dumps({
        "schema": G.LOCK_SCHEMA, "locked": locked, "approved_by": "test" if locked else None,
        "approval_record": "test" if locked else None, "primary_option": "a",
        "datasets": {DS: {"e4_catprocl_configs": [{"criteria": ["S-Cold"], "lambda": 0.5, "rho": 0.05,
                                                    "role": "main"}],
                          "M2TRec": {"mask_prob": 0.15, "lambda_mask": 0.5}}}}))
    return path


def _run(tmp: Path, lock: Path, parts=("1", "2")):
    return MP.main(["--locked_config", str(lock), "--report_dir", str(tmp / "rep"), "--datasets", DS,
                    "--partitions", *parts, "--data_root", str(tmp / "data"), "--python", sys.executable])


def _expect_exit(fn, needle):
    try:
        fn()
    except SystemExit as e:
        assert needle in str(e), str(e)
        return
    raise AssertionError("expected SystemExit")


def _rederive(seed: int) -> set:
    """cold_start_split.py sampling with one ratio: one Random(seed), categories in file order."""
    rng = random.Random(seed)
    cold = set()
    for items in json.load(open(FIX / "cat2items.json")).values():
        it = list(items)
        rng.shuffle(it)
        cold.update(it[:max(1, int(len(it) * 20 / 100))])
    return cold


def test_refuses_without_valid_locked_config():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _setup(tmp)
        _expect_exit(lambda: _run(tmp, tmp / "missing.json"), "does not exist")
        _expect_exit(lambda: _run(tmp, _lock(tmp / "draft.json", locked=False)), "locked is not true")
        bad = tmp / "bad.json"
        bad.write_text(json.dumps({"schema": G.LOCK_SCHEMA, "locked": True}))
        _expect_exit(lambda: _run(tmp, bad), "does not parse")
        assert not list((tmp / "data").rglob("cold_20_p*"))


def test_two_partitions_hand_facts_and_overlap():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        base = _setup(tmp)
        assert _run(tmp, _lock(tmp / "lock.json")) == 0
        rows = list(csv.DictReader(open(tmp / "rep" / "partitions_report.csv")))
        assert [r["partition_seed"] for r in rows] == ["101", "102"]
        c42 = set(json.load(open(base / "cold_20" / "meta.json"))["cold_items"])
        test = [list(map(int, l.split())) for l in open(FIX / "sessions_test.txt") if l.strip()]
        for r in rows:
            seed = int(r["partition_seed"])
            assert r["pass"] == "True" and r["model_seed"] == str(seed - 90)
            meta = json.load(open(base / f"cold_20_p{seed}" / "meta.json"))
            cold = set(meta["cold_items"])
            assert cold == _rederive(seed) and len(cold) == 5 and 1 in cold
            assert (r["n_cold_items"], r["n_cats_le9_items"], r["n_items_always_cold"]) == ("5", "3", "1")
            assert abs(float(r["cold_ratio"]) - 5 / 19) < 1e-12
            part_test = [list(map(int, l.split())) for l in open(base / f"cold_20_p{seed}" / "sessions_test.txt")]
            q1 = [s for s in part_test if s[-1] == 1]               # only q1 has target 1
            assert len(q1) == 1 and len(q1[0]) >= 3 and set(q1[0][:-1]) <= {3, 4, 5}
            assert not any(s == [1, 7] for s in part_test)          # q0 always dropped
            assert int(r["n_test_dropped_empty_prefix"]) >= 1
            # overlap with split 42, recomputed here from the definitions
            assert int(r["cold_items_overlap_42"]) == len(cold & c42)
            q = lambda C: {i for i, s in enumerate(test) if any(x not in C for x in s[:-1]) and s[-1] in C}
            assert int(r["cold_queries_overlap_42"]) == len(q(cold) & q(c42))
            assert 1 in q(cold) and 1 in q(c42)                     # q1 is cold everywhere
            assert int(r["n_cold_queries"]) == len(q(cold))
        hashes = list(csv.DictReader(open(tmp / "rep" / "partition_hashes.csv")))
        assert len(hashes) == 2 * 7
        rep = json.load(open(tmp / "rep" / "partitions_report.json"))
        assert rep["all_pass"] is True and len(rep["locked_config_sha256"]) == 64
        # partitions are never regenerated: a second run refuses before writing anything
        before = {p: p.read_bytes() for p in base.rglob("cold_20_p*/*")}
        _expect_exit(lambda: _run(tmp, tmp / "lock.json"), "not empty")
        assert before == {p: p.read_bytes() for p in base.rglob("cold_20_p*/*")}


def test_check_partition_detects_tampering():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        base = _setup(tmp)
        assert _run(tmp, _lock(tmp / "lock.json"), ("1",)) == 0
        rm = G.load_run_meta(ROOT)
        part = base / "cold_20_p101"
        row, _ = MP.check_partition(base, part, base / "cold_20", 101, rm)
        assert row["pass"]
        bad = tmp / "bad_part"
        shutil.copytree(part, bad)
        with open(bad / "sessions_train.txt", "a") as f:
            f.write("1 2\n")                                  # a cold item back in train
        row, _ = MP.check_partition(base, bad, base / "cold_20", 101, rm)
        assert not row["pass"] and not row["check_rule"] and not row["check_no_leak"]


def test_refuses_base_without_session_files():
    # ~/data/retailrocket_unified on the server has no unsplit session files
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        base = _setup(tmp)
        (base / "sessions_train.txt").unlink()
        _expect_exit(lambda: _run(tmp, _lock(tmp / "lock.json")), "lacks")
        assert not list(base.glob("cold_20_p*"))
