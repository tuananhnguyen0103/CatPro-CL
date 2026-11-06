"""Tests for tools/g3/stats_main.py (plan v4 §8.5; protocol v2 draft §2.5).

Hand-computable vectors and scipy cross-checks; the end-to-end test builds synthetic (g3_fake)
E4 JSONs in a temporary directory. CPU only, no real data.
Run: python tools/run_tests.py tests/test_g3_stats.py
"""
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "g3"))

import g3_common as G  # noqa: E402
import stats_main as SM  # noqa: E402
import fake_results as FR  # noqa: E402


def test_all_zero_vector_wilcox_gives_p1():
    for n in (5, 10):
        p, n_nz, _ = SM.wilcoxon_exact_enum([0.0] * n)
        assert p == 1.0 and n_nz == 0
        assert SM.wilcoxon_scipy([0.0] * n, "wilcox") == 1.0


def test_all_zero_vector_pratt_exact_documents_why_wilcox_is_fixed():
    # plan v4 §8.5: with zero_method="pratt" and method="exact" an all-zero vector is "significant"
    assert SM.wilcoxon_scipy([0.0] * 5, "pratt") == 0.0625
    p10 = SM.wilcoxon_scipy([0.0] * 10, "pratt")
    assert p10 == 2 / 1024 and round(p10, 4) == 0.0020


def test_t_interval_matches_scipy():
    rng = np.random.default_rng(1)
    for n in (3, 5, 10):
        for _ in range(20):
            x = rng.normal(2.0, 3.0, n)
            lo, hi = SM.t_interval(x)
            elo, ehi = sps.t.interval(0.95, n - 1, loc=x.mean(), scale=sps.sem(x))
            assert abs(lo - elo) < 1e-12 and abs(hi - ehi) < 1e-12
    # 10 partitions: half-width = 2.262 / sqrt(10) = 0.72 SD (protocol v2 §2.5)
    assert round(float(sps.t.ppf(0.975, 9)) / math.sqrt(10), 2) == 0.72


def test_exact_enumeration_equals_scipy_exact_without_ties():
    rng = np.random.default_rng(7)
    for _ in range(200):
        n = int(rng.integers(5, 11))
        d = rng.normal(0.3, 1.0, n)
        p, n_nz, stat = SM.wilcoxon_exact_enum(d)
        ref = sps.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="exact")
        assert n_nz == n
        assert abs(p - ref.pvalue) < 1e-12
        assert abs(stat - ref.statistic) < 1e-12


def test_protocol_hand_examples():
    # all 10 positive: smallest exact p = 2/1024
    assert SM.wilcoxon_exact_enum(list(range(1, 11)))[0] == 2 / 1024
    # opposite-sign rank sum 3 (ranks 1 and 2 negative): sign vectors with min(W+, W-) <= 3 are
    # {}, {1}, {2}, {3}, {1, 2} on each side -> 10/1024 ~ 0.0098 < 0.05/4 (first Holm step)
    d = [-0.1, -0.2] + list(range(3, 11))
    p, n_nz, stat = SM.wilcoxon_exact_enum(d)
    assert (p, n_nz, stat) == (10 / 1024, 10, 3.0)
    assert p < 0.05 / 4
    # zeros are dropped (wilcox): n = 9 non-zero
    assert SM.wilcoxon_exact_enum([0.0] + list(range(1, 10)))[:2] == (2 / 512, 9)


def test_holm_hand_example():
    # sorted 0.005, 0.01, 0.03, 0.04 -> 4*0.005=0.02, 3*0.01=0.03, 2*0.03=0.06, max(0.06, 1*0.04)
    adj = SM.holm([0.01, 0.04, 0.03, 0.005])
    assert [round(x, 12) for x in adj] == [0.03, 0.06, 0.06, 0.02]
    # 2 * 0.5 = 1.0; the larger p is lifted to the running maximum 1.0
    assert [round(x, 12) for x in SM.holm([0.5, 0.9])] == [1.0, 1.0]


def test_main_family_rows_and_holm():
    rows = SM.main_family({"a": list(range(1, 11)), "b": [-0.1, -0.2] + list(range(3, 11))})
    a, b = rows
    assert a["k_higher"] == 10 and b["k_higher"] == 8 and b["n_lower"] == 2
    assert a["p_exact_enum"] == 2 / 1024 and b["p_exact_enum"] == 10 / 1024
    assert a["holm_p"] == 4 / 1024 and b["holm_p"] == 10 / 1024 and a["holm_m"] == 2
    assert a["mean"] == 5.5 and abs(a["sd"] - math.sqrt(55 / 6)) < 1e-12
    assert a["ties_in_abs_d"] is False


def _lock(path: Path, datasets) -> Path:
    d = {"schema": G.LOCK_SCHEMA, "locked": True, "approved_by": "test", "approval_record": "test",
         "primary_option": "a", "datasets": {}}
    for ds in datasets:
        d["datasets"][ds] = {"e4_catprocl_configs": [
            {"criteria": ["S-Cold"], "lambda": 0.5, "rho": 0.05, "role": "main"},
            {"criteria": ["S-Con90"], "lambda": 0.0, "rho": 0.0, "role": "secondary"}],
            "M2TRec": {"mask_prob": 0.15, "lambda_mask": 0.5}}
    path.write_text(json.dumps(d))
    return path


def _write_e4(root: Path, ds: str, d_pp: list, skip=()):
    """main Cold = 0.20 + d/100, M2TRec Cold = 0.20; Overall: main 0.30, S-Con90 0.45, SR-GNN 0.50."""
    for p in range(1, 11):
        ps, ms = G.partition_seed(p), G.model_seed(p)
        runs = [("A11", 0.5, 0.05, (0.20 + d_pp[p - 1] / 100, 0.30)), ("A11", 0.0, 0.0, (0.10, 0.45)),
                ("M2TRec", 0.5, 0.15, (0.20, 0.25)), ("A1", 0.0, 0.0, (0.0, 0.50))]
        for m, lam, rho, test in runs:
            if (m, p) in skip:
                continue
            FR.write_fake(root, "E4", ds, FR.fake_json(ds, m, lam, rho, ps, ms, test=test))


def test_stats_main_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        lock = _lock(tmp / "lock.json", ["diginetica", "yoochoose"])
        _write_e4(tmp / "res", "diginetica", list(range(1, 11)))
        _write_e4(tmp / "res", "yoochoose", [-0.1, -0.2] + list(range(3, 11)))
        args = ["--results_root", str(tmp / "res"), "--locked_config", str(lock), "--out", str(tmp / "out"),
                "--datasets", "diginetica", "yoochoose", "--allow_fake"]
        assert SM.main(args) == 0
        rows = list(csv.DictReader(open(tmp / "out" / "stats_main.csv")))
        by = {r["dataset"]: r for r in rows}
        assert by["diginetica"]["k_higher"] == "10" and by["yoochoose"]["k_higher"] == "8"
        assert float(by["diginetica"]["p_exact_enum"]) == 2 / 1024
        assert float(by["yoochoose"]["holm_p"]) == 10 / 1024
        assert abs(float(by["diginetica"]["mean"]) - 5.5) < 1e-9
        assert by["diginetica"]["scipy_version"] == scipy.__version__
        assert by["diginetica"]["wilcoxon_zero_method"] == "wilcox"
        sec = list(csv.DictReader(open(tmp / "out" / "stats_secondary.csv")))
        ratio = [r for r in sec if r["dataset"] == "diginetica" and r["unit"] == "ratio" and "S-Con90" in r["comparison"]]
        assert len(ratio) == 1 and abs(float(ratio[0]["mean"]) - 0.9) < 1e-9
        md = (tmp / "out" / "stats_main.md").read_text()
        assert "Higher in 10 of 10 partitions" in md and scipy.__version__ in md
        assert "significantly" not in md.lower()
        # without --allow_fake the synthetic JSONs are refused
        try:
            SM.main(args[:-1])
            raise AssertionError("fake JSONs accepted")
        except SystemExit as e:
            assert "g3_fake" in str(e)


def test_stats_main_refuses_incomplete_family():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        lock = _lock(tmp / "lock.json", ["diginetica"])
        _write_e4(tmp / "res", "diginetica", list(range(1, 11)), skip={("M2TRec", 7)})
        try:
            SM.main(["--results_root", str(tmp / "res"), "--locked_config", str(lock), "--out",
                     str(tmp / "out"), "--datasets", "diginetica", "--allow_fake"])
            raise AssertionError("incomplete family accepted")
        except SystemExit as e:
            assert "incomplete" in str(e) and "[7]" in str(e)
        assert not (tmp / "out").exists()
