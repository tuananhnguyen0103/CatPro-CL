"""Tests for tools/g3/select_e5.py (protocol v2 draft §2.2.4–2.2.6, §2.3) on the hand-computed
fixture tests/fixtures/g3_select/ (expected values derived in its README.md).

Synthetic (g3_fake) VCP JSONs are written to a temporary directory; stage-2 task files go to a
temporary staging directory. CPU only, no real data, no GPU.
Run: python tools/run_tests.py tests/test_g3_select.py
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "g3"))

import g3_common as G  # noqa: E402
import select_e5 as SE  # noqa: E402
import fake_results as FR  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "g3_select" / "values.csv"
DS = "diginetica"
RULES = ["--p2q4_ties", "draft", "--p2q4_few_feasible", "draft"]


def _write_jsons(root: Path, seeds=None, mutate=None):
    for r in csv.DictReader(open(FIX)):
        seed = int(r["seed"])
        if seeds is not None and seed not in seeds and r["method"] != "A1":
            continue
        j = FR.fake_json(DS, r["method"], float(r["lambda"]), float(r["rho"]), G.VCP_SLOT, seed,
                         val=(float(r["val_cold"]), float(r["val_overall"])))
        if mutate:
            mutate(j)
        FR.write_fake(root, "E5b" if r["method"] == "M2TRec" else "E5", DS, j)


def _manifest(tmp: Path) -> Path:
    m = tmp / "manifest.csv"
    m.write_text(",".join(G.MANIFEST_COLUMNS) + "\n")
    return m


def _stage2(tmp: Path, extra=()):
    return SE.main(["stage2", "--results_root", str(tmp / "res"), "--out", str(tmp / "sel"),
                    "--primary", "a", *RULES, "--include_e5b", "--p2q5", "draft",
                    "--datasets", DS, "--allow_fake", "--code_dir", str(ROOT),
                    "--protocol_commit", "abc123", "--expect_head", "0" * 40,
                    "--queue_out", str(tmp / "queue"), "--manifest", str(_manifest(tmp)), *extra])


def _final(tmp: Path, primary="a", extra=()):
    return SE.main(["final", "--results_root", str(tmp / "res"), "--out", str(tmp / f"final_{primary}"),
                    "--primary", primary, *RULES, "--include_e5b", "--p2q5", "draft",
                    "--datasets", DS, "--allow_fake", *extra])


def _expect_exit(fn, *needles):
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        for n in needles:
            assert n in msg, (n, msg)
        return msg
    raise AssertionError("expected SystemExit")


# ─── pure rules ───────────────────────────────────────────────────────────────
def test_rank_stage1_exact_ties_smaller_lambda_then_rho():
    rows = [{"lambda": 0.5, "rho": 0.2, "val_cold": 0.38}, {"lambda": 0.5, "rho": 0.05, "val_cold": 0.38},
            {"lambda": 0.3, "rho": 0.5, "val_cold": 0.38}, {"lambda": 0.5, "rho": 0.5, "val_cold": 0.40}]
    ranked = SE.rank_stage1(rows)
    assert [(r["lambda"], r["rho"]) for r in ranked] == [(0.5, 0.5), (0.3, 0.5), (0.5, 0.05), (0.5, 0.2)]
    top, tie = SE.top_k(ranked)
    assert len(top) == 3 and tie is True
    top2, tie2 = SE.top_k(ranked[:2])
    assert len(top2) == 2 and tie2 is False        # fewer than 3: all of them (P2-Q4 (ii) draft)


def test_near_tie_hand_example():
    c = [{"lambda": 0.5, "rho": 0.5, "cold": [0.40, 0.36, 0.38], "overall": [0.20] * 3},
         {"lambda": 0.3, "rho": 0.5, "cold": [0.38, 0.40, 0.36], "overall": [0.22] * 3},
         {"lambda": 0.5, "rho": 0.05, "cold": [0.38, 0.34, 0.36], "overall": [0.30] * 3}]
    sel = SE.near_tie(c)
    assert abs(sel["s_pooled"] - 0.02) < 1e-12
    assert (sel["leader"]["lambda"], sel["leader"]["rho"]) == (0.3, 0.5)
    assert len(sel["group"]) == 3                    # 0.36 is exactly s below the leader
    assert (sel["selected"]["lambda"], sel["selected"]["rho"]) == (0.5, 0.05)
    # a gap just above s leaves the third candidate out
    c[2]["cold"] = [0.38, 0.34, 0.3599]
    sel = SE.near_tie(c)
    assert len(sel["group"]) == 2 and (sel["selected"]["lambda"], sel["selected"]["rho"]) == (0.3, 0.5)
    # equal Val-Overall inside the group -> smaller lambda, then smaller rho
    eq = [{"lambda": 0.5, "rho": 0.2, "cold": [0.3] * 3, "overall": [0.2] * 3},
          {"lambda": 0.5, "rho": 0.05, "cold": [0.3] * 3, "overall": [0.2] * 3}]
    assert SE.near_tie(eq)["selected"]["rho"] == 0.05
    assert SE.near_tie([]) == {"feasible": False}


def test_pareto_and_ranks():
    pts = [(0.4, 0.2), (0.3, 0.3), (0.3, 0.25), (0.1, 0.5), (0.1, 0.5)]
    assert SE.pareto_flags(pts) == [True, True, False, True, True]
    assert SE.comp_rank([0.4, 0.38, 0.38, 0.07]) == [1, 2, 2, 4]


def test_con90_rescue_when_none_feasible_at_stage1():
    res = {"S-Con90": [], "S-Cold": [(0.5, 0.5), (0.3, 0.05)], "n_feasible_con90": 0}
    by = {(0.5, 0.5): {"lambda": 0.5, "rho": 0.5, "cold": [0.4] * 3, "overall": [0.3] * 3, "stems": []},
          (0.3, 0.05): {"lambda": 0.3, "rho": 0.05, "cold": [0.3] * 3, "overall": [0.46, 0.45, 0.44], "stems": []}}
    out = SE.con90(res, by, 0.45)
    assert out["feasible"] and (out["lambda"], out["rho"]) == (0.3, 0.05)
    assert "P2-Q4 (ii)" in out["pool_origin"]
    by[(0.3, 0.05)]["overall"] = [0.44] * 3
    assert SE.con90(res, by, 0.45)["feasible"] is False


# ─── end to end on the fixture ────────────────────────────────────────────────
def test_stage2_candidates_and_tasks():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _write_jsons(tmp / "res", seeds={42})
        assert _stage2(tmp) == 0
        cj = json.load(open(tmp / "sel" / "stage2_candidates.json"))
        d = cj["datasets"][DS]
        pick = lambda lst: [(x["lambda"], x["rho"]) for x in lst]
        assert pick(d["S-Cold"]) == [(0.5, 0.5), (0.3, 0.5), (0.5, 0.05)]
        assert d["exact_tie_at_cut"]["S-Cold"] is True
        assert pick(d["S-Con90"]) == [(0.01, 0.01), (0.0, 0.0)] and d["n_feasible_con90_stage1"] == 2
        assert len(d["union"]) == 5
        assert [(x["mask_prob"], x["lambda_mask"]) for x in d["M2TRec"]] == [(0.30, 1.0), (0.15, 0.5), (0.30, 0.25)]
        assert d["srgnn_reference"]["threshold_0.90"] == 0.45
        assert cj["primary_option"] == "a" and "P2-Q4 (i)" in cj["rule_variants"]["p2q4_ties"]
        tasks = sorted(p.name for p in (tmp / "queue").glob("*.task"))
        assert len(tasks) == 16
        assert sum(n.startswith("23_g3e5s2_") for n in tasks) == 10
        assert sum(n.startswith("24_g3e5bs2_") for n in tasks) == 6
        assert "23_g3e5s2_diginetica_A11_corrected_l0.01_r0.01_s0.00_pvcp4242_m1.task" in tasks
        assert "24_g3e5bs2_diginetica_M2TRec_corrected_mp0.15_lm0.50_s0.00_pvcp4242_m0.task" in tasks
        table = list(csv.DictReader(open(tmp / "sel" / "stage1_table.csv")))
        assert len(table) == 20 + 9
        # final cannot run before stage 2 exists
        _expect_exit(lambda: _final(tmp), "missing")


def test_final_choice_option_a_and_b():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _write_jsons(tmp / "res")
        assert _stage2(tmp) == 0
        assert _final(tmp, "a", ["--candidates", str(tmp / "sel" / "stage2_candidates.json")]) == 0
        draft = json.load(open(tmp / "final_a" / "locked_config.draft.json"))
        assert draft["locked"] is False and draft["approved_by"] is None
        e = draft["datasets"][DS]
        assert (e["S-Cold"]["lambda"], e["S-Cold"]["rho"]) == (0.5, 0.05)
        assert abs(e["S-Cold"]["s_pooled"] - 0.02) < 1e-12 and len(e["S-Cold"]["near_tie_group"]) == 3
        assert (e["S-Con90"]["lambda"], e["S-Con90"]["rho"]) == (0.0, 0.0)
        assert e["S-Con90"]["dropped_by_3seed_recheck"] == [{"lambda": 0.01, "rho": 0.01}]
        assert (e["M2TRec"]["mask_prob"], e["M2TRec"]["lambda_mask"]) == (0.15, 0.5)
        assert e["main"]["criterion"] == "S-Cold"
        assert e["e4_catprocl_configs"] == [
            {"criteria": ["S-Cold"], "lambda": 0.5, "rho": 0.05, "role": "main"},
            {"criteria": ["S-Con90"], "lambda": 0.0, "rho": 0.0, "role": "secondary"}]
        assert e["on_grid_boundary"] == {"S-Cold": True, "S-Con90": False}   # lambda = 0.5 (§2.2.1)
        # the draft parses as a configuration but is refused as a lock
        G.validate_locked(tmp / "final_a" / "locked_config.draft.json", require_locked=False)
        _expect_exit(lambda: G.validate_locked(tmp / "final_a" / "locked_config.draft.json"), "locked is not true")
        assert not list(tmp.rglob("locked_config.json"))
        stab = list(csv.DictReader(open(tmp / "final_a" / "stability_table.csv")))
        s42 = {(r["lambda"], r["rho"]): r["rank_val_cold"] for r in stab if r["method"] == "A11" and r["seed"] == "42"}
        assert s42 == {("0.5", "0.5"): "1", ("0.3", "0.5"): "2", ("0.5", "0.05"): "2", ("0.01", "0.01"): "4",
                       ("0.0", "0.0"): "5"}
        assert len(stab) == (5 + 3) * 4
        assert _final(tmp, "b") == 0
        eb = json.load(open(tmp / "final_b" / "locked_config.draft.json"))["datasets"][DS]
        assert eb["main"]["criterion"] == "S-Con90" and (eb["main"]["lambda"], eb["main"]["rho"]) == (0.0, 0.0)
        assert [c["role"] for c in eb["e4_catprocl_configs"]] == ["secondary", "main"]


def test_abort_on_test_key_fake_and_dirty_inputs():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)

        def add_test(j):
            if j["method"] == "A11" and j["lambda"] == 0.5 and j["rho"] == 0.5:
                j["test_HR@20"] = 0.1
        _write_jsons(tmp / "res", seeds={42}, mutate=add_test)
        _expect_exit(lambda: _stage2(tmp), "test key")
        assert not (tmp / "sel").exists() and not (tmp / "queue").exists()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _write_jsons(tmp / "res", seeds={42}, mutate=lambda j: j.update(train_commit="a" * 40 + "+dirty"))
        _expect_exit(lambda: _stage2(tmp), "dirty")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _write_jsons(tmp / "res", seeds={42}, mutate=lambda j: j.update(max_epochs=1))
        _expect_exit(lambda: _stage2(tmp), "max_epochs")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _write_jsons(tmp / "res", seeds={42})
        _expect_exit(lambda: SE.main(["final", "--results_root", str(tmp / "res"), "--out", str(tmp / "f"),
                                      "--primary", "a", *RULES, "--datasets", DS]), "g3_fake")
        # a missing stage-1 configuration aborts
        next((tmp / "res").rglob("*l0.30_r0.20*/*.json")).unlink()
        _expect_exit(lambda: _stage2(tmp), "stage-1 run(s) missing")


def test_staging_guard_and_required_primary():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        _write_jsons(tmp / "res", seeds={42})
        _expect_exit(lambda: _stage2(tmp, ["--queue_out", str(Path.home() / "g1_out" / "queue")]),
                     "refusing to write tasks")
        try:
            SE.main(["final", "--results_root", str(tmp / "res"), "--out", str(tmp / "f"), *RULES,
                     "--datasets", DS, "--allow_fake"])
            raise AssertionError("--primary not required")
        except SystemExit as e:
            assert e.code == 2
