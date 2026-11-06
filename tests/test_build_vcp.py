"""Tests for preprocessing/build_vcp.py on the hand-computed fixture tests/fixtures/vcp_tiny/.

Every expected value below is derived in tests/fixtures/vcp_tiny/README.md.
Run: python tools/run_tests.py tests/test_build_vcp.py   (or python -m pytest -q)
CPU only, no real data.
"""
import json
import os
import random
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from preprocessing import build_vcp as B  # noqa: E402

FIX = Path(__file__).resolve().parent / "fixtures" / "vcp_tiny"
C_TEST = {3, 5, 26, 28}
C_VAL = {1, 7, 15}


def _copy_fixture(tmp: Path) -> Path:
    src = tmp / "cold_20"
    shutil.copytree(FIX, src)
    (src / "README.md").unlink()
    return src


def _read(p):
    return [list(map(int, l.split())) for l in open(p) if l.strip()]


def test_n_val_for_hand_values():
    assert [B.n_val_for(m) for m in (0, 1, 2, 9, 10, 19, 20, 25, 99, 100)] == \
        [0, 0, 1, 1, 1, 1, 2, 2, 9, 10]
    assert B.n_val_for(3, Fraction(1, 2)) == 1


def test_selection_pinned_and_rederived():
    item2cat = {int(k): v for k, v in json.load(open(FIX / "item2cat.json")).items()}
    train = _read(FIX / "sessions_train.txt")
    by_cat, no_cat = B.train_items_by_category(train, item2cat, C_TEST)
    assert no_cat == []
    assert {c: len(v) for c, v in by_cat.items()} == {0: 2, 1: 1, 2: 20}
    c_val, rec = B.select_c_val(by_cat, item2cat.values(), seed=4242)
    assert c_val == C_VAL                                     # pinned (README)
    assert [(r["cat"], r["m_c"], r["n_c"]) for r in rec] == [(0, 2, 1), (1, 1, 0), (2, 20, 2), (3, 0, 0)]
    # re-derive with the documented algorithm
    rng = random.Random(4242)
    a = [1, 2]; rng.shuffle(a)
    b = list(range(6, 26)); rng.shuffle(b)
    assert set(a[:1]) | set(b[:2]) == C_VAL
    # another seed gives a selection of the same sizes, inside the candidates
    c2, rec2 = B.select_c_val(by_cat, item2cat.values(), seed=7)
    assert [r["n_c"] for r in rec2] == [1, 0, 2, 0] and c2 <= set(by_cat[0]) | set(by_cat[2])


def test_apply_rules_hand_values():
    train = _read(FIX / "sessions_train.txt")
    val = _read(FIX / "sessions_val.txt")
    tv, nd = B.apply_train(train, C_TEST, C_VAL)
    assert tv == [[2, 4, 6], [6, 8, 9], [10, 11, 12, 13, 14], [16, 17, 18],
                  [19, 20, 21, 22, 23, 24, 25], [4, 2]] and nd == 2
    vv, drop = B.apply_val(val, C_TEST, C_VAL)
    assert vv == [[2, 4, 1], [2, 7], [4, 6], [27, 8], [9, 10], [2, 27]]
    assert drop == {"dropped_ctest_lt2": 1, "dropped_empty_prefix": 1}
    assert sum(1 for s in vv if s[-1] in C_VAL) == 2


def test_build_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src = _copy_fixture(tmp)
        before = B.dir_hash(str(src))
        out = tmp / "vcp"
        r = B.build(str(src), str(out))
        assert B.dir_hash(str(src)) == before                    # source untouched
        assert (out / "sessions_test.txt").stat().st_size == 0
        assert _read(out / "sessions_train.txt")[0] == [2, 4, 6]
        assert len(_read(out / "sessions_val.txt")) == 6
        for n in B.COPIED:                                       # byte-identical copies
            assert (out / n).read_bytes() == (src / n).read_bytes()
        m = json.load(open(out / "meta.json"))
        assert m["cold_items"] == [1, 3, 5, 7, 15, 26, 28] and m["n_cold_items"] == 7
        assert (m["n_train"], m["n_val"], m["n_test"]) == (6, 6, 0)
        assert m["partition_seed"] == "vcp4242"
        assert m["vcp"]["c_val_items"] == [1, 7, 15] and m["vcp"]["seed"] == 4242
        assert m["vcp"]["source_data_hash"] == before[0]
        assert m["n_items"] == 28 and m["dataset"] == "vcptiny"
        assert r["n_c_val"] == 3 and r["n_categories_m_lt_2"] == 2
        assert r["vcp"]["n_val_cold_queries"] == 2 and r["vcp"]["n_val_warm_queries"] == 4
        assert r["vcp"]["n_val_dropped_empty_prefix"] == 1 and r["vcp"]["n_val_dropped_ctest_lt2"] == 1
        assert abs(r["share_catalogue_designated_cold_vcp"] - 7 / 28) < 1e-15
        assert abs(r["share_catalogue_absent_from_train_split42"] - 5 / 28) < 1e-15
        assert abs(r["share_catalogue_absent_from_train_vcp"] - 8 / 28) < 1e-15
        assert all(r["checks"].values())
        assert r["data_hash"] == B.dir_hash(str(out))[0]
        assert set(r["files_sha256"]) == set(B.SEVEN_FILES)
        # loaders see the VCP partition slot and the VCP flag
        from catprocl import run_meta
        assert run_meta.infer_partition_seed(str(out)) == "vcp4242"
        assert run_meta.is_vcp_dir(str(out)) and not run_meta.is_vcp_dir(str(src))
        assert run_meta.data_hash(str(out))[0] == r["data_hash"]
        # never overwrite, never write inside the source
        for bad in (out, src / "vcp"):
            if bad == out:
                (out / "x").write_text("")
            try:
                B.build(str(src), str(bad))
                raise AssertionError("build did not refuse")
            except SystemExit:
                pass
        assert not (src / "vcp").exists()


def test_build_graphs_reads_vcp():
    """build_graphs / data_loader accept the VCP directory (empty test split)."""
    from preprocessing.build_graphs import build_and_cache
    from catprocl.data_loader import get_dataloaders
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src = _copy_fixture(tmp)
        out = tmp / "vcp"
        B.build(str(src), str(out))
        build_and_cache(str(out), str(out / "cache"), n_workers=1)
        tr, va, te, d = get_dataloaders(str(out), batch_size=4, num_workers=0, pin_memory=False,
                                        cat_offset=True)
        assert (len(tr.dataset), len(va.dataset), len(te.dataset)) == (6, 6, 0)
        assert d["cold_items"] == {1, 3, 5, 7, 15, 26, 28}
        assert d["cat_offset_applied"] and min(d["item2cat"].values()) == 1
        # prototypes are initialised from non-cold items only: C_val excluded
        assert 1 not in d["cat2items_warm"][1] and 7 not in d["cat2items_warm"][3]
