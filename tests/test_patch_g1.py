"""CPU-only tests for the plan v4 step-1.1 patch (no GPU, no real data).

Run: python -m pytest -q tests/test_patch_g1.py   (or: python tests/test_patch_g1.py)
"""
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def test_imports_s5():
    # S5: these imports failed at d81d8b7 (catprocl.kmeans_bank / catprocl.prototype_bank_v2)
    import catprocl.losses as L
    import catprocl.ablation.losses_v2  # noqa: F401
    import catprocl.ablation.losses_a9  # noqa: F401
    from catprocl.ablation.kmeans_bank import KMeansPrototypeBank
    # isinstance checks in losses.py must see the SAME class train.py uses
    assert L.KMeansPrototypeBank is KMeansPrototypeBank


def test_train_help_exits_0():
    r = subprocess.run([sys.executable, str(ROOT / "catprocl/train.py"), "--help"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for flag in ("--cat_offset", "--skip_test", "--deterministic", "--partition_seed"):
        assert flag in r.stdout


def test_run_stem_and_partition_seed():
    from catprocl import run_meta as M
    assert M.run_stem("retailrocket", "A11", "legacy", 0.5, 0.05, 0.05, 42, 0) == \
        "retailrocket_A11_legacy_l0.50_r0.05_s0.05_p42_m0"
    assert M.infer_partition_seed("~/data/x_unified/cold_20") == 42
    assert M.infer_partition_seed("~/data/x_unified/cold_20_p7/") == 7
    assert M.infer_partition_seed("~/data/x_unified/cold_20_p7", 3) == 3


def test_yoochoose_stable_cat_id():
    sys.path.insert(0, str(ROOT / "preprocessing"))
    import preprocess_yoochoose as P
    assert P.stable_str_cat_id("S") == 397763          # fixed, independent of PYTHONHASHSEED
    assert not (0 <= P.stable_str_cat_id("S") <= 12)   # G0 audit S7 condition for identical output


def _fake_cache(tmp, item2cat, n_cats):
    cache = Path(tmp) / "cache"
    cache.mkdir()
    for n in ("train_graphs.pkl", "val_graphs.pkl", "test_graphs.pkl"):
        pickle.dump([{}], open(cache / n, "wb"))   # one dummy graph (never iterated)
    json.dump({"n_items": len(item2cat), "n_cats": n_cats, "cold_items": [1],
               "n_cold": 1, "item2cat": {str(k): v for k, v in item2cat.items()}},
              open(cache / "cache_meta.json", "w"))


def test_cat_offset():
    from catprocl.data_loader import get_dataloaders
    with tempfile.TemporaryDirectory() as t:
        _fake_cache(t, {1: 0, 2: 1, 3: 2}, n_cats=3)        # RR-like, 0-based
        *_, d = get_dataloaders(t, num_workers=0, pin_memory=False)
        assert d["item2cat"] == {1: 0, 2: 1, 3: 2} and not d["cat_offset_applied"]
        *_, d = get_dataloaders(t, num_workers=0, pin_memory=False, cat_offset=True)
        assert d["item2cat"] == {1: 1, 2: 2, 3: 3} and d["cat_offset_applied"]
        assert d["cat2items_warm"] == {2: [2], 3: [3]}      # built AFTER the shift
    with tempfile.TemporaryDirectory() as t:
        _fake_cache(t, {1: 1, 2: 2, 3: 3}, n_cats=3)        # already 1-based: no shift
        *_, d = get_dataloaders(t, num_workers=0, pin_memory=False, cat_offset=True)
        assert d["item2cat"] == {1: 1, 2: 2, 3: 3} and not d["cat_offset_applied"]
    with tempfile.TemporaryDirectory() as t:
        _fake_cache(t, {1: 0, 2: 3, 3: 3}, n_cats=3)        # shift → 4 > n_cats: guard
        try:
            get_dataloaders(t, num_workers=0, pin_memory=False, cat_offset=True)
            raise AssertionError("guard did not fire")
        except ValueError as e:
            assert "guard failed" in str(e)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
