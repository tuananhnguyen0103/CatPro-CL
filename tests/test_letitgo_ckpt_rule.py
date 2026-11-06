"""CPU tests of --ckpt_rule {legacy,corrected} in baselines/letitgo.py, on tests/fixtures/vcp_tiny/
and the VCP built from it (same set-up as the M2TRec tests in tests/test_ckpt_rule_integration.py).

  1. Default = legacy rule: same training trajectory and the same best_epoch / test / config as the
     d81d8b7 script (git show); legacy ckpt_rule and evaluator strings; no corrected-only key.
     Guards: corrected rule without --cat_offset, VCP directory without --skip_test.
  2. Corrected rule on the VCP with --skip_test: no test key at any depth, provenance and run stem,
     tools/check_run.py passes. The delta of every cold item is non-zero but bit-identical within a
     category (plan v4 S12), so the per-category cold vector is broadcast exactly.
  3. Corrected rule picks the epoch the rule says: the selection value is replaced by a fixed
     sequence (patched evaluation.ckpt_rule.selection_metrics, real model otherwise); strict
     improvement, patience, and the saved state is the one of the selected epoch (score fingerprint).
  4. Corrected rule without --skip_test (split-42-like directory): tie-aware test metrics written.
No GPU (CUDA hidden), no real data. Takes ~30 s.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIX = Path(__file__).resolve().parent / "fixtures" / "vcp_tiny"
SCRIPT = ROOT / "baselines" / "letitgo.py"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0"}
TINY = ["--dataset", "vcptiny", "--d", "8", "--batch_size", "4"]
COLD_VCP = (1, 3, 5, 7, 15, 26, 28)     # C_val ∪ C_test of the fixture VCP (fixture README)

# Selection values fed to the corrected rule (patience 3). Strict improvement over the running best:
#   ep 1 0.20 best | 2 0.50 best | 3 0.50 tie (1) | 4 0.60 best | 5 0.60 tie (1) | 6 0.55 (2)
#   | 7 0.60 tie (3) -> early stop at epoch 7; selected epoch 4; 0.90 at epoch 8 is never reached.
SEQ = [0.20, 0.50, 0.50, 0.60, 0.60, 0.55, 0.60, 0.90, 0.90, 0.90]
SEQ_BEST_EPOCH, SEQ_LAST_EPOCH = 4, 7

# Runs letitgo.py as __main__ with selection_metrics wrapped: the real pass is computed, its HR@20
# replaced by the next value of SEQ, and a fingerprint (sum of every scored row) printed per epoch.
DRIVER = r"""
import runpy, sys
import torch
root, seq, argv = sys.argv[1], [float(x) for x in sys.argv[2].split(",")], sys.argv[3:]
sys.path.insert(0, root)
from evaluation import ckpt_rule as CR
real = CR.selection_metrics
def fake(score_fn, *a, **k):
    acc = []
    def sf(b):
        s = score_fn(b)
        acc.append(float(s.double().sum()))
        return s
    m = real(sf, *a, **k)
    print("FINGERPRINT", repr(sum(acc)))
    m["HR@20"] = seq.pop(0)
    return m
CR.selection_metrics = fake
sys.argv = [root + "/baselines/letitgo.py"] + argv
runpy.run_path(sys.argv[0], run_name="__main__")
"""


def _setup(tmp: Path):
    from preprocessing import build_vcp as B
    from preprocessing.build_graphs import build_and_cache
    src = tmp / "cold_20"
    shutil.copytree(FIX, src)
    (src / "README.md").unlink()
    vcp = tmp / "vcp"
    B.build(str(src), str(vcp))
    for d in (src, vcp):
        build_and_cache(str(d), str(d / "cache"), n_workers=1)
    return src, vcp


def _run(args, env=ENV):
    return subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True,
                          env=env, cwd=str(ROOT), timeout=600)


def _ok(r):
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


def _one_json(d: Path):
    (p,) = sorted(d.glob("*.json"))
    return p, json.load(open(p))


def _epoch_lines(stdout: str):
    """'Ep  N | loss=... | val HR@20=...' without the timing field."""
    return re.findall(r"^(Ep\s*\d+ \| loss=\S+ \| val HR@20=\S+) \|", stdout, flags=re.M)


def _load_letitgo():
    spec = importlib.util.spec_from_file_location("letitgo_under_test", str(SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model_from_ckpt(ckpt_path, n_items=28, n_cats=4, d=8):
    import torch
    L = _load_letitgo()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = L.LetItGoModel(n_items=n_items, n_cats=n_cats,
                           item2cat_t=torch.zeros(n_items + 1, dtype=torch.long), d=d)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def test_guards_and_legacy_default_matches_d81d8b7():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp = _setup(tmp)
        # corrected rule without --cat_offset
        r = _run([SCRIPT, "--data_dir", vcp, "--output_dir", tmp / "g1", *TINY, "--epochs", "1",
                  "--skip_test", "--ckpt_rule", "corrected"])
        assert r.returncode != 0 and "corrected-branch runs only" in (r.stdout + r.stderr)
        # VCP directory without --skip_test (any rule)
        r = _run([SCRIPT, "--data_dir", vcp, "--output_dir", tmp / "g2", *TINY, "--epochs", "1",
                  "--cat_offset", "--ckpt_rule", "corrected"])
        assert r.returncode != 0 and "--skip_test is required" in (r.stdout + r.stderr)
        assert not (tmp / "g1").exists() and not (tmp / "g2").exists()

        # default = legacy rule on the split-42-like directory
        common = ["--data_dir", src, *TINY, "--epochs", "3", "--lr", "0.01"]
        new = _ok(_run([SCRIPT, *common, "--output_dir", tmp / "new"]))
        _, j = _one_json(tmp / "new")
        from catprocl import run_meta
        assert j["ckpt_rule"] == run_meta.CKPT_RULES["letitgo"] and "test" in j
        assert j["evaluator_version"].startswith("legacy_index_order_topk")
        assert j["branch"] == "legacy" and j["partition_seed"] == 42 and j["vcp"] is False
        assert j["run_stem"] == "vcptiny_LetItGo_legacy_l0.01_r0.00_s0.00_p42_m42"
        for k in ("selection", "val_at_best", "val_at_best_npz", "cold_vector", "epoch_logs"):
            assert k not in j, k
        assert "ckpt_rule=legacy" in new.stdout and "[ckpt_rule]" not in new.stdout

        # same numbers as the submitted script (d81d8b7), run against the same data loader
        g = subprocess.run(["git", "-C", str(ROOT), "show", "d81d8b7:baselines/letitgo.py"],
                           capture_output=True, text=True)
        if g.returncode != 0:
            raise unittest.SkipTest("git show d81d8b7 unavailable: " + g.stderr.strip())
        orig = tmp / "orig" / "letitgo_d81d8b7.py"
        orig.parent.mkdir()
        orig.write_text(g.stdout, encoding="utf-8")
        old = _ok(_run([orig, *common, "--output_dir", tmp / "old"],
                       env={**ENV, "PYTHONPATH": str(ROOT)}))
        _, jo = _one_json(tmp / "old")
        assert _epoch_lines(new.stdout) == _epoch_lines(old.stdout) and len(_epoch_lines(old.stdout)) == 3
        for k in ("best_epoch", "test", "config"):
            assert j[k] == jo[k], k


def test_corrected_vcp_skip_test_end_to_end():
    import torch
    from evaluation import ckpt_rule as CR
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp = _setup(tmp)
        r = _ok(_run([SCRIPT, "--data_dir", vcp, "--output_dir", tmp / "res", *TINY, "--epochs", "2",
                      "--checkpoint_dir", tmp / "ck", "--cat_offset", "--skip_test",
                      "--ckpt_rule", "corrected"]))
        assert "[cat_offset] requested | min_cat_before=0 | applied=True | range check 1..4: PASS" in r.stdout
        assert "--skip_test: test metrics NOT computed." in r.stdout and "TEST RESULTS" not in r.stdout
        p, j = _one_json(tmp / "res")
        assert "test" not in j and j["skip_test"] is True and j["vcp"] is True
        assert j["branch"] == "corrected" and j["ckpt_rule"] == CR.corrected_rule_id(5)
        assert j["evaluator_version"] == "tieaware@1.0" and j["use_amp"] is False
        assert (j["lambda"], j["rho"], j["sigma"]) == (0.01, 0.0, 0.0)
        assert j["partition_seed"] == "vcp4242"
        assert j["run_stem"] == "vcptiny_LetItGo_corrected_l0.01_r0.00_s0.00_pvcp4242_m42"
        assert j["train_commit"] == j["commit"] and len(j["data_hash_full"]) == 64
        sel = j["selection"]
        assert sel["n_queries"] == 4 and sel["n_candidates"] == 28 - 7 and sel["patience"] == 5
        assert 1 <= sel["best_epoch"] == j["best_epoch"] <= 2 and sel["best_value"] == j["best_val"]["HR@20"]
        v = j["val_at_best"]
        assert (v["n_overall"], v["n_cold"], v["n_warm"], v["n_candidates"]) == (6, 2, 4, 28)
        assert v["n_cold_broadcast_columns"] == 7 and v["sigma"] == 0.0
        assert j["cold_vector"]["max_abs_dev_cold_rows"] == 0.0
        assert len(j["epoch_logs"]) == 2
        assert all(k.startswith("valsel_") or k in ("epoch", "loss", "epoch_time_s", "eval_time_s")
                   for e in j["epoch_logs"] for k in e)
        assert Path(j["val_at_best_npz"]).name == j["run_stem"] + "_val.npz"
        assert Path(j["checkpoint_path"]).name == j["run_stem"] + "_best.pt"
        ck = _run([ROOT / "tools/check_run.py", p, "--data_dir", vcp, "--skip_test",
                   "--expect_branch", "corrected", "--expect_partition_seed", "vcp4242"])
        assert ck.returncode == 0, ck.stdout
        # S12: cold deltas are trained (non-zero) but identical within a category
        model, ckpt = _model_from_ckpt(j["checkpoint_path"])
        assert ckpt["epoch"] == j["best_epoch"]
        delta, i2c = model.item_delta.weight.detach(), model.item2cat_t
        assert all(float(delta[i].abs().max()) > 0 for i in COLD_VCP)
        for i in COLD_VCP:
            for k in COLD_VCP:
                if int(i2c[i]) == int(i2c[k]):
                    assert torch.equal(delta[i], delta[k]), (i, k)
        assert sorted({int(i2c[i]) for i in COLD_VCP}) == [1, 2, 3, 4]   # 0-based ids shifted


def test_corrected_rule_selects_epoch_from_sequence():
    from catprocl.data_loader import get_dataloaders
    from evaluation import ckpt_rule as CR
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp = _setup(tmp)
        r = _ok(_run(["-c", DRIVER, ROOT, ",".join(map(str, SEQ)),
                      "--data_dir", vcp, "--output_dir", tmp / "res", *TINY, "--epochs", "10",
                      "--lr", "0.01", "--patience", "3", "--checkpoint_dir", tmp / "ck",
                      "--cat_offset", "--skip_test", "--ckpt_rule", "corrected"]))
        fps = [float(x) for x in re.findall(r"^FINGERPRINT (\S+)$", r.stdout, flags=re.M)]
        assert len(fps) == SEQ_LAST_EPOCH and len(set(fps)) == SEQ_LAST_EPOCH   # states differ per epoch
        assert "Early stop at epoch 7 (patience=3)" in r.stdout
        _, j = _one_json(tmp / "res")
        assert [e["valsel_HR@20"] for e in j["epoch_logs"]] == SEQ[:SEQ_LAST_EPOCH]
        assert j["best_epoch"] == j["selection"]["best_epoch"] == SEQ_BEST_EPOCH
        assert j["selection"]["best_value"] == j["best_val"]["HR@20"] == 0.60
        assert j["ckpt_rule"] == CR.corrected_rule_id(3) and "test" not in j
        # the saved state is the state of the selected epoch
        model, ckpt = _model_from_ckpt(j["checkpoint_path"])
        assert ckpt["epoch"] == SEQ_BEST_EPOCH
        _, val_loader, _, d = get_dataloaders(str(vcp), batch_size=4, num_workers=0,
                                              pin_memory=False, cat_offset=True)
        acc = []

        def sf(b):
            s = model(b)
            acc.append(float(s.double().sum()))
            return s

        m = CR.selection_metrics(sf, val_loader, d["n_items"], d["cold_items"], ks=[10, 20])
        fp = sum(acc)
        assert abs(fp - fps[SEQ_BEST_EPOCH - 1]) <= 1e-9 * max(1.0, abs(fp)), (fp, fps)
        assert min(range(len(fps)), key=lambda e: abs(fps[e] - fp)) == SEQ_BEST_EPOCH - 1
        log = j["epoch_logs"][SEQ_BEST_EPOCH - 1]
        assert m["HR@10"] == log["valsel_HR@10"] and m["MRR@20"] == log["valsel_MRR@20"]


def test_corrected_without_skip_test_writes_tieaware_test():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp = _setup(tmp)
        r = _ok(_run([SCRIPT, "--data_dir", src, "--output_dir", tmp / "res", *TINY, "--epochs", "2",
                      "--cat_offset", "--ckpt_rule", "corrected"]))
        assert "TEST RESULTS" not in r.stdout          # legacy printout only on the legacy rule
        p, j = _one_json(tmp / "res")
        te = j["test"]
        assert te["evaluator_version"] == "tieaware@1.0" and te["sigma"] == 0.0
        assert "HR@20_optimistic" in te and "Cold_HR@20_pessimistic" in te
        assert te["n_candidates"] == 28 and te["n_cold_broadcast_columns"] == 4
        assert j["partition_seed"] == 42 and j["vcp"] is False
        assert j["run_stem"] == "vcptiny_LetItGo_corrected_l0.01_r0.00_s0.00_p42_m42"
        ck = _run([ROOT / "tools/check_run.py", p, "--data_dir", src, "--expect_branch", "corrected"])
        assert ck.returncode == 0, ck.stdout
