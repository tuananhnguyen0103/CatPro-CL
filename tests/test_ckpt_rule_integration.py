"""CPU end-to-end tests of --ckpt_rule corrected on a VCP built from tests/fixtures/vcp_tiny/.

Runs catprocl/train.py (A11 and A1 = SR-GNN) and baselines/m2trec.py for 2 epochs on CPU
(CUDA hidden), then tools/check_run.py, and checks the guards (corrected rule needs --cat_offset
and sigma 0; a VCP directory needs --skip_test) and that the default stays the legacy rule.
No GPU, no real data. Takes ~30-60 s.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIX = Path(__file__).resolve().parent / "fixtures" / "vcp_tiny"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0"}

CFG = """data:
  dataset: vcptiny
  data_dir: {data_dir}
model:
  hidden_size: 8
  n_gnn_steps: 1
ablation: A11
train:
  epochs: 2
  batch_size: 4
  lr: 0.01
  weight_decay: 1.0e-5
  grad_clip: 5.0
  patience: 5
catprocl:
  ema_momentum: 0.9
  lambda_proto: 0.5
  temperature: 0.1
  perturbation_std: 0.05
  mask_prob: 0.5
eval:
  ks: [10, 20]
  eval_every: 1
seed: 42
output_dir: {out}/results
checkpoint_dir: {out}/ckpt
device: cpu
num_workers: 0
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
    cfg = tmp / "cfg.yaml"
    cfg.write_text(CFG.format(data_dir=vcp, out=tmp))
    return src, vcp, cfg


def _run(args, **kw):
    return subprocess.run([sys.executable] + [str(a) for a in args], capture_output=True, text=True,
                          env=ENV, cwd=str(ROOT), timeout=600, **kw)


def _jsons(d: Path):
    return sorted(p for p in d.glob("*.json"))


def test_train_corrected_vcp_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp, cfg = _setup(tmp)
        common = ["--config", cfg, "--cat_offset", "--skip_test", "--ckpt_rule", "corrected",
                  "--use_amp", "false", "--perturbation_std", "0"]
        r = _run([ROOT / "catprocl/train.py", *common, "--ablation", "A11"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert "[cat_offset] requested | min_cat_before=0 | applied=True | range check 1..4: PASS" in r.stdout
        r = _run([ROOT / "catprocl/train.py", *common, "--ablation", "A1",
                  "--lambda_proto", "0", "--mask_prob", "0"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        js = _jsons(tmp / "results")
        assert len(js) == 2
        for p in js:
            j = json.load(open(p))
            assert "test" not in j and j["skip_test"] and j["vcp"] is True
            assert j["branch"] == "corrected" and j["ckpt_rule"].startswith("corrected:")
            assert j["evaluator_version"] == "tieaware@1.0" and j["use_amp"] is False
            assert j["partition_seed"] == "vcp4242" and "_pvcp4242_m42" in j["run_stem"]
            assert j["train_commit"] == j["commit"] and len(j["data_hash_full"]) == 64
            sel = j["selection"]
            assert sel["n_queries"] == 4 and sel["n_candidates"] == 28 - 7 and sel["patience"] == 5
            assert 1 <= sel["best_epoch"] <= 2
            v = j["val_at_best"]
            assert (v["n_overall"], v["n_cold"], v["n_warm"], v["n_candidates"]) == (6, 2, 4, 28)
            assert v["n_cold_broadcast_columns"] == (7 if j["method"] == "A11" else 0)
            assert Path(j["val_at_best_npz"]).exists() and Path(j["checkpoint_path"]).exists()
            assert "test_npz" not in j                         # --skip_test: no key starting with "test"
            assert all(k.startswith("valsel_") or k in ("epoch", "loss", "epoch_time_s", "eval_time_s")
                       for e in j["epoch_logs"] for k in e)
        ck = _run([ROOT / "tools/check_run.py", *js, "--data_dir", vcp, "--skip_test",
                   "--expect_branch", "corrected", "--expect_partition_seed", "vcp4242"])
        assert ck.returncode == 0, ck.stdout
        stems = sorted(json.load(open(p))["run_stem"] for p in js)
        assert stems == ["vcptiny_A11_corrected_l0.50_r0.50_s0.00_pvcp4242_m42",
                         "vcptiny_A1_corrected_l0.00_r0.00_s0.00_pvcp4242_m42"]


def test_m2trec_corrected_vcp_end_to_end():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp, cfg = _setup(tmp)
        r = _run([ROOT / "baselines/m2trec.py", "--data_dir", vcp, "--output_dir", tmp / "res",
                  "--dataset", "vcptiny", "--epochs", "2", "--d", "8", "--batch_size", "4",
                  "--checkpoint_dir", tmp / "ck", "--cat_offset", "--skip_test",
                  "--ckpt_rule", "corrected"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        (p,) = _jsons(tmp / "res")
        j = json.load(open(p))
        assert "test" not in j and j["ckpt_rule"].startswith("corrected:")
        assert j["run_stem"] == "vcptiny_M2TRec_corrected_mp0.15_lm0.50_s0.00_pvcp4242_m42"
        assert j["selection"]["n_queries"] == 4 and j["val_at_best"]["n_cold_broadcast_columns"] == 7
        assert len(j["epoch_logs"]) == 2
        ck = _run([ROOT / "tools/check_run.py", p, "--data_dir", vcp, "--skip_test"])
        assert ck.returncode == 0, ck.stdout


def test_guards_and_legacy_default():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp, cfg = _setup(tmp)
        base = [ROOT / "catprocl/train.py", "--config", cfg, "--ablation", "A11", "--epochs", "1"]
        # corrected rule without --cat_offset
        r = _run(base + ["--skip_test", "--ckpt_rule", "corrected", "--perturbation_std", "0"])
        assert r.returncode != 0 and "corrected-branch runs only" in (r.stdout + r.stderr)
        # corrected rule with sigma != 0
        r = _run(base + ["--skip_test", "--cat_offset", "--ckpt_rule", "corrected"])
        assert r.returncode != 0 and "sigma = 0" in (r.stdout + r.stderr)
        # VCP directory without --skip_test
        r = _run(base + ["--cat_offset", "--ckpt_rule", "corrected", "--perturbation_std", "0"])
        assert r.returncode != 0 and "--skip_test is required" in (r.stdout + r.stderr)
        r = _run([ROOT / "baselines/m2trec.py", "--data_dir", vcp, "--output_dir", tmp / "r2",
                  "--dataset", "vcptiny", "--epochs", "1", "--cat_offset"])
        assert r.returncode != 0 and "--skip_test is required" in (r.stdout + r.stderr)
        assert not (tmp / "results").exists() or not _jsons(tmp / "results")
        # default = legacy rule, unchanged evaluator, test metrics written (split-42-like dir)
        r = _run(base + ["--data_dir", src])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        (p,) = _jsons(tmp / "results")
        j = json.load(open(p))
        assert j["ckpt_rule"].startswith("legacy_original:") and "test" in j
        assert j["evaluator_version"].startswith("legacy_index_order_topk")
        assert "selection" not in j and "val_at_best" not in j and j["vcp"] is False
        assert j["partition_seed"] == 42 and j["branch"] == "legacy"
        assert all(k.startswith("val_") or k in ("epoch", "loss", "epoch_time_s")
                   for e in j["epoch_logs"] for k in e)
