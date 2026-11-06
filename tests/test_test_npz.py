"""Per-query test arrays of corrected-branch runs (G3 steps 3.5 and 3.7 re-run E2, E3, E6–E9, E13 and
E16 on them).

With `--ckpt_rule corrected` and without `--skip_test`, catprocl/train.py, baselines/m2trec.py and
baselines/letitgo.py write `{run_stem}_test.npz` next to `{run_stem}_val.npz` and record its path in
the JSON key `test_npz`. The test recomputes Overall and Cold HR@20 from the arrays with
evaluation/tieaware.py and requires them to equal the JSON `test` block. With `--skip_test` the key is absent, since tools/check_run.py rejects any key
starting with "test" on such runs (checked in tests/test_ckpt_rule_integration.py).

Smoke: python tools/run_tests.py tests/test_test_npz.py
"""
import json
import tempfile
from pathlib import Path

import numpy as np

from evaluation import tieaware
from tests.test_ckpt_rule_integration import CFG, ROOT, _jsons, _run, _setup


def _check_npz(j):
    p = Path(j["test_npz"])
    assert p.exists() and p.name == j["run_stem"] + "_test.npz", p
    z = np.load(p)
    meta = json.loads(str(z["meta"]))
    assert meta["split"] == "test" and meta["run_stem"] == j["run_stem"] and meta["sigma"] == 0.0
    te = j["test"]
    assert len(z["target"]) == te["n_overall"] and int(z["is_cold"].sum()) == te["n_cold"]
    hr = tieaware.expected_metrics(z["g"], z["e"], ks=(20,))["HR@20"]
    assert abs(float(hr.mean()) - te["HR@20"]) < 1e-9
    assert abs(float(hr[z["is_cold"]].mean()) - te["Cold_HR@20"]) < 1e-9
    assert Path(j["val_at_best_npz"]).name == j["run_stem"] + "_val.npz"


def test_train_corrected_writes_test_npz():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp, _ = _setup(tmp)
        cfg = tmp / "cfg_src.yaml"
        cfg.write_text(CFG.format(data_dir=src, out=tmp))
        r = _run([ROOT / "catprocl/train.py", "--config", cfg, "--cat_offset", "--ckpt_rule", "corrected",
                  "--use_amp", "false", "--perturbation_std", "0", "--ablation", "A11"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        (p,) = _jsons(tmp / "results")
        _check_npz(json.load(open(p)))


def test_m2trec_and_letitgo_corrected_write_test_npz():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        src, vcp, _ = _setup(tmp)
        common = ["--data_dir", src, "--dataset", "vcptiny", "--epochs", "2", "--batch_size", "4",
                  "--cat_offset", "--ckpt_rule", "corrected"]
        r = _run([ROOT / "baselines/m2trec.py", *common, "--output_dir", tmp / "m2t", "--d", "8",
                  "--checkpoint_dir", tmp / "ck_m2t"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        r = _run([ROOT / "baselines/letitgo.py", *common, "--output_dir", tmp / "lig", "--d", "8",
                  "--checkpoint_dir", tmp / "ck_lig"])
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        for d in ("m2t", "lig"):
            (p,) = _jsons(tmp / d)
            _check_npz(json.load(open(p)))
