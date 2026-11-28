"""Tests for tools/g3/make_e5_tasks.py, tools/g3/make_e4_tasks.py and the task files they write
(g3_common.render_task): counts per experiment line, flags of every command, priorities, the
staging guard (never ~/g1_out), and an end-to-end run of generated bash tasks against a FAKE code
checkout (fake git on PATH, fake train.py / check_run.py) to exercise every guard and the
manifest row. Nothing here trains, touches the GPU, or writes outside a temporary directory.
Run: python tools/run_tests.py tests/test_g3_tasks.py
"""
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "g3"))

import g3_common as G  # noqa: E402
import make_e4_tasks as E4  # noqa: E402
import make_e5_tasks as E5  # noqa: E402

HEAD = "1" * 40

FAKE_TRAIN = r'''import argparse, json, os, sys
p = argparse.ArgumentParser()
for f in ("--config", "--data_dir", "--ablation", "--seed", "--lambda_proto", "--mask_prob",
          "--perturbation_std", "--use_amp", "--output_dir", "--checkpoint_dir", "--ckpt_rule",
          "--dataset", "--lambda_mask", "--lambda_delta"):
    p.add_argument(f)
for f in ("--cat_offset", "--skip_test"):
    p.add_argument(f, action="store_true")
a = p.parse_args()
rc = int(os.environ.get("FAKE_TRAIN_RC", "0"))
if rc == 0:
    tag = os.environ.get("FAKE_TAG", "diginetica")
    m = a.ablation or os.path.basename(sys.argv[0]).replace(".py", "").replace("m2trec", "M2TRec")
    os.makedirs(a.output_dir, exist_ok=True)
    json.dump({"fake": True}, open(os.path.join(a.output_dir, f"{tag}_{m}_seed{a.seed}.json"), "w"))
sys.exit(rc)
'''
FAKE_LETITGO_OLD = 'import argparse\np = argparse.ArgumentParser()\np.add_argument("--cat_offset", action="store_true")\np.add_argument("--checkpoint_dir")\np.parse_args()\n'
FAKE_CHECK = 'import os, sys\nsys.exit(int(os.environ.get("FAKE_CHECK_RC", "0")))\n'
FAKE_GIT = '#!/bin/sh\ncase "$3" in\n  status) printf "%s" "$FAKE_GIT_STATUS";;\n  rev-parse) echo "$FAKE_HEAD";;\nesac\n'


def _fake_code(tmp: Path, protocol="v2") -> Path:
    code = tmp / "code"
    for d in ("catprocl", "baselines", "tools", "configs"):
        (code / d).mkdir(parents=True, exist_ok=True)
    (code / "catprocl" / "__init__.py").write_text("")
    rm = (ROOT / "catprocl" / "run_meta.py").read_text()
    rm = re.sub(r'^PROTOCOL_VERSION = ".*"$', f'PROTOCOL_VERSION = "{protocol}"', rm, flags=re.M)
    (code / "catprocl" / "run_meta.py").write_text(rm)
    (code / "catprocl" / "train.py").write_text(FAKE_TRAIN)
    (code / "baselines" / "m2trec.py").write_text(FAKE_TRAIN)
    (code / "baselines" / "letitgo.py").write_text(FAKE_TRAIN)
    (code / "tools" / "check_run.py").write_text(FAKE_CHECK)
    return code


def _env_args(tmp: Path, code: Path, out: Path) -> list:
    man = tmp / "manifest.csv"
    if not man.exists():
        man.write_text(",".join(G.MANIFEST_COLUMNS) + "\n")
    return ["--code_dir", str(code), "--protocol_commit", "p" * 12, "--expect_head", HEAD,
            "--python", sys.executable, "--results_root", str(tmp / "res"), "--ckpt_root", str(tmp / "ckpt"),
            "--data_root", str(tmp / "data"), "--manifest", str(man), "--out", str(out)]


def _expect_exit(fn, needle):
    try:
        fn()
    except SystemExit as e:
        assert needle in str(e), str(e)
        return
    raise AssertionError("expected SystemExit")


def _lock(path: Path, scon_for=("retailrocket", "diginetica"), m2=True, locked=True) -> Path:
    d = {"schema": G.LOCK_SCHEMA, "locked": locked, "approved_by": "test" if locked else None,
         "approval_record": "test" if locked else None, "primary_option": "a", "datasets": {}}
    for ds in G.DATASETS:
        e4 = [{"criteria": ["S-Cold"], "lambda": 0.5, "rho": 0.2, "role": "main"}]
        if ds in scon_for:
            e4.append({"criteria": ["S-Con90"], "lambda": 0.01, "rho": 0.0, "role": "secondary"})
        else:
            e4[0]["criteria"].append("S-Con90")
        d["datasets"][ds] = {"e4_catprocl_configs": e4,
                             "M2TRec": {"mask_prob": 0.3, "lambda_mask": 1.0} if m2 else None}
    path.write_text(json.dumps(d))
    return path


# ─── grids and seeds ──────────────────────────────────────────────────────────
def test_grids_and_seed_tables_match_protocol():
    g = set(G.CATPROCL_GRID)
    assert len(g) == 20
    assert {(l, r) for l in (0.1, 0.3, 0.5) for r in (0.05, 0.2, 0.5)} <= g
    assert {(l, r) for l in (0, 0.01, 0.05) for r in (0, 0.01, 0.05)} <= g
    assert {(0.1, 0.0), (0.3, 0.0), (0.5, 0.05), (0.0, 0.0), (0.0, 0.05)} <= g
    assert set(G.M2TREC_GRID) == {(mp, lm) for mp in (0.1, 0.15, 0.3) for lm in (0.25, 0.5, 1.0)}
    assert [G.partition_seed(p) for p in range(1, 11)] == list(range(101, 111))
    assert [G.model_seed(p) for p in range(1, 11)] == list(range(11, 21))


def test_staging_guard_refuses_live_queue():
    live = Path.home() / "g1_out" / "queue"
    for p in (live, live / "sub", Path.home() / "g1_out"):
        _expect_exit(lambda: G.staging_dir(p), "refusing to write tasks")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        link = tmp / "looks_like_staging"
        link.symlink_to(live, target_is_directory=True)
        _expect_exit(lambda: G.staging_dir(link), "refusing to write tasks")
        before = sorted(os.listdir(live)) if live.is_dir() else None
        _expect_exit(lambda: E5.main(_env_args(tmp, _fake_code(tmp), live)), "refusing to write tasks")
        assert (sorted(os.listdir(live)) if live.is_dir() else None) == before


# ─── E5 generator ─────────────────────────────────────────────────────────────
def test_e5_counts_flags_and_priorities_on_real_code():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        args = _env_args(tmp, ROOT, tmp / "q")       # real worktree: stems and --help of the real code
        assert E5.main(args + ["--include_e5b"]) == 0
        tasks = sorted((tmp / "q").glob("*.task"))
        names = [p.name for p in tasks]
        assert len(tasks) == 12 + 80 + 36
        assert sum(n.startswith("20_g3e5srgnn_") for n in names) == 12
        assert sum(n.startswith("21_g3e5s1_") for n in names) == 80
        assert sum(n.startswith("22_g3e5bs1_") for n in names) == 36
        assert max(n for n in names if n.startswith("20_")) < min(n for n in names if n.startswith("21_"))
        assert "21_g3e5s1_yoochoose_1_64_A11_corrected_l0.00_r0.05_s0.00_pvcp4242_m42.task" in names
        assert "22_g3e5bs1_cellphones_M2TRec_corrected_mp0.10_lm0.25_s0.00_pvcp4242_m42.task" in names
        for p in tasks:
            s = p.read_text()
            assert subprocess.run(["bash", "-n", str(p)]).returncode == 0
            stem = re.search(r"^# run_stem: (\S+)$", s, re.M).group(1)
            assert stem in p.name and f"/{stem}/" in s and f"{stem}_best.pt" in s
            run_line = next(l for l in s.splitlines() if "; rc=$?" in l)
            for flag in ("--ckpt_rule corrected", "--cat_offset", "--skip_test", "/vcp "):
                assert flag in run_line, (flag, p.name)
            if "catprocl/train.py" in run_line:
                assert "--perturbation_std 0 " in run_line and "--use_amp false" in run_line
            assert 'git -C "$CODE" status --porcelain' in s and '"$PV" == "v2"' in s
            assert f'"$HEAD" == "{HEAD}"' in s and "vcp4242" in s
        with open(tmp / "q" / "INDEX_make_e5_tasks.csv") as f:
            assert len(list(csv.DictReader(f))) == 128
        # without --include_e5b (D4 pending): 92; identical files are kept, not rewritten
        shutil.rmtree(tmp / "q")
        assert E5.main(args) == 0
        assert len(list((tmp / "q").glob("*.task"))) == 92
        assert E5.main(args) == 0
        # a different code commit would change every task: refused instead of overwritten
        _expect_exit(lambda: E5.main([a if a != HEAD else "2" * 40 for a in args]), "different content")


# ─── E4 generator ─────────────────────────────────────────────────────────────
def test_e4_counts_scon90_letitgo_and_refusals():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        code = _fake_code(tmp)
        lock = _lock(tmp / "locked_config.json")
        args = _env_args(tmp, code, tmp / "q") + ["--locked_config", str(lock)]
        assert E4.main(args + ["--include_letitgo"]) == 0
        names = [p.name for p in (tmp / "q").glob("*.task")]
        assert len(names) == 120 + 20 + 40
        idx = list(csv.DictReader(open(tmp / "q" / "INDEX_make_e4_tasks.csv")))
        per = {}
        for r in idx:
            per[r["exp"]] = per.get(r["exp"], 0) + 1
        assert per == {"E4": 120, "E4-SCon90": 20, "E4-LetItGo": 40}
        assert all(int(r["model_seed"]) == int(r["partition_seed"]) - 90 for r in idx)
        assert "30_g3e4_p01_retailrocket_A11_corrected_l0.01_r0.00_s0.00_p101_m11.task" in names
        assert "35_g3e4lig_p10_cellphones_LetItGo_corrected_l0.01_r0.00_s0.00_p110_m20.task" in names
        s = (tmp / "q" / "30_g3e4_p05_diginetica_M2TRec_corrected_mp0.30_lm1.00_s0.00_p105_m15.task").read_text()
        run_line = next(l for l in s.splitlines() if "; rc=$?" in l)
        assert "--skip_test" not in run_line and "cold_20_p105" in run_line and "--seed 15" in run_line
        assert "--mask_prob 0.3 --lambda_mask 1" in run_line and "--ckpt_rule corrected" in run_line
        # LetItGo without the common rule in --help -> refused
        (code / "baselines" / "letitgo.py").write_text(FAKE_LETITGO_OLD)
        _expect_exit(lambda: E4.main(args + ["--include_letitgo"]), "has no ['--ckpt_rule']")
        # draft lock, missing lock, no tuned M2TRec -> refused
        _expect_exit(lambda: E4.main(_env_args(tmp, code, tmp / "q2") + ["--locked_config",
                                     str(_lock(tmp / "d.json", locked=False))]), "locked is not true")
        _expect_exit(lambda: E4.main(_env_args(tmp, code, tmp / "q2") + ["--locked_config",
                                     str(tmp / "none.json")]), "does not exist")
        _expect_exit(lambda: E4.main(_env_args(tmp, code, tmp / "q2") + ["--locked_config",
                                     str(_lock(tmp / "m.json", m2=False))]), "no tuned M2TRec")
        assert not (tmp / "q2").exists()


def test_e4_embeds_partition_data_hash():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        code = _fake_code(tmp)
        rep = tmp / "partitions_report.csv"
        with open(rep, "w", newline="") as f:
            w = csv.DictWriter(f, ["dataset", "p", "partition_seed", "data_hash", "pass"])
            w.writeheader()
            for ds in G.DATASETS:
                for p in range(1, 11):
                    w.writerow({"dataset": ds, "p": p, "partition_seed": 100 + p,
                                "data_hash": f"{p:016x}", "pass": "True"})
        args = _env_args(tmp, code, tmp / "q") + ["--locked_config", str(_lock(tmp / "l.json")),
                                                   "--partitions_report", str(rep)]
        assert E4.main(args) == 0
        s = (tmp / "q" / "30_g3e4_p03_yoochoose_1_64_A1_corrected_l0.00_r0.00_s0.00_p103_m13.task").read_text()
        assert '[[ "$DH" == "0000000000000003" ]]' in s


# ─── generated bash tasks, end to end (fake code checkout) ────────────────────
def _task_env(tmp: Path, **kw) -> dict:
    env = {**os.environ, "PATH": f"{tmp / 'bin'}:{os.environ['PATH']}", "FAKE_GIT_STATUS": "",
           "FAKE_HEAD": HEAD, "FAKE_TAG": "diginetica", "PYTHONDONTWRITEBYTECODE": "1"}
    env.update({k: str(v) for k, v in kw.items()})
    return env


def _run_task(tmp: Path, name: str, **kw):
    return subprocess.run(["bash", str(tmp / "q" / name)], capture_output=True, text=True,
                          env=_task_env(tmp, **kw), cwd=str(tmp))


def test_generated_task_guards_and_manifest_row():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        code = _fake_code(tmp)
        (tmp / "bin").mkdir()
        (tmp / "bin" / "git").write_text(FAKE_GIT)
        (tmp / "bin" / "git").chmod(0o755)
        vcp = tmp / "data" / G.DATASETS["diginetica"]["data"] / "vcp"
        vcp.mkdir(parents=True)
        (vcp / "meta.json").write_text(json.dumps({"partition_seed": "vcp4242"}))
        (vcp / "sessions_test.txt").write_text("")
        (vcp / "sessions_train.txt").write_text("1 2\n")
        assert E5.main(_env_args(tmp, code, tmp / "q") + ["--datasets", "diginetica"]) == 0
        man = tmp / "manifest.csv"
        t1 = "21_g3e5s1_diginetica_A11_corrected_l0.50_r0.05_s0.00_pvcp4242_m42.task"
        t2 = "21_g3e5s1_diginetica_A11_corrected_l0.50_r0.20_s0.00_pvcp4242_m42.task"
        t3 = "21_g3e5s1_diginetica_A11_corrected_l0.50_r0.50_s0.00_pvcp4242_m42.task"
        rows = lambda: list(csv.reader(open(man)))
        # guards: dirty tree, other HEAD, protocol not v2 -> exit 3, nothing written
        assert _run_task(tmp, t1, FAKE_GIT_STATUS=" M catprocl/train.py").returncode == 3
        assert _run_task(tmp, t1, FAKE_HEAD="2" * 40).returncode == 3
        rm = (code / "catprocl" / "run_meta.py").read_text()
        (code / "catprocl" / "run_meta.py").write_text(rm.replace('PROTOCOL_VERSION = "v2"', 'PROTOCOL_VERSION = "v1"'))
        r = _run_task(tmp, t1)
        assert r.returncode == 3 and "expected v2" in r.stderr
        (code / "catprocl" / "run_meta.py").write_text(rm)
        assert len(rows()) == 1 and not (tmp / "res").exists()
        # success: one manifest row in the header's column order
        r = _run_task(tmp, t1)
        assert r.returncode == 0, r.stdout + r.stderr
        hdr, row = rows()[0], rows()[1]
        assert tuple(hdr) == G.MANIFEST_COLUMNS and len(row) == len(hdr)
        rec = dict(zip(hdr, row))
        assert rec["run_id"] == "diginetica_A11_corrected_l0.50_r0.05_s0.00_pvcp4242_m42"
        assert (rec["gate"], rec["exp_code"], rec["branch"], rec["method"]) == ("G3", "E5-s1", "corrected", "A11")
        assert (rec["lambda"], rec["rho"], rec["sigma"], rec["partition_seed"], rec["model_seed"]) == \
            ("0.5", "0.05", "0", "vcp4242", "42")
        assert rec["commit"] == HEAD and re.fullmatch(r"[0-9a-f]{16}", rec["data_hash"])
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", rec["date"]) and rec["status"] == "exit=0;check_run=PASS"
        assert "protocol_commit=pppppppppppp" in rec["flags"] and "--skip_test" in rec["command"]
        assert Path(rec["result_path"]).is_file()
        # rerun: skip, no second row
        r = _run_task(tmp, t1)
        assert r.returncode == 0 and "skip" in r.stdout and len(rows()) == 2
        # training failure and check_run failure are recorded and fail the task
        assert _run_task(tmp, t2, FAKE_TRAIN_RC=1).returncode == 1
        assert rows()[-1][G.MANIFEST_COLUMNS.index("status")] == "exit=1;check_run=not_run"
        assert _run_task(tmp, t3, FAKE_CHECK_RC=1).returncode == 4
        assert rows()[-1][G.MANIFEST_COLUMNS.index("status")] == "exit=0;check_run=FAIL"
        # data guard: a VCP directory with a non-empty test file is refused
        (vcp / "sessions_test.txt").write_text("1 2\n")
        t4 = "21_g3e5s1_diginetica_A11_corrected_l0.30_r0.50_s0.00_pvcp4242_m42.task"
        r = _run_task(tmp, t4)
        assert r.returncode == 3 and "data guard" in r.stderr and len(rows()) == 4
