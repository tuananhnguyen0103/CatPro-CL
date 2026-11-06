"""Tests for tools/g3/dump_partition.py (plan v4 step 3.7): per-query dumps of E4 partition runs in
the G1 DUMP schema, eval only.

A real partition `cold_20_p106` (p = 6) is made from tests/fixtures/g3_tiny/ with cold_start_split.py --seed 106
in a temporary data root (as `diginetica_unified/`, the route of make_partitions.py). A11 (CatPro-CL),
A1 (SR-GNN), M2TRec and LetItGo are trained there on CPU (2 epochs, d = 8, model seed 16 = 10 + p,
--ckpt_rule corrected --cat_offset, σ = 0, test ON) into the E4 layout
(<results>/E4/<ds>/<run_stem>/, <ckpt>/E4/<ds>/<run_stem>_best.pt); the dumper then runs on them.
Training happens once per module (temporary directory removed at exit). CPU only, no real data.
Run: python tools/run_tests.py tests/test_g3_dump_partition.py
"""
import atexit
import contextlib
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tests.test_ckpt_rule_integration import CFG, ROOT, _jsons, _run

sys.path.insert(0, str(ROOT / "tools" / "g3"))
import g3_common as G  # noqa: E402
import dump_partition as DP  # noqa: E402
from catprocl import run_meta  # noqa: E402
from evaluation import tieaware  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "g3_tiny"
DS = "diginetica"
P, PS, MS = 6, 106, 16          # seed 106: cold test targets 1, 16, 18; 16 ties with cold 15
LAM, RHO = 0.5, 0.5                                   # A11 configuration (in the 20-configuration grid)
M2_MP, M2_LM, LIG_LD = 0.15, 0.5, 0.01
_STATE = {}
COMMON_KEYS = {"target": np.int64, "is_cold": np.bool_, "target_cat": np.int64, "sess_len": np.int32,
               "qid": np.int64, "n_items": np.int64, "item_cat": np.int64, "is_cold_item": np.bool_,
               "item_in_train": np.bool_, "norm_item": np.float32, "norm_session": np.float32,
               "norm_proto": np.float32}
EXTRA_KEYS = {"catprocl": {"catg", "cate"}, "srgnn": set(), "m2trec": {"catg", "cate", "norm_cat_emb"},
              "letitgo": {"norm_cat_emb"}}


def _lock(path: Path, criteria=("S-Cold",), lam=LAM, rho=RHO) -> Path:
    path.write_text(json.dumps({
        "schema": G.LOCK_SCHEMA, "locked": True, "approved_by": "test", "approval_record": "test",
        "primary_option": "a",
        "datasets": {DS: {"e4_catprocl_configs": [{"criteria": list(criteria), "lambda": lam, "rho": rho,
                                                    "role": "main"}],
                          "M2TRec": {"mask_prob": M2_MP, "lambda_mask": M2_LM}}}}))
    return path


def _stem(method, lam, rho):
    return run_meta.run_stem(DS, method, "corrected", lam, rho, 0.0, PS, MS)


def _trained() -> dict:
    """Partition + the four E4 runs, built once per module."""
    if _STATE:
        return _STATE
    tmp = Path(tempfile.mkdtemp(prefix="g3dump_test_"))
    atexit.register(shutil.rmtree, tmp, True)
    base = tmp / "data" / G.DATASETS[DS]["data"]
    shutil.copytree(FIX, base)
    (base / "README.md").unlink()
    r = subprocess.run([sys.executable, str(ROOT / "preprocessing/cold_start_split.py"), "--data_dir",
                        str(base), "--ratios", "20", "--seed", str(PS)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    D = base / f"cold_20_p{PS}"
    assert json.load(open(D / "meta.json"))["partition_seed"] == PS
    res, ck = tmp / "results" / "E4" / DS, tmp / "ckpt" / "E4" / DS
    cfg = tmp / "cfg.yaml"
    cfg.write_text(CFG.format(data_dir=D, out=tmp).replace("dataset: vcptiny", f"dataset: {DS}"))
    tail = ["--cat_offset", "--ckpt_rule", "corrected", "--checkpoint_dir", ck]
    runs = {
        "catprocl": (_stem("A11", LAM, RHO), [ROOT / "catprocl/train.py", "--config", cfg, "--data_dir", D,
                     "--ablation", "A11", "--seed", MS, "--lambda_proto", LAM, "--mask_prob", RHO,
                     "--perturbation_std", "0", "--use_amp", "false"]),
        "srgnn": (_stem("A1", 0, 0), [ROOT / "catprocl/train.py", "--config", cfg, "--data_dir", D,
                  "--ablation", "A1", "--seed", MS, "--lambda_proto", "0", "--mask_prob", "0",
                  "--perturbation_std", "0", "--use_amp", "false"]),
        "m2trec": (_stem("M2TRec", M2_LM, M2_MP), [ROOT / "baselines/m2trec.py", "--data_dir", D,
                   "--dataset", DS, "--seed", MS, "--mask_prob", M2_MP, "--lambda_mask", M2_LM,
                   "--epochs", "2", "--d", "8", "--batch_size", "4"]),
        "letitgo": (_stem("LetItGo", LIG_LD, 0), [ROOT / "baselines/letitgo.py", "--data_dir", D,
                    "--dataset", DS, "--seed", MS, "--lambda_delta", LIG_LD,
                    "--epochs", "2", "--d", "8", "--batch_size", "4"]),
    }
    jsons = {}
    for fam, (stem, argv) in runs.items():
        out = res / stem
        r = _run(argv + tail + ["--output_dir", out])
        assert r.returncode == 0, fam + "\n" + r.stdout[-3000:] + r.stderr[-3000:]
        (p,) = _jsons(out)
        j = json.load(open(p))
        assert j["run_stem"] == stem and j["partition_seed"] == PS and j["model_seed"] == MS
        jsons[fam] = p
    _STATE.update(tmp=tmp, data=D, res=tmp / "results" / "E4", jsons=jsons,
                  lock=_lock(tmp / "locked.json"))
    return _STATE


def _main(args) -> int:
    return DP.main([str(a) for a in args])


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _expect_exit(fn, needle):
    try:
        fn()
    except SystemExit as e:
        assert needle in str(e), str(e)
        return
    raise AssertionError("expected SystemExit")


def test_dump_end_to_end_schema_hardcheck_manifest_skip():
    st = _trained()
    dump = st["tmp"] / "dump_e2e"
    base = [ROOT / "tools/g3/dump_partition.py", st["res"], "--dump_root", dump, "--locked_config",
            st["lock"], "--runs_manifest", ""]
    # dry run: lists the four runs, writes nothing
    r = _run(base + ["--dry_run"])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rep = json.loads(r.stdout)
    assert rep["n_inputs"] == 4 and {x["status"] for x in rep["runs"]} == {"would dump"}
    assert not dump.exists()
    # real dump (subprocess: CUDA hidden, so --device auto falls back to the CPU the runs used)
    r = _run(base + ["--device", "auto"])
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    rep = json.loads(r.stdout)
    assert (rep["written"], rep["failed"], rep["skipped_existing"], rep["device"]) == (4, 0, 0, "cpu")
    with open(dump / DP.MANIFEST_NAME, newline="") as f:
        rows = list(csv.reader(f))
    assert tuple(rows[0]) == DP.MANIFEST_COLS == (
        "dataset", "family", "variant", "partition", "partition_seed", "model_seed", "run_stem",
        "run_json", "npz", "data_dir", "label")
    rows = [dict(zip(rows[0], x)) for x in rows[1:]]
    assert sorted(x["family"] for x in rows) == ["catprocl", "letitgo", "m2trec", "srgnn"]
    want_variant = {"catprocl": "scold", "srgnn": "base", "m2trec": "tuned", "letitgo": "base"}
    for row in rows:
        fam = row["family"]
        j = json.load(open(st["jsons"][fam]))
        npz = (dump / DS / f"{j['run_stem']}__dump.npz").resolve()
        assert row == {"dataset": DS, "family": fam, "variant": want_variant[fam], "partition": str(P),
                       "partition_seed": str(PS), "model_seed": str(MS), "run_stem": j["run_stem"],
                       "run_json": str(st["jsons"][fam].resolve()), "npz": str(npz),
                       "data_dir": str(st["data"]), "label": "corrected"}, row
        z = np.load(npz, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        modes = DP.MODES[fam]
        keys = set(COMMON_KEYS) | EXTRA_KEYS[fam] | {"meta"} | {f"{k}__{m}" for m in modes
                                                                for k in ("g", "e", "index_rank")}
        assert set(z.files) == keys, set(z.files) ^ keys
        assert not any(k.startswith("rank__sigma") or k.startswith("top20cat") for k in z.files)
        N, n1, nc1 = j["test"]["n_overall"], int(z["n_items"]) + 1, run_meta.read_meta(st["data"])["n_cats"] + 1
        for k, dt in COMMON_KEYS.items():
            assert z[k].dtype == dt, (fam, k, z[k].dtype)
        for k in ("target", "is_cold", "target_cat", "sess_len", "qid", "norm_session"):
            assert z[k].shape == (N,), (fam, k)
        for k in ("item_cat", "is_cold_item", "item_in_train", "norm_item"):
            assert z[k].shape == (n1,), (fam, k)
        assert z["norm_proto"].shape == (nc1,) and z["n_items"].shape == ()
        for m in modes:
            for k in ("g", "e", "index_rank"):
                assert z[f"{k}__{m}"].dtype == np.int32 and z[f"{k}__{m}"].shape == (N,)
            assert (z[f"index_rank__{m}"] == -1).all()
        # hard check, recomputed here: primary g/e = the run's _test.npz; expected HR@20 = JSON
        t = np.load(j["test_npz"])
        prim = modes[0]
        assert np.array_equal(z["target"], t["target"]) and np.array_equal(z["is_cold"], t["is_cold"])
        assert np.array_equal(z[f"g__{prim}"], t["g"]) and np.array_equal(z[f"e__{prim}"], t["e"])
        hr = tieaware.expected_metrics(z[f"g__{prim}"], z[f"e__{prim}"], (20,))["HR@20"]
        assert abs(hr.mean() - j["test"]["HR@20"]) < 1e-9
        assert abs(hr[z["is_cold"]].mean() - j["test"]["Cold_HR@20"]) < 1e-9
        assert z["is_cold"].any() and (~z["is_cold"]).any()
        assert np.array_equal(z["qid"], np.arange(N)) and (z["sess_len"] >= 1).all()
        # catalogue: corrected category ids (g3_tiny is 0-based -> shifted), G1 padding convention
        pad = -1 if fam in ("catprocl", "srgnn") else 0
        ic = z["item_cat"]
        assert ic[0] == pad and ic[1:].min() == 1 and ic[1:].max() == nc1 - 1
        assert np.array_equal(z["target_cat"], ic[z["target"]])
        assert not (z["is_cold_item"] & z["item_in_train"]).any() and not z["is_cold_item"][0]
        # meta
        assert meta["schema"] == "g3_dump@1" and meta["label"] == meta["branch"] == "corrected"
        assert meta["sigma"] == 0.0 and meta["family"] == fam and meta["variant"] == want_variant[fam]
        assert (meta["dataset"], meta["partition"], meta["partition_seed"], meta["model_seed"]) == (DS, P, PS, MS)
        assert meta["run_stem"] == j["run_stem"] and meta["modes"] == list(modes)
        assert meta["ckpt_sha256_16"] == _sha(Path(j["checkpoint_path"]))[:16]
        assert meta["data_hash"] == j["data_hash"] == run_meta.data_hash(str(st["data"]))[0]
        assert meta["code_commit"] == G.git_head(ROOT) and isinstance(meta["code_dirty"], bool)
        assert meta["evaluator_version"] == "tieaware@1.0" and meta["device"] == "cpu"
        assert meta["diag"]["n_cold_items_seen_in_train"] == 0 and meta["item_cat_padding_value"] == pad
        assert "-1" in meta["index_rank_semantics"] and all(v["pass"] for v in meta["checks"].values())
        cold = z["is_cold"]
        ncold_cat = np.bincount(ic[1:][z["is_cold_item"][1:]], minlength=nc1)
        if fam in ("catprocl", "srgnn"):
            wm_g, wm_e = z["g__warm_coldmasked_s0"], z["e__warm_coldmasked_s0"]
            assert (wm_g[cold] == -1).all() and (wm_e[cold] == -1).all()
            assert (wm_g[~cold] >= 0).all() and (wm_g[~cold] <= z[f"g__{prim}"][~cold]).all()
        # broadcast: a cold target ties with every other cold item of its category
        for m in [x for x in modes if x in ("proto_s0", "n1_s0", "n2_s0", "catmean_s0")] + \
                 (["base"] if fam in ("m2trec", "letitgo") else []):
            assert (z[f"e__{m}"][cold] + 1 >= ncold_cat[z["target_cat"][cold]]).all(), (fam, m)
        if fam == "catprocl":
            assert z["norm_proto"][0] == 0 and (z["norm_proto"] >= 0).all()
            assert meta["diag"]["n1_categories_global_fallback"] >= 1        # row 0 is never filled
            assert (z["catg"] >= 0).all() and (z["catg"] + z["cate"] < nc1 - 1).all()
        if fam == "m2trec":
            assert z["norm_cat_emb"].shape == (nc1,) and (z["catg"] >= 0).all()
            assert (z["catg"] + z["cate"] <= nc1 - 2).all()
        if fam in ("srgnn", "m2trec", "letitgo"):
            assert (z["norm_proto"] == 0).all()
    zc = np.load(dump / DS / f"{_stem('A11', LAM, RHO)}__dump.npz")
    assert (zc["e__proto_s0"][zc["is_cold"]] >= 1).any(), "fixture: no cold query with a tied cold item"
    # skip-if-exists: nothing rewritten, no manifest row added
    shas = {p: _sha(p) for p in (dump / DS).glob("*.npz")}
    man = (dump / DP.MANIFEST_NAME).read_text()
    r = _run(base + ["--device", "cpu"])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rep = json.loads(r.stdout)
    assert (rep["written"], rep["skipped_existing"]) == (0, 4)
    assert {p: _sha(p) for p in (dump / DS).glob("*.npz")} == shas
    assert (dump / DP.MANIFEST_NAME).read_text() == man


def test_tampered_test_npz_or_json_fails_and_writes_nothing():
    st = _trained()
    bad = st["tmp"] / "results_tampered"
    for fam, how in (("catprocl", "npz"), ("m2trec", "json")):
        src = st["jsons"][fam]
        j = json.load(open(src))
        d = bad / src.parent.name
        d.mkdir(parents=True)
        t = dict(np.load(j["test_npz"]))
        if how == "npz":
            t["g"] = t["g"].copy()
            t["g"][0] += 1
        else:
            j["test"]["HR@20"] += 1e-6
        np.savez_compressed(d / Path(j["test_npz"]).name, **t)
        j["test_npz"] = str(d / Path(j["test_npz"]).name)
        (d / src.name).write_text(json.dumps(j))
    dump = st["tmp"] / "dump_tampered"
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = _main([bad, "--dump_root", dump, "--locked_config", st["lock"], "--runs_manifest", "",
                    "--device", "cpu"])
    assert rc == 1
    assert not list(dump.rglob("*.npz")) and not (dump / DP.MANIFEST_NAME).exists()
    rep = json.loads(buf.getvalue())
    assert (rep["written"], rep["failed"]) == (0, 2)
    msgs = {x["family"]: x["error"] for x in rep["runs"]}
    assert "HARD CHECK FAILED" in msgs["catprocl"] and "g_proto_s0_eq_test_npz" in msgs["catprocl"]
    assert "HARD CHECK FAILED" in msgs["m2trec"] and "HR@20_vs_json" in msgs["m2trec"]
    assert "g_base_eq_test_npz" not in msgs["m2trec"]


def test_input_checks_and_variant_sources():
    st = _trained()
    tmp = st["tmp"] / "variants"
    tmp.mkdir()
    j = json.load(open(st["jsons"]["catprocl"]))
    stem = j["run_stem"]
    # locked configuration: S-Cold -> scold; S-Con90 only -> scon90; both criteria -> scold
    for crit, want in ((["S-Cold"], "scold"), (["S-Con90"], "scon90"), (["S-Cold", "S-Con90"], "scold")):
        vs = DP.VariantSource(_lock(tmp / "l.json", crit), None)
        assert vs.variant(DS, j)[0] == want
    # runs manifest (exp_code written by make_e4_tasks.py)
    man = tmp / "runs_manifest.csv"
    with open(man, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(G.MANIFEST_COLUMNS)
        w.writerow([stem if c == "run_id" else ("E4-SCon90" if c == "exp_code" else "x")
                    for c in G.MANIFEST_COLUMNS])
    assert DP.VariantSource(None, man).variant(DS, j) == ("scon90", "runs_manifest")
    try:                                    # the two sources disagree
        DP.VariantSource(_lock(tmp / "l.json", ["S-Cold"]), man).variant(DS, j)
        raise AssertionError("expected DumpError")
    except DP.DumpError as e:
        assert "says" in str(e)
    s = DP.resolve(st["jsons"]["catprocl"], DP.VariantSource(None, None), tmp / "d")
    assert any("cannot determine the A11 variant" in e for e in s.errors)
    s = DP.resolve(st["jsons"]["catprocl"], DP.VariantSource(_lock(tmp / "l.json", lam=0.3), None), tmp / "d")
    assert any("cannot determine" in e for e in s.errors)          # (λ, ρ) not in the lock
    # legacy marker / wrong seed / wrong partition dir -> refused before any model is loaded
    for patch, needle in (({"branch": "legacy", "cat_offset": False}, "not a corrected E4 test run"),
                          ({"ckpt_rule": "legacy_original:x"}, "ckpt_rule"),
                          ({"sigma": 0.05}, "sigma"),
                          ({"model_seed": 42}, "10 + p"),
                          ({"partition_seed": 42}, "partition_seed=42"),
                          ({"skip_test": True}, "skip_test")):
        q = tmp / f"bad_{len(list(tmp.glob('bad_*')))}.json"
        q.write_text(json.dumps({**j, **patch}))
        s = DP.resolve(q, DP.VariantSource(st["lock"], None), tmp / "d")
        assert any(needle in e for e in s.errors), (patch, s.errors)
    # M2TRec: with a locked configuration, the run must be the tuned one
    jm = json.load(open(st["jsons"]["m2trec"]))
    assert not DP.resolve(st["jsons"]["m2trec"], DP.VariantSource(st["lock"], None), tmp / "d").errors
    q = tmp / "m2_other.json"
    q.write_text(json.dumps({**jm, "rho": 0.3}))
    s = DP.resolve(q, DP.VariantSource(st["lock"], None), tmp / "d")
    assert any("not the tuned configuration" in e for e in s.errors), s.errors
    # two JSONs with one run stem (rerun): both refused, nothing written
    dup = tmp / "dup"
    for k in (1, 2):
        (dup / str(k)).mkdir(parents=True)
        shutil.copy(st["jsons"]["srgnn"], dup / str(k) / "x.json")
    rc = _main([dup, "--dump_root", tmp / "dd", "--runs_manifest", "", "--device", "cpu"])
    assert rc == 1 and not list((tmp / "dd").rglob("*.npz"))


def test_refuses_g1_out_catprocl_v3_and_g1_dump_paths():
    for p in (G.HOME / "g1_out" / "g3dump_must_not_exist", G.HOME / "catprocl_v3" / "g3dump_must_not_exist",
              ROOT / "revision" / "g1" / "DUMP" / "npz",
              G.HOME / "catprocl_v4/local_machine/CatPro-CL/revision/g1/DUMP"):
        _expect_exit(lambda: DP.out_guard(p, "--dump_root"), "REFUSED")
        _expect_exit(lambda: _main(["--dry_run", "--dump_root", p, "--runs_manifest", ""]), "REFUSED")
    _expect_exit(lambda: _main(["--make_tasks", G.HOME / "g1_out" / "queue", "--code_dir", ROOT,
                                "--runs_manifest", ""]), "refusing")
    with tempfile.TemporaryDirectory() as t:
        _expect_exit(lambda: _main(["--make_tasks", Path(t) / "stg", "--code_dir", ROOT, "--runs_manifest", "",
                                    "--dump_root", G.HOME / "g1_out" / "x"]), "REFUSED")
        assert not (Path(t) / "stg").exists()
    assert not (G.HOME / "g1_out" / "g3dump_must_not_exist").exists()
    assert not (G.HOME / "catprocl_v3" / "g3dump_must_not_exist").exists()


def test_make_tasks_writes_only_into_staging():
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        stg = tmp / "staging"
        head = G.git_head(ROOT)
        args = ["--make_tasks", stg, "--code_dir", ROOT, "--expect_head", head, "--datasets", DS, "retailrocket",
                "--results_root", tmp / "res", "--dump_root", tmp / "dump", "--runs_manifest", tmp / "m.csv",
                "--python", sys.executable]
        assert _main(args) == 0
        assert sorted(x.name for x in tmp.iterdir()) == ["staging"]
        names = sorted(x.name for x in stg.iterdir())
        assert names == ["36_g3dump_diginetica.task", "36_g3dump_retailrocket.task", DP.INDEX_NAME]
        text = (stg / "36_g3dump_diginetica.task").read_text()
        for needle in (f'[[ "$HEAD" == "{head}" ]]', 'PROTOCOL_VERSION', '[[ -z "$GS" ]]',
                       str(tmp / "res" / DS), "--dump_root " + str(tmp / "dump"), "--device cuda",
                       "--datasets diginetica", "--runs_manifest " + str(tmp / "m.csv"),
                       "tools/g3/dump_partition.py"):
            assert needle in text, needle
        assert "flock" not in text.split("# 3)")[1].split("\n", 1)[1]      # the queue holds the lock
        assert subprocess.run(["bash", "-n", str(stg / "36_g3dump_diginetica.task")]).returncode == 0
        idx = list(csv.DictReader(open(stg / DP.INDEX_NAME)))
        assert [r["dataset"] for r in idx] == [DS, "retailrocket"] and idx[0]["code_head"] == head
        assert _main(args) == 0                                         # identical files are kept
        (stg / "36_g3dump_diginetica.task").write_text(text + "# edited\n")
        _expect_exit(lambda: _main(args), "different content")
        assert not (tmp / "dump").exists() and not (tmp / "res").exists()
