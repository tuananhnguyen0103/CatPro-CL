"""
g3_common.py — shared constants and helpers of the G3 tooling (plan v4 steps 3.1–3.7)
--------------------------------------------------------------------------------------
Used by make_e5_tasks.py, select_e5.py, make_partitions.py, make_e4_tasks.py and stats_main.py.

Spec: revision/g2/protocol_v2_part2_draft.md §2.2 (grid, stages), §2.3 (M2TRec grid), §2.4 (seeds,
partitions, run stems), §2.5 (statistics); revision/protocol.md v1 §1.7–1.9. Nothing here trains,
touches the GPU, or writes outside the paths given by the caller.

Task files follow the format of ~/g1_out/gpu_queue_v2.sh (one bash file per run, run in name
order; see ~/g1_out/done/70_*.ok): code guard, skip-if-JSON-exists, run, check_run.py, append one
row to revision/runs_manifest.csv, exit rc. Generators write ONLY to a staging directory; any
path under ~/g1_out is refused (moving tasks into the live queue is a human step).
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()

DEFAULT_PY = "/opt/miniconda3/envs/ai310/bin/python"
DEFAULT_STAGING = HOME / "g3_staging" / "queue"
LIVE_QUEUE_ROOT = HOME / "g1_out"            # never written by any generator
DEFAULT_RESULTS = HOME / "catprocl_v4" / "results" / "g3"
DEFAULT_CKPT = HOME / "catprocl_v4" / "checkpoints" / "g3"
DEFAULT_DATA_ROOT = HOME / "data"
DEFAULT_MANIFEST = HOME / "catprocl_v4/local_machine/CatPro-CL/revision/runs_manifest.csv"

# Column order of revision/runs_manifest.csv (header checked at generation time).
MANIFEST_COLUMNS = ("run_id", "date", "gate", "exp_code", "branch", "dataset", "method", "lambda",
                    "rho", "sigma", "partition_seed", "model_seed", "commit", "config", "data_hash",
                    "command", "result_path", "ckpt_path", "status", "flags")

# key -> name tag written by the code (config data.dataset / m2trec --dataset), data dir, config.
DATASETS = {
    "retailrocket": {"tag": "retailrocket", "data": "retailrocket_unified",
                     "config": "configs/catprocl_retailrocket_a11.yaml"},
    "diginetica":   {"tag": "diginetica", "data": "diginetica_unified",
                     "config": "configs/catprocl_diginetica_a11.yaml"},
    "yoochoose":    {"tag": "yoochoose_1_64", "data": "yoochoose_unified",
                     "config": "configs/catprocl_yoochoose.yaml"},
    "cellphones":   {"tag": "cellphones", "data": "amazon_cellphones_unified",
                     "config": "configs/catprocl_cellphones_a11.yaml"},
}
TAG_TO_KEY = {v["tag"]: k for k, v in DATASETS.items()}

# Protocol v2 draft §2.2.1: 20 (lambda, rho) configurations.
CATPROCL_GRID = tuple(
    [(l, r) for l in (0.1, 0.3, 0.5) for r in (0.05, 0.2, 0.5)]          # reduced former grid (9)
    + [(l, r) for l in (0.0, 0.01, 0.05) for r in (0.0, 0.01, 0.05)]     # low-intensity region (9)
    + [(0.1, 0.0), (0.3, 0.0)])                                          # axis points (2)
assert len(set(CATPROCL_GRID)) == 20
# Protocol v2 draft §2.3: (mask_prob, lambda_mask), 9 configurations [PENDING D4].
M2TREC_GRID = tuple((mp, lm) for mp in (0.10, 0.15, 0.30) for lm in (0.25, 0.5, 1.0))
assert len(set(M2TREC_GRID)) == 9

STAGE1_SEED = 42
STAGE2_SEEDS = (0, 1)
FINAL_SEEDS = (42, 0, 1)
SRGNN_SEEDS_DRAFT = (42, 0, 1)        # P2-Q3 draft
VCP_SLOT = "vcp4242"                  # P1-Q9 provisional default
N_PARTITIONS = 10
CON90_FRACTION = 0.90
LETITGO_LAMBDA_DELTA = 0.01           # letitgo.py default at d81d8b7; passed explicitly
MAX_EPOCHS = 30                       # configs and m2trec.py default
TOL = 1e-12                           # absolute tolerance for comparisons of HR fractions

# Queue priorities (name order = run order): the SR-GNN reference of S-Con90 first.
PRIO = {"E5-SRGNN": "20", "E5-s1": "21", "E5b-s1": "22", "E5-s2": "23", "E5b-s2": "24",
        "E4": "30", "E4-SCon90": "30", "E4-LetItGo": "35"}
SLUG = {"E5-SRGNN": "g3e5srgnn", "E5-s1": "g3e5s1", "E5b-s1": "g3e5bs1", "E5-s2": "g3e5s2",
        "E5b-s2": "g3e5bs2", "E4": "g3e4", "E4-SCon90": "g3e4", "E4-LetItGo": "g3e4lig"}


def partition_seed(p: int) -> int:
    """Protocol v2 draft §2.4: partition p (1..10) has partition seed 100 + p."""
    return 100 + int(p)


def model_seed(p: int) -> int:
    """Protocol v2 draft §2.4: every method on partition p uses model seed 10 + p."""
    return 10 + int(p)


def fnum(x: float) -> str:
    """Compact CLI number: 0.05 -> '0.05', 0.0 -> '0'."""
    return format(float(x), "g")


# ─── Code checkout ────────────────────────────────────────────────────────────
def load_run_meta(code_dir) -> object:
    """catprocl/run_meta.py of the checkout that will run (so stems match that code)."""
    p = Path(code_dir) / "catprocl" / "run_meta.py"
    if not p.is_file():
        raise SystemExit(f"{p} not found: --code_dir must be a CatPro-CL checkout")
    spec = importlib.util.spec_from_file_location(f"g3_run_meta_{abs(hash(str(p)))}", p)
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(mod)
    return mod


def git_head(code_dir) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(code_dir), "rev-parse", "HEAD"],
                           capture_output=True, text=True, timeout=20)
        return r.stdout.strip() or None
    except Exception:
        return None


def git_dirty(code_dir) -> bool | None:
    try:
        r = subprocess.run(["git", "-C", str(code_dir), "status", "--porcelain"],
                           capture_output=True, text=True, timeout=20)
        return bool(r.stdout.strip()) if r.returncode == 0 else None
    except Exception:
        return None


def script_help(python: str, script: Path, timeout: int = 180) -> str:
    """`python script --help` output (stdout + stderr); '' when it cannot run."""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        r = subprocess.run([python, str(script), "--help"], capture_output=True, text=True,
                           timeout=timeout, cwd=str(script.parent.parent), env=env)
        return r.stdout + r.stderr
    except Exception as e:
        return f"<cannot run --help: {e}>"


def require_flags(python: str, script: Path, flags) -> list[str]:
    """Flags missing from `script --help`."""
    h = script_help(python, script)
    return [f for f in flags if f not in h]


# ─── Staging guard ────────────────────────────────────────────────────────────
def staging_dir(path) -> Path:
    """Resolve a staging directory; refuse anything under ~/g1_out (the live GPU queue)."""
    p = Path(os.path.expanduser(str(path))).resolve()
    live = LIVE_QUEUE_ROOT.resolve()
    if p == live or live in p.parents:
        raise SystemExit(f"refusing to write tasks under {live} ({p}): generators write to a "
                         "staging directory only; moving tasks into the live queue is a human step")
    return p


def check_manifest_header(manifest) -> None:
    m = Path(os.path.expanduser(str(manifest)))
    if m.exists():
        with open(m, newline="") as f:
            header = next(csv.reader(f), [])
        if tuple(header) != MANIFEST_COLUMNS:
            raise SystemExit(f"{m}: header {header} != expected {list(MANIFEST_COLUMNS)}")


# ─── Runs and task files ──────────────────────────────────────────────────────
@dataclass
class Run:
    exp: str                 # E5-SRGNN, E5-s1, E5b-s1, E5-s2, E5b-s2, E4, E4-SCon90, E4-LetItGo
    ds: str                  # DATASETS key
    method: str              # A11, A1, M2TRec, LetItGo
    lam: float               # M2TRec: lambda_mask; LetItGo: lambda_delta; A1: 0
    rho: float               # M2TRec: mask_prob; LetItGo/A1: 0
    seed: int
    partition: object        # "vcp4242" or 101..110
    p_index: int | None = None
    flags: dict = field(default_factory=dict)   # extra manifest flags (criterion, role, ...)

    @property
    def vcp(self) -> bool:
        return self.partition == VCP_SLOT


@dataclass
class TaskEnv:
    code_dir: Path
    python: str
    results_root: Path
    ckpt_root: Path
    data_root: Path
    manifest: Path
    protocol_commit: str
    expect_head: str
    generator: str


def add_task_args(ap, out_default=DEFAULT_STAGING, out_flag="--out") -> None:
    ap.add_argument(out_flag, default=str(out_default),
                    help=f"staging directory for task files (default {out_default}); "
                         "~/g1_out is refused")
    ap.add_argument("--code_dir", required=True, help="committed CatPro-CL checkout the tasks run from")
    ap.add_argument("--protocol_commit", required=True,
                    help="commit hash of the locked protocol v2 (recorded in every manifest row)")
    ap.add_argument("--expect_head", default=None,
                    help="code commit every task requires (default: HEAD of --code_dir now)")
    ap.add_argument("--python", default=DEFAULT_PY)
    ap.add_argument("--results_root", default=str(DEFAULT_RESULTS))
    ap.add_argument("--ckpt_root", default=str(DEFAULT_CKPT))
    ap.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))


def task_env(a, generator: str) -> TaskEnv:
    code = Path(os.path.expanduser(a.code_dir)).resolve()
    for rel in ("catprocl/train.py", "baselines/m2trec.py", "tools/check_run.py",
                "catprocl/run_meta.py"):
        if not (code / rel).is_file():
            raise SystemExit(f"--code_dir {code}: {rel} missing")
    if not re.fullmatch(r"[0-9A-Za-z._-]{4,64}", a.protocol_commit.strip()):
        raise SystemExit("--protocol_commit must be a plain commit hash")
    head = a.expect_head or git_head(code)
    if not head:
        raise SystemExit(f"cannot read git HEAD of {code}; pass --expect_head")
    if not re.fullmatch(r"[0-9a-f]{7,40}", head):
        raise SystemExit(f"code commit {head!r} is not a hex commit hash")
    dirty = git_dirty(code)
    if dirty:
        print(f"WARNING: {code} has uncommitted changes now; every task refuses to run until "
              f"the checkout is clean at {head}.", file=sys.stderr)
    check_manifest_header(a.manifest)
    ex = lambda s: Path(os.path.expanduser(str(s))).resolve()
    return TaskEnv(code, a.python, ex(a.results_root), ex(a.ckpt_root), ex(a.data_root),
                   ex(a.manifest), a.protocol_commit.strip(), head, generator)


def exp_group(exp: str) -> str:
    return {"E5-SRGNN": "E5", "E5-s1": "E5", "E5-s2": "E5", "E5b-s1": "E5b", "E5b-s2": "E5b"}.get(exp, "E4")


def data_dir_for(env: TaskEnv, run: Run) -> Path:
    base = env.data_root / DATASETS[run.ds]["data"]
    return base / "vcp" if run.vcp else base / f"cold_20_p{run.partition}"


def run_stem(run_meta, run: Run) -> str:
    return run_meta.run_stem(DATASETS[run.ds]["tag"], run.method, "corrected", run.lam, run.rho,
                             0.0, run.partition, run.seed)


def build_command(env: TaskEnv, run: Run, out_dir: Path, ckpt_dir: Path) -> tuple[list, str]:
    """(argv, config label). σ = 0, corrected rule, --cat_offset; --skip_test on VCP only."""
    D = str(data_dir_for(env, run))
    tag = DATASETS[run.ds]["tag"]
    code = env.code_dir
    tail = ["--cat_offset", "--ckpt_rule", "corrected"] + (["--skip_test"] if run.vcp else [])
    tail += ["--output_dir", str(out_dir), "--checkpoint_dir", str(ckpt_dir)]
    if run.method in ("A11", "A1"):
        cfg = DATASETS[run.ds]["config"]
        argv = [env.python, str(code / "catprocl/train.py"), "--config", str(code / cfg),
                "--data_dir", D, "--ablation", run.method, "--seed", str(run.seed),
                "--lambda_proto", fnum(run.lam), "--mask_prob", fnum(run.rho),
                "--perturbation_std", "0", "--use_amp", "false"] + tail
        return argv, cfg + " (+CLI overrides)"
    if run.method == "M2TRec":
        argv = [env.python, str(code / "baselines/m2trec.py"), "--data_dir", D, "--dataset", tag,
                "--seed", str(run.seed), "--mask_prob", fnum(run.rho),
                "--lambda_mask", fnum(run.lam)] + tail
        return argv, "cli (m2trec.py defaults + mask_prob, lambda_mask)"
    if run.method == "LetItGo":
        argv = [env.python, str(code / "baselines/letitgo.py"), "--data_dir", D, "--dataset", tag,
                "--seed", str(run.seed), "--lambda_delta", fnum(run.lam)] + tail
        return argv, "cli (letitgo.py defaults)"
    raise ValueError(run.method)


def json_name(run: Run) -> str:
    """File name the code writes: train.py {dataset}_{ablation}_seed{seed}.json, baselines alike."""
    return f"{DATASETS[run.ds]['tag']}_{run.method}_seed{run.seed}.json"


def _data_check_py(run: Run) -> str:
    if run.vcp:
        return ('import json,os,sys; d=sys.argv[1]; m=json.load(open(os.path.join(d,"meta.json"))); '
                f'assert m.get("partition_seed")=="{VCP_SLOT}", "meta.partition_seed=%r" % m.get("partition_seed"); '
                'assert os.path.getsize(os.path.join(d,"sessions_test.txt"))==0, "VCP sessions_test.txt is not empty"')
    return ('import json,os,sys; d=sys.argv[1]; m=json.load(open(os.path.join(d,"meta.json"))); '
            f'assert m.get("partition_seed")=={int(run.partition)}, "meta.partition_seed=%r" % m.get("partition_seed"); '
            'assert os.path.getsize(os.path.join(d,"sessions_test.txt"))>0, "sessions_test.txt is empty"')


def _sq(s: str) -> str:
    if "'" in s:
        raise ValueError(f"single quote in task text: {s!r}")
    return "'" + s + "'"


def render_task(env: TaskEnv, run_meta, run: Run, expect_dh: str | None = None) -> tuple[str, str, dict]:
    """(task file name, bash text, index row) for one run."""
    stem = run_stem(run_meta, run)
    group = exp_group(run.exp)
    out_dir = env.results_root / group / run.ds / stem
    ckpt_dir = env.ckpt_root / group / run.ds
    D = data_dir_for(env, run)
    js = out_dir / json_name(run)
    ckpt = ckpt_dir / f"{stem}_best.pt"
    argv, cfg_label = build_command(env, run, out_dir, ckpt_dir)
    cmd = shlex.join(argv)
    check = [env.python, str(env.code_dir / "tools/check_run.py"), str(js), "--data_dir", str(D),
             "--expect_branch", "corrected", "--expect_seed", str(run.seed),
             "--expect_partition_seed", str(run.partition)] + (["--skip_test"] if run.vcp else [])
    flags = {"protocol_commit": env.protocol_commit, "generator": env.generator,
             "skip_test": str(run.vcp).lower(), **{k: str(v) for k, v in run.flags.items()}}
    flag_s = ";".join(f"{k}={v}" for k, v in flags.items())
    ph = {"date": "@@DATE@@", "commit": "@@COMMIT@@", "data_hash": "@@DH@@", "status": "@@STATUS@@"}
    row = {"run_id": stem, "date": ph["date"], "gate": "G3", "exp_code": run.exp,
           "branch": "corrected", "dataset": DATASETS[run.ds]["tag"], "method": run.method,
           "lambda": fnum(run.lam), "rho": fnum(run.rho), "sigma": "0", "partition_seed": str(run.partition),
           "model_seed": str(run.seed), "commit": ph["commit"], "config": cfg_label,
           "data_hash": ph["data_hash"], "command": cmd, "result_path": str(js),
           "ckpt_path": str(ckpt), "status": ph["status"], "flags": flag_s}
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow([row[c] for c in MANIFEST_COLUMNS])
    line = buf.getvalue()
    pieces, rest = [], line
    for token, var in (("@@DATE@@", "${DATE}"), ("@@COMMIT@@", "${HEAD}"), ("@@DH@@", "${DH}"),
                       ("@@STATUS@@", "exit=${rc};check_run=${CK}")):
        a, b = rest.split(token)
        pieces.append(f"{_sq(a)}\"{var}\"")
        rest = b
    pieces.append(_sq(rest))
    row_expr = "".join(pieces)
    dh_line = (f'[[ "$DH" == "{expect_dh}" ]] || fail "data_hash $DH != {expect_dh} '
               '(partitions report): the partition changed after generation"') if expect_dh else \
        "# (no expected data_hash given to the generator)"
    text = f"""#!/usr/bin/env bash
# G3 task ({run.exp}) written by tools/g3/{env.generator}; regenerate instead of editing.
# run_stem: {stem}
# protocol_commit: {env.protocol_commit} | code: {env.code_dir} @ {env.expect_head}
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY={shlex.quote(env.python)}
CODE={shlex.quote(str(env.code_dir))}
D={shlex.quote(str(D))}
JSON={shlex.quote(str(js))}
MANIFEST={shlex.quote(str(env.manifest))}
fail() {{ echo "GUARD FAIL: $*" >&2; exit 3; }}
# 1) code guard: clean checkout at the generation commit, protocol v2
GS=$(git -C "$CODE" status --porcelain 2>&1) || fail "git status failed in $CODE: $GS"
[[ -z "$GS" ]] || fail "uncommitted changes in $CODE"
HEAD=$(git -C "$CODE" rev-parse HEAD 2>/dev/null) || fail "git rev-parse failed in $CODE"
[[ "$HEAD" == "{env.expect_head}" ]] || fail "HEAD $HEAD != {env.expect_head}"
PV=$(cd "$CODE" && "$PY" -c 'from catprocl import run_meta; print(run_meta.PROTOCOL_VERSION)') || fail "cannot import catprocl.run_meta"
[[ "$PV" == "v2" ]] || fail "run_meta.PROTOCOL_VERSION=$PV, expected v2"
# 2) skip if this run already has its result JSON
[[ -f "$JSON" ]] && {{ echo "skip: $JSON exists"; exit 0; }}
# 3) data guard
"$PY" -c {_sq(_data_check_py(run))} "$D" || fail "data guard failed for $D"
DH=$(cd "$CODE" && "$PY" -c 'import sys; from catprocl import run_meta; print(run_meta.data_hash(sys.argv[1])[0])' "$D") || fail "data_hash failed for $D"
{dh_line}
# 4) run, then tools/check_run.py on the JSON
mkdir -p {shlex.quote(str(out_dir))} {shlex.quote(str(ckpt_dir))}
cd "$CODE"
{cmd}; rc=$?
CK=not_run
if [[ $rc -eq 0 ]]; then
  if [[ -f "$JSON" ]] && {shlex.join(check)}; then CK=PASS; else CK=FAIL; fi
fi
# 5) one manifest row (column order of revision/runs_manifest.csv)
DATE=$(date -u +%F)
printf '%s\\n' {row_expr} >> "$MANIFEST"
[[ $rc -ne 0 ]] && exit $rc
[[ "$CK" == PASS ]] || exit 4
exit 0
"""
    p_part = f"p{run.p_index:02d}_" if run.p_index is not None else ""
    name = f"{PRIO[run.exp]}_{SLUG[run.exp]}_{p_part}{stem}.task"
    index = {"task": name, "exp": run.exp, "dataset": run.ds, "method": run.method,
             "lambda": run.lam, "rho": run.rho, "partition_seed": run.partition,
             "model_seed": run.seed, "run_stem": stem, "json": str(js), "ckpt": str(ckpt),
             "data_dir": str(D), **{k: v for k, v in run.flags.items()}}
    return name, text, index


def write_tasks(env: TaskEnv, run_meta, runs: list, out, index_name: str,
                expect_dh: dict | None = None) -> dict:
    """Write one task per run into the staging dir. Identical existing files are kept; a
    different existing file is an error (tasks are never silently replaced)."""
    out = staging_dir(out)
    rendered = []
    for r in runs:
        dh = (expect_dh or {}).get((r.ds, r.partition))
        rendered.append(render_task(env, run_meta, r, dh))
    names = [n for n, _, _ in rendered]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate task names (duplicate runs requested)")
    conflicts = [n for n, t, _ in rendered if (out / n).exists() and (out / n).read_text() != t]
    if conflicts:
        raise SystemExit(f"{len(conflicts)} task file(s) already exist in {out} with different "
                         f"content, e.g. {conflicts[0]}; remove them or use another --out")
    out.mkdir(parents=True, exist_ok=True)
    new = same = 0
    for n, t, _ in rendered:
        p = out / n
        if p.exists():
            same += 1
            continue
        p.write_text(t)
        new += 1
    idx = out / index_name
    keys = list(dict.fromkeys(k for _, _, ix in rendered for k in ix))
    with open(idx, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(ix for _, _, ix in rendered)
    counts = {}
    for r in runs:
        counts[r.exp] = counts.get(r.exp, 0) + 1
    return {"out": str(out), "new": new, "unchanged": same, "total": len(runs),
            "per_exp": counts, "index": str(idx)}


# ─── Result JSONs ─────────────────────────────────────────────────────────────
def load_check_run():
    spec = importlib.util.spec_from_file_location("g3_check_run", REPO_ROOT / "tools" / "check_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_result_jsons(root) -> list[dict]:
    """Every *.json under root that is a run result (has run_stem); '_path' added."""
    out = []
    root = Path(os.path.expanduser(str(root)))
    if not root.is_dir():
        raise SystemExit(f"results root {root} is not a directory")
    for p in sorted(root.rglob("*.json")):
        try:
            r = json.load(open(p))
        except Exception as e:
            raise SystemExit(f"cannot read {p}: {e}")
        if isinstance(r, dict) and "run_stem" in r:
            r["_path"] = str(p)
            out.append(r)
    return out


def validate_runs(runs: list, *, vcp: bool, allow_fake: bool = False) -> None:
    """Abort unless every run passes tools/check_run.py and the G3 invariants (protocol v2,
    clean single commit, 30 max epochs, one JSON per run stem, one data hash per dataset)."""
    cr = load_check_run()
    errs = []
    for r in runs:
        p = r["_path"]
        tk = [k for k in cr._test_keys({k: v for k, v in r.items() if k != "_path"})
              if not k.endswith("skip_test")]
        if vcp and tk:
            raise SystemExit(f"ABORT: test key(s) {tk[:5]} in VCP JSON {p}: no test data may "
                             "enter a selection (CLAUDE.md §5.1)")
        rep = cr.check(p, skip_test=vcp, expect_branch="corrected",
                       expect_partition_seed=VCP_SLOT if vcp else None)
        if not rep["pass"]:
            errs.append(f"{p}: check_run FAIL: {rep['fails']}")
        if bool(r.get("vcp")) != vcp:
            errs.append(f"{p}: vcp={r.get('vcp')!r}, expected {vcp}")
        if r.get("protocol_version") != "v2":
            errs.append(f"{p}: protocol_version={r.get('protocol_version')!r}, expected 'v2'")
        if r.get("max_epochs") != MAX_EPOCHS:
            errs.append(f"{p}: max_epochs={r.get('max_epochs')!r}, expected {MAX_EPOCHS} (smoke run?)")
        if r.get("g3_fake") and not allow_fake:
            errs.append(f"{p}: fake dry-run JSON (g3_fake) among real inputs")
        if r.get("dataset") not in TAG_TO_KEY:
            errs.append(f"{p}: unknown dataset tag {r.get('dataset')!r}")
        if not vcp and not isinstance(r.get("test"), dict):
            errs.append(f"{p}: partition run without a 'test' block")
    commits = sorted({str(r.get("train_commit")) for r in runs})
    if len(commits) > 1:
        errs.append(f"runs come from {len(commits)} commits: {commits}")
    if any(c.endswith("+dirty") or c == "None" for c in commits):
        errs.append(f"dirty or missing commit among runs: {commits}")
    seen = {}
    for r in runs:
        seen.setdefault(r["run_stem"], []).append(r["_path"])
    dup = {s: ps for s, ps in seen.items() if len(ps) > 1}
    if dup:
        s, ps = next(iter(dup.items()))
        errs.append(f"{len(dup)} run stem(s) with more than one JSON (rerun?), e.g. {s}: {ps}")
    dh = {}
    for r in runs:
        key = (r.get("dataset"), r.get("partition_seed"))
        dh.setdefault(key, set()).add(r.get("data_hash"))
    for key, hs in dh.items():
        if len(hs) > 1:
            errs.append(f"dataset/partition {key}: {len(hs)} different data_hash values {sorted(hs)}")
    if errs:
        msg = "\n  ".join(errs[:20])
        raise SystemExit(f"ABORT: {len(errs)} input problem(s):\n  {msg}")


# ─── Locked configuration ─────────────────────────────────────────────────────
LOCK_SCHEMA = "g3_locked_config@1"


def _in_grid(cfg: dict, grid, a: str, b: str) -> bool:
    try:
        pair = (float(cfg[a]), float(cfg[b]))
    except Exception:
        return False
    return any(abs(pair[0] - x) < 1e-9 and abs(pair[1] - y) < 1e-9 for x, y in grid)


def validate_locked(path, require_locked: bool = True, datasets=None) -> dict:
    """Parse and check a locked configuration (schema g3_locked_config@1, written as a draft by
    select_e5.py final; a human sets locked = true, approved_by, approval_record)."""
    p = Path(os.path.expanduser(str(path)))
    if not p.is_file():
        raise SystemExit(f"REFUSED: locked configuration {p} does not exist (plan v4 step 3.3 "
                         "comes before partitions and E4)")
    try:
        cfg = json.load(open(p))
    except Exception as e:
        raise SystemExit(f"REFUSED: {p} is not valid JSON: {e}")
    errs = []
    if cfg.get("schema") != LOCK_SCHEMA:
        errs.append(f"schema={cfg.get('schema')!r} != {LOCK_SCHEMA!r}")
    if require_locked:
        if cfg.get("locked") is not True:
            errs.append("locked is not true (still a draft?)")
        if not cfg.get("approved_by") or not cfg.get("approval_record"):
            errs.append("approved_by / approval_record missing")
    if cfg.get("primary_option") not in ("a", "b"):
        errs.append(f"primary_option={cfg.get('primary_option')!r} not in a, b (D2)")
    dsets = cfg.get("datasets")
    if not isinstance(dsets, dict) or not dsets:
        errs.append("datasets block missing")
        dsets = {}
    for k in (datasets or dsets):
        d = dsets.get(k)
        if not isinstance(d, dict):
            errs.append(f"dataset {k} missing")
            continue
        e4 = d.get("e4_catprocl_configs")
        if not isinstance(e4, list) or not 1 <= len(e4) <= 2:
            errs.append(f"{k}: e4_catprocl_configs must list 1 or 2 configurations")
            continue
        if sum(1 for c in e4 if c.get("role") == "main") != 1:
            errs.append(f"{k}: exactly one e4_catprocl_configs entry must have role 'main'")
        for c in e4:
            if not _in_grid(c, CATPROCL_GRID, "lambda", "rho"):
                errs.append(f"{k}: CatPro-CL config {c} not in the 20-configuration grid")
            if not set(c.get("criteria") or []) <= {"S-Cold", "S-Con90"} or not c.get("criteria"):
                errs.append(f"{k}: criteria of {c} must be a subset of S-Cold, S-Con90")
        if len(e4) == 2 and all(_in_grid(c, CATPROCL_GRID, "lambda", "rho") for c in e4) and \
                _in_grid(e4[0], [(float(e4[1]["lambda"]), float(e4[1]["rho"]))], "lambda", "rho"):
            errs.append(f"{k}: the two CatPro-CL configurations are identical")
        m2 = d.get("M2TRec")
        if m2 is not None and not _in_grid(m2, M2TREC_GRID, "mask_prob", "lambda_mask"):
            errs.append(f"{k}: M2TRec config {m2} not in the 9-configuration grid")
    unknown = [k for k in dsets if k not in DATASETS]
    if unknown:
        errs.append(f"unknown dataset keys {unknown}")
    if errs:
        raise SystemExit(f"REFUSED: {p} does not parse as a locked configuration:\n  " + "\n  ".join(errs))
    cfg["_path"] = str(p)
    cfg["_sha256"] = sha256_file(p)
    return cfg


def parse_int_list(s: str) -> list[int]:
    return [int(x) for x in str(s).replace(",", " ").split()]


def mean(xs) -> float:
    xs = list(xs)
    return math.fsum(xs) / len(xs)
