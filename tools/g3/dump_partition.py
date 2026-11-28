#!/usr/bin/env python3
"""
dump_partition.py — per-query dumps of the E4 partition runs in the G1 DUMP schema (plan v4 step 3.7)
-----------------------------------------------------------------------------------------------------
Step 3.7 re-runs the G1 analyses (E2, E3 SR-GNN + CatMean, E6, E7, E8, E9, E13, E16) on the E4 runs
(corrected branch, partitions cold_20_p{100+p}, p = 1..10). Those analyses read the G1 DUMP schema
(revision/g1/DUMP/README.md, written by revision/g1/DUMP/dump_catprocl.py and dump_baselines.py on
the legacy branch, split 42); the `{run_stem}_test.npz` of a corrected run only holds target, g, e,
is_cold. This tool is EVAL ONLY: for every E4 result JSON it loads the run's checkpoint with THIS
worktree's code (catprocl/train.py A11 / A1, baselines/m2trec.py, baselines/letitgo.py, same flags as
the recorded run, --cat_offset), rebuilds the test loader on the run's own data_dir (batch size and
maxlen of the run, cat_offset on) and writes

  <dump_root>/<ds>/<run_stem>__dump.npz          (schema "g3_dump@1", label "corrected")
  <dump_root>/manifest_dump.csv                  one row per written npz, columns MANIFEST_COLS

Modes (σ = 0 only; no rank__sigma*, no top20cat_changed__s005):
  catprocl (A11)  proto_s0 (primary = the run's own test evaluation), id_rows, n1_s0, n2_s0,
                  warm_coldmasked_s0; catg, cate (category score z_s · p_c)
  srgnn (A1)      base (primary), catmean_s0, warm_coldmasked_s0
  m2trec          base (primary); catg, cate (h_s · cat_emb[c], categories 1..n_cats); norm_cat_emb
  letitgo         base (primary); norm_cat_emb
g__M / e__M are exact tie counts over the full catalogue (padding 0 excluded), counted by
evaluation/ckpt_rule.full_eval itself: cold items with a category get the column of their category,
computed once per category and broadcast (protocol §1.3.1). The primary mode uses exactly the run's
scorer (train.py::_corrected_scorer, the scorer closures of m2trec.py / letitgo.py, rebuilt here from
the same functions); derived modes reuse the session vectors of that pass:
  id_rows             every row = ID embedding, no broadcast (E10)
  n1_s0               category row p_c · m_c / (‖p_c‖ + 1e-12), m_c = mean ‖e_v‖ over items v of c that
                      are not cold and occur in train (input or target); no such item → global mean (E8 N1)
  n2_s0               every candidate row and every category row divided by (‖·‖ + 1e-12) (E8 N2)
  catmean_s0          category row = mean ID embedding of the items of c that are not cold and occur in
                      train; none → zero vector (E3 SR-GNN + CatMean)
  warm_coldmasked_s0  every cold column = −inf, no broadcast; cold-target rows g = e = −1 (E9)
Category ids are the corrected ones (after --cat_offset; RetailRocket shifted by +1). Category means
(n1, catmean) are summed in float64 on the CPU (deterministic) and cast to float32.
`index_rank__<mode>` is written as all −1: the corrected branch has no legacy topk index order; the key
is kept so schema-driven code does not KeyError (meta.index_rank_semantics says so).
Conventions mirror G1 per family: item_cat / target_cat use −1 for padding and "no category" in
catprocl / srgnn dumps and 0 in m2trec / letitgo dumps; g, e, index_rank, catg, cate int32; norms float32.

HARD CHECK per run (any failure: the run is reported FAILED and nothing is written for it):
the run JSON passes tools/check_run.py (corrected branch, partition seed, model seed, on-disk
data_hash and data_hash_full of its data_dir) and carries no legacy marker (branch, cat_offset,
ckpt_rule "corrected:", evaluator tieaware@1.0, σ = 0, use_amp false, not VCP, not skip_test, not
--deterministic); checkpoint epoch / identity = JSON; target, is_cold, g, e of the primary mode equal
the run's `_test.npz` element by element; tie-aware expected HR@20 Overall and Cold from the dump equal
JSON test HR@20 / Cold_HR@20 within 1e-9; n_overall, n_cold, n_cold_broadcast_columns equal the JSON;
the primary mode recomputed from the cached session vectors is identical; no cold item occurs in train.

Variant of an A11 run (`scold` / `scon90`): make_e4_tasks.py records it as the experiment code (E4 when
"S-Cold" is among the configuration's criteria, else E4-SCon90) in revision/runs_manifest.csv
(--runs_manifest) and as the criteria of the configuration in the locked configuration
(--locked_config, matched on λ, ρ). At least one source must resolve the run; two sources must agree.
srgnn → base, m2trec → tuned (with --locked_config, only when the run has the locked tuned
(mask_prob, λ_mask)), letitgo → base.

Never overwrites: an existing npz is skipped (there is no --force). Refuses any output under ~/g1_out,
~/catprocl_v3 or a revision/g1 directory (the frozen G1 DUMP). It takes no GPU lock: in the queue the
task already runs under `flock ~/g1_out/gpu.lock`; by hand, use the queue's wait-file + flock recipe.
GPU when available (--device auto), CPU fallback; a run evaluated on the GPU must be dumped on the GPU,
otherwise the bit-equality check fails (by design).

Usage:
  python tools/g3/dump_partition.py [INPUT ...] [--results_root ~/catprocl_v4/results/g3/E4] \
      [--dump_root ~/catprocl_v4/results/g3/E4_dump] [--locked_config revision/locked_config.json] \
      [--runs_manifest revision/runs_manifest.csv] [--datasets ...] [--partitions ...] \
      [--families ...] [--device auto|cuda|cpu] [--dry_run]
  python tools/g3/dump_partition.py --make_tasks ~/g3_staging/queue --code_dir ~/g1_work/patch \
      [--expect_head <hash>] [--locked_config ...] [--datasets ...]
INPUT = result JSON, glob or directory (default --results_root).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as _dt
import glob
import json
import os
import re
import shlex
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g3_common as G  # noqa: E402

REPO = G.REPO_ROOT
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))       # catprocl/, baselines/, evaluation/ of THIS worktree

SCHEMA = "g3_dump@1"
LABEL = "corrected"
KMAX = 20
EPS = 1e-12
TOL_HR = 1e-9
FAMILY = {"A11": "catprocl", "A1": "srgnn", "M2TRec": "m2trec", "LetItGo": "letitgo"}
FAMILY_ORDER = ("catprocl", "srgnn", "m2trec", "letitgo")
MODES = {"catprocl": ("proto_s0", "id_rows", "n1_s0", "n2_s0", "warm_coldmasked_s0"),
         "srgnn": ("base", "catmean_s0", "warm_coldmasked_s0"),
         "m2trec": ("base",), "letitgo": ("base",)}
FIXED_VARIANT = {"srgnn": "base", "m2trec": "tuned", "letitgo": "base"}
EXP_VARIANT = {"E4": "scold", "E4-SCon90": "scon90"}
ITEM_CAT_PAD = {"catprocl": -1, "srgnn": -1, "m2trec": 0, "letitgo": 0}   # G1 per-family convention
MANIFEST_NAME = "manifest_dump.csv"
MANIFEST_COLS = ("dataset", "family", "variant", "partition", "partition_seed", "model_seed",
                 "run_stem", "run_json", "npz", "data_dir", "label")
DEFAULT_INPUT = G.DEFAULT_RESULTS / "E4"
DEFAULT_DUMP_ROOT = G.DEFAULT_RESULTS / "E4_dump"
FORBIDDEN_ROOTS = (G.LIVE_QUEUE_ROOT, G.HOME / "catprocl_v3")
TASK_PRIO = "36"                      # after 30 E4 / E4-SCon90 and 35 E4-LetItGo
TASK_SLUG = "g3dump"
INDEX_NAME = "INDEX_dump_partition.csv"
INDEX_RANK_NOTE = ("not available on the corrected branch (no legacy torch.topk index order); every "
                   "value is -1; use g__/e__ (tie-aware) instead")


class DumpError(RuntimeError):
    """A run that must not be dumped (input problem or failed hard check)."""


# ─── Paths ────────────────────────────────────────────────────────────────────
def out_guard(path, what: str) -> Path:
    """Resolve an output path; refuse ~/g1_out, ~/catprocl_v3 and any revision/g1 directory."""
    p = Path(os.path.expanduser(str(path))).resolve()
    for root in FORBIDDEN_ROOTS:
        for r in {Path(root), Path(root).resolve()}:
            if p == r or r in p.parents:
                raise SystemExit(f"REFUSED: {what} {p} is under {r}: dumps never go to the live "
                                 "queue tree or the frozen legacy copy")
    parts = p.parts
    if any(parts[i] == "revision" and parts[i + 1] == "g1" for i in range(len(parts) - 1)):
        raise SystemExit(f"REFUSED: {what} {p} is inside a revision/g1 directory (frozen G1 outputs, "
                         "including the legacy DUMP); write partition dumps elsewhere")
    return p


def npz_path(dump_root: Path, ds: str, stem: str) -> Path:
    return dump_root / ds / f"{stem}__dump.npz"


def _cache_dir(data_dir: str, maxlen: int) -> str:
    """Graph cache that catprocl.data_loader.get_dataloaders(cache_dir=None) uses."""
    root = os.environ.get("CATPROCL_CACHE_ROOT")
    if root:
        key = data_dir.rstrip("/").replace("/", "_").strip("_")
        return os.path.join(root, key, f"cache_maxlen{maxlen}" if maxlen > 0 else "cache")
    return os.path.join(data_dir, f"cache_maxlen{maxlen}" if maxlen > 0 else "cache")


# ─── Inputs ───────────────────────────────────────────────────────────────────
def collect_jsons(inputs, results_root) -> list[Path]:
    """Result JSONs (dicts with run_stem) from files, globs or directories, sorted, unique."""
    found = []
    for s in (inputs or [results_root]):
        s = os.path.expanduser(str(s))
        if os.path.isdir(s):
            found += sorted(Path(s).rglob("*.json"))
        elif any(ch in s for ch in "*?["):
            found += [Path(x) for x in sorted(glob.glob(s, recursive=True)) if x.endswith(".json")]
        elif os.path.isfile(s):
            found.append(Path(s))
        else:
            raise SystemExit(f"input {s} not found")
    out, seen = [], set()
    for p in found:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        try:
            r = json.load(open(rp))
        except Exception as e:
            raise SystemExit(f"cannot read {rp}: {e}")
        if isinstance(r, dict) and "run_stem" in r:
            out.append(rp)
    return out


class VariantSource:
    """Variant (scold / scon90) of an A11 E4 run, from the runs manifest and/or the locked config."""

    def __init__(self, locked_config=None, runs_manifest=None):
        self.lock = G.validate_locked(locked_config, require_locked=True) if locked_config else None
        self.rows: dict = {}
        self.manifest = None
        if runs_manifest:
            m = Path(os.path.expanduser(str(runs_manifest)))
            if not m.is_file():
                print(f"note: runs manifest {m} not found; A11 variants come from --locked_config only",
                      file=sys.stderr)
            else:
                G.check_manifest_header(m)
                self.manifest = str(m)
                for row in csv.DictReader(open(m, newline="")):
                    if row.get("exp_code") in EXP_VARIANT:
                        self.rows.setdefault(row["run_id"], set()).add(row["exp_code"])

    def from_lock(self, ds: str, r: dict):
        if self.lock is None:
            return None, None
        d = self.lock["datasets"].get(ds) or {}
        hits = [c for c in d.get("e4_catprocl_configs") or []
                if abs(float(c["lambda"]) - float(r["lambda"])) < 1e-9
                and abs(float(c["rho"]) - float(r["rho"])) < 1e-9]
        if len(hits) != 1:
            return None, None
        crit = list(hits[0]["criteria"])
        return ("scold" if "S-Cold" in crit else "scon90"), "+".join(crit)

    def from_manifest(self, stem: str):
        exps = self.rows.get(stem)
        if not exps:
            return None
        if len(exps) > 1:
            raise DumpError(f"runs manifest gives {sorted(exps)} for {stem}")
        return EXP_VARIANT[next(iter(exps))]

    def variant(self, ds: str, r: dict) -> tuple[str, str]:
        """(variant, provenance note); DumpError when unresolved or inconsistent."""
        vl, crit = self.from_lock(ds, r)
        vm = self.from_manifest(r["run_stem"])
        if vl and vm and vl != vm:
            raise DumpError(f"locked config says {vl} (criteria {crit}), runs manifest says {vm}")
        if not (vl or vm):
            raise DumpError("cannot determine the A11 variant (scold / scon90): no row in the runs "
                            "manifest and no matching (λ, ρ) in a locked configuration; pass "
                            "--locked_config or --runs_manifest")
        src = [s for s, v in (("locked_config criteria=" + str(crit), vl), ("runs_manifest", vm)) if v]
        return (vl or vm), "; ".join(src)


@dataclass
class Spec:
    path: Path
    r: dict
    stem: str = ""
    ds: str = ""
    family: str = ""
    variant: str = ""
    variant_src: str = ""
    p: int = 0
    ps: int = 0
    ms: int = 0
    data_dir: str = ""
    npz: Path | None = None
    errors: list = field(default_factory=list)


def legacy_markers(r: dict) -> list[str]:
    """Reasons a result JSON is not a corrected-branch E4 test run (empty = fine)."""
    from evaluation import ckpt_rule as CR
    bad = []
    if r.get("branch") != "corrected":
        bad.append(f"branch={r.get('branch')!r}")
    if r.get("cat_offset") is not True:
        bad.append(f"cat_offset={r.get('cat_offset')!r}")
    if not str(r.get("ckpt_rule") or "").startswith("corrected:"):
        bad.append(f"ckpt_rule={r.get('ckpt_rule')!r}")
    if r.get("evaluator_version") != CR.EVALUATOR_VERSION:
        bad.append(f"evaluator_version={r.get('evaluator_version')!r}")
    if r.get("sigma") not in (0, 0.0):
        bad.append(f"sigma={r.get('sigma')!r}")
    if r.get("use_amp") is not False:
        bad.append(f"use_amp={r.get('use_amp')!r}")
    if r.get("vcp") is not False or r.get("skip_test") is not False:
        bad.append(f"vcp={r.get('vcp')!r} skip_test={r.get('skip_test')!r} (E4 runs are test runs)")
    if r.get("deterministic"):
        bad.append("deterministic=true (not supported: CUBLAS_WORKSPACE_CONFIG must be set per process)")
    if not isinstance(r.get("test"), dict) or not r.get("test_npz"):
        bad.append("no test block / test_npz")
    return bad


def resolve(path: Path, vs: VariantSource, dump_root: Path) -> Spec:
    """Input-level checks that need no model (also used by --dry_run)."""
    r = json.load(open(path))
    s = Spec(path=path, r=r, stem=str(r.get("run_stem")))
    s.family = FAMILY.get(r.get("method"), "")
    if not s.family:
        s.errors.append(f"method {r.get('method')!r} is not one of {sorted(FAMILY)}")
    s.ds = G.TAG_TO_KEY.get(r.get("dataset"), "")
    if not s.ds:
        s.errors.append(f"unknown dataset tag {r.get('dataset')!r}")
    s.errors += [f"not a corrected E4 test run: {m}" for m in legacy_markers(r)]
    ps = r.get("partition_seed")
    if not (isinstance(ps, int) and 101 <= ps <= 100 + G.N_PARTITIONS):
        s.errors.append(f"partition_seed={ps!r} is not 101..{100 + G.N_PARTITIONS}")
    else:
        s.ps, s.p = ps, ps - 100
        if r.get("model_seed") != G.model_seed(s.p):
            s.errors.append(f"model_seed={r.get('model_seed')!r} != 10 + p = {G.model_seed(s.p)}")
    s.ms = r.get("model_seed") if isinstance(r.get("model_seed"), int) else -1
    s.data_dir = os.path.expanduser(str(r.get("data_dir") or ""))
    if s.ps and Path(s.data_dir).name != f"cold_20_p{s.ps}":
        s.errors.append(f"data_dir {s.data_dir} is not a cold_20_p{s.ps} partition")
    elif s.ps:
        mf = Path(s.data_dir) / "meta.json"
        mp = json.load(open(mf)).get("partition_seed") if mf.is_file() else None
        if mp != s.ps:
            s.errors.append(f"{s.data_dir}/meta.json partition_seed={mp!r} != {s.ps}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", s.stem):
        s.errors.append(f"run_stem {s.stem!r} is not a plain name")
    if s.family in FIXED_VARIANT:
        s.variant, s.variant_src = FIXED_VARIANT[s.family], "fixed by family"
        m2 = ((vs.lock or {}).get("datasets", {}).get(s.ds) or {}).get("M2TRec")
        if s.family == "m2trec" and m2:
            try:
                ok = (abs(float(m2["mask_prob"]) - float(r["rho"])) < 1e-9
                      and abs(float(m2["lambda_mask"]) - float(r["lambda"])) < 1e-9)
            except (KeyError, TypeError, ValueError):
                ok = False
            if not ok:
                s.errors.append(f"M2TRec (mask_prob, lambda_mask) = ({r.get('rho')}, {r.get('lambda')}) is not "
                                f"the tuned configuration of the locked config {m2}")
            else:
                s.variant_src = "fixed by family; matches the locked tuned M2TRec configuration"
    elif s.family == "catprocl" and s.ds:
        try:
            s.variant, s.variant_src = vs.variant(s.ds, r)
        except (DumpError, KeyError, TypeError, ValueError) as e:
            s.errors.append(f"variant: {e}")
    if s.ds:
        s.npz = npz_path(dump_root, s.ds, s.stem)
    return s


# ─── Data (shared by the runs of one partition) ───────────────────────────────
class Bundle:
    """Test loader + catalogue arrays of one partition directory (cat_offset on)."""

    def __init__(self, data_dir: str, batch_size: int, maxlen: int):
        from catprocl.data_loader import get_dataloaders
        cache = _cache_dir(data_dir, maxlen)
        need = ("train_graphs.pkl", "val_graphs.pkl", "test_graphs.pkl", "cache_meta.json")
        missing = [f for f in need if not os.path.isfile(os.path.join(cache, f))]
        if missing:
            raise DumpError(f"graph cache {cache} lacks {missing}; the E4 run builds it, this "
                            "eval-only tool does not write into data directories")
        tr, _, te, data = get_dataloaders(data_dir, batch_size=batch_size, num_workers=0,
                                          pin_memory=False, maxlen=maxlen, cat_offset=True)
        self.key = (data_dir, batch_size, maxlen)
        self.test_loader = te
        self.n_items, self.n_cats = int(data["n_items"]), int(data["n_cats"])
        self.cold_items = set(int(i) for i in data["cold_items"])
        self.item2cat = data["item2cat"]
        self.cat_offset_applied = bool(data.get("cat_offset_applied"))
        n1 = self.n_items + 1
        self.item_cat = np.full(n1, -1, np.int64)          # -1 = padding / no category
        for i, c in self.item2cat.items():
            if 1 <= int(i) <= self.n_items:
                self.item_cat[int(i)] = int(c)
        if self.item_cat.max() > self.n_cats:
            raise DumpError(f"category id {self.item_cat.max()} > n_cats {self.n_cats}")
        self.is_cold_item = np.zeros(n1, bool)
        self.is_cold_item[[i for i in self.cold_items if 1 <= i <= self.n_items]] = True
        seen = np.zeros(n1, bool)
        for g in tr.dataset.graphs:
            seen[np.asarray(g["node_ids"], np.int64)] = True
            seen[int(g["target"])] = True
        seen[0] = False
        self.item_in_train = seen
        self.n_cold_in_train = int((seen & self.is_cold_item).sum())
        tg = te.dataset.graphs
        self.target = np.array([int(g["target"]) for g in tg], np.int64)
        self.sess_len_graph = np.array([len(g["seq_idx"]) for g in tg], np.int32)
        self.cats = np.array(sorted(set(int(c) for c in self.item2cat.values())), np.int64)
        pos = {int(c): k for k, c in enumerate(self.cats.tolist())}
        tcat = self.item_cat[self.target]
        self.target_cat_pos = np.array([pos.get(int(c), -1) for c in tcat], np.int64)


# ─── Models: rebuild exactly the scorer the run used for its test evaluation ──
def _load_ckpt(path: str):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def _cfg_get(cfg: dict, *keys, default=None):
    cur = cfg
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def identity_problems(s: Spec, ck: dict) -> list[str]:
    """Checkpoint vs JSON (same run, same flags)."""
    r, bad = s.r, []
    if ck.get("epoch") != r.get("best_epoch"):
        bad.append(f"checkpoint epoch {ck.get('epoch')!r} != JSON best_epoch {r.get('best_epoch')!r}")
    if s.family in ("catprocl", "srgnn"):
        cfg = ck.get("cfg") or {}
        want = {"ablation": r.get("method"), "seed": r.get("model_seed"), "cat_offset": True,
                "ckpt_rule": "corrected"}
        bad += [f"checkpoint cfg {k}={cfg.get(k)!r} != {v!r}" for k, v in want.items() if cfg.get(k) != v]
        for keys, jv in ((("catprocl", "lambda_proto"), r.get("lambda")),
                         (("catprocl", "mask_prob"), r.get("rho")),
                         (("catprocl", "perturbation_std"), 0.0)):
            cv = _cfg_get(cfg, *keys)
            if cv is None or abs(float(cv) - float(jv)) > 1e-12:
                bad.append(f"checkpoint cfg {'.'.join(keys)}={cv!r} != {jv!r}")
        if os.path.expanduser(str(_cfg_get(cfg, "data", "data_dir"))) != s.data_dir:
            bad.append(f"checkpoint cfg data.data_dir={_cfg_get(cfg, 'data', 'data_dir')!r} != {s.data_dir}")
        if s.family == "catprocl" and not ck.get("proto_bank"):
            bad.append("A11 checkpoint without proto_bank")
    else:
        a = ck.get("args") or {}
        if ck.get("run_stem") != s.stem:
            bad.append(f"checkpoint run_stem {ck.get('run_stem')!r} != {s.stem}")
        want = {"seed": r.get("model_seed"), "cat_offset": True, "ckpt_rule": "corrected"}
        bad += [f"checkpoint args {k}={a.get(k)!r} != {v!r}" for k, v in want.items() if a.get(k) != v]
        if os.path.expanduser(str(a.get("data_dir"))) != s.data_dir:
            bad.append(f"checkpoint args data_dir={a.get('data_dir')!r} != {s.data_dir}")
        pairs = ((("lambda_mask", r.get("lambda")), ("mask_prob", r.get("rho"))) if s.family == "m2trec"
                 else (("lambda_delta", r.get("lambda")),))
        for k, jv in pairs:
            if a.get(k) is None or abs(float(a[k]) - float(jv)) > 1e-12:
                bad.append(f"checkpoint args {k}={a.get(k)!r} != JSON {jv!r}")
    return bad


def loader_params(s: Spec, ck: dict) -> tuple[int, int]:
    """(batch_size, maxlen) of the run's test loader."""
    if s.family in ("catprocl", "srgnn"):
        cfg = ck["cfg"]
        return int(_cfg_get(cfg, "train", "batch_size")), int(_cfg_get(cfg, "data", "maxlen", default=0) or 0)
    a = ck["args"]
    return int(a["batch_size"]), int(a.get("maxlen") or 0)


class Scorer:
    """encode(batch) -> session vectors; W item rows; C category rows broadcast by full_eval (or None);
    as in train.py::_corrected_scorer and the scorer closures of m2trec.py / letitgo.py."""

    def __init__(self, s: Spec, ck: dict, B: Bundle, device):
        import torch
        from evaluation import ckpt_rule as CR
        self.family = s.family
        self.extra = {}
        # cuDNN flags of the run's process: train.py::set_seed sets deterministic; m2trec.py and
        # letitgo.py keep the defaults. Set per run, since one dump process serves every family.
        torch.backends.cudnn.deterministic = s.family in ("catprocl", "srgnn")
        torch.backends.cudnn.benchmark = False
        if s.family in ("catprocl", "srgnn"):
            from catprocl.model import SRGNNEncoder
            cfg = ck["cfg"]
            d = int(_cfg_get(cfg, "model", "hidden_size", default=128))
            model = SRGNNEncoder(n_items=B.n_items, d=d, n_steps=int(_cfg_get(cfg, "model", "n_gnn_steps", default=1)))
            model = model.to(device)
            model.load_state_dict({k: v.to(device) for k, v in ck["model"].items()})
            model.eval()
            self.base = model.all_item_embeddings().detach()
            if s.family == "catprocl":
                from catprocl.cold_inference import build_eval_item_embeddings
                from catprocl.prototype_bank import PrototypeBank
                pb = PrototypeBank(n_cats=B.n_cats, d=d, device=device, mode="ema",
                                   momentum=_cfg_get(cfg, "catprocl", "ema_momentum", default=0.99))
                pb.load_state_dict(ck["proto_bank"])
                self.W = build_eval_item_embeddings(self.base, pb, B.item2cat, B.cold_items, perturbation_std=0.0)
                self.C = torch.stack([pb.get(c) for c in range(B.n_cats + 1)]).detach()
            else:
                self.W, self.C = self.base, None
            self.encode = lambda b: model(b)[0]
        elif s.family == "m2trec":
            from baselines.m2trec import M2TRecModel, build_item_matrix
            a = ck["args"]
            model = M2TRecModel(n_items=B.n_items, n_cats=B.n_cats, d=a["d"], n_heads=a["n_heads"],
                                n_layers=a["n_layers"], dropout=a["dropout"]).to(device)
            model.load_state_dict({k: v.to(device) for k, v in ck["model"].items()})
            model.eval()
            i2c = torch.zeros(B.n_items + 1, dtype=torch.long, device=device)
            for iid, cid in B.item2cat.items():
                if 1 <= int(iid) <= B.n_items:
                    i2c[int(iid)] = int(cid)
            self.W = build_item_matrix(model, i2c, B.cold_items, B.n_items, device)
            self.C = model.cat_emb.weight.detach()
            self.cat_emb = self.C
            self.encode = model.encode
        else:
            from baselines.letitgo import LetItGoModel
            a = ck["args"]
            i2c = torch.zeros(B.n_items + 1, dtype=torch.long)
            for iid, cid in B.item2cat.items():
                if 1 <= int(iid) <= B.n_items:
                    i2c[int(iid)] = int(cid)
            model = LetItGoModel(n_items=B.n_items, n_cats=B.n_cats, item2cat_t=i2c, d=a["d"],
                                 n_layers=a["n_layers"], n_heads=a["n_heads"],
                                 maxlen=a["maxlen"] if a["maxlen"] > 0 else 50, dropout=a["dropout"]).to(device)
            model.load_state_dict({k: v.to(device) for k, v in ck["model"].items()})
            model.eval()
            self.W = model.all_item_embeddings().detach()
            bcols, bcats = CR.broadcast_plan(B.item2cat, B.cold_items, B.n_items, device)
            cold_W = model.cat_emb.weight.detach().clone()
            first = {}
            for i, c in zip(bcols.tolist(), bcats.tolist()):
                first.setdefault(c, i)
            if first:
                cold_W[list(first)] = self.W[list(first.values())]
            self.C = cold_W
            self.cat_emb = model.cat_emb.weight.detach()
            self.extra["max_abs_dev_cold_rows"] = (float((self.W[bcols] - cold_W[bcats]).abs().max())
                                                  if bcols.numel() else 0.0)
            self.maxlen = model.maxlen
            self.encode = model.encode
        self.zs, self.ts, self.lens = [], [], []

    def __call__(self, b):
        """Primary pass (called by ckpt_rule.full_eval on the real test loader); caches z_s."""
        z = self.encode(b)
        self.zs.append(z)
        self.ts.append(b["targets"].long())
        m = b["mask"]
        if self.family == "letitgo" and m.shape[1] > self.maxlen:
            m = m[:, -self.maxlen:]
        self.lens.append(m.sum(1).long())
        return z @ self.W.T, (z @ self.C.T if self.C is not None else None)


def _cached_pass(sc: Scorer, B: Bundle, device, W, C, mask_cold=False):
    """full_eval over the cached session vectors with item rows W and category rows C."""
    import torch
    from evaluation import ckpt_rule as CR
    cold_cols = torch.as_tensor(np.nonzero(B.is_cold_item)[0], device=device)
    batches = [{"targets": t, "_z": z} for z, t in zip(sc.zs, sc.ts)]

    def scorer(b):
        S = b["_z"] @ W.T
        if mask_cold:
            S[:, cold_cols] = float("-inf")
        return S, (b["_z"] @ C.T if C is not None else None)

    _, arr = CR.full_eval(scorer, batches, B.n_items, B.cold_items, B.item2cat, device=device, ks=(KMAX,))
    return arr["g"], arr["e"]


def _cat_means(B: Bundle, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-category (0..n_cats) float64 sums of `values` over items not cold, seen in train, with a
    category; returns (sums, counts)."""
    ok = B.item_in_train & ~B.is_cold_item & (B.item_cat >= 0)
    ok[0] = False
    idx = B.item_cat[ok]
    cnt = np.bincount(idx, minlength=B.n_cats + 1).astype(np.float64)
    if values.ndim == 1:
        sums = np.bincount(idx, weights=values[ok], minlength=B.n_cats + 1)
    else:
        sums = np.zeros((B.n_cats + 1, values.shape[1]), np.float64)
        np.add.at(sums, idx, values[ok])
    return sums, cnt


def derived_rows(sc: Scorer, B: Bundle, device) -> tuple[dict, dict]:
    """{mode: (W, C, mask_cold)} for the non-primary modes, plus diagnostics."""
    import torch
    from evaluation import ckpt_rule as CR
    bcols, bcats = CR.broadcast_plan(B.item2cat, B.cold_items, B.n_items, device)
    modes, diag = {}, {}
    if sc.family == "catprocl":
        P = sc.C
        nb = sc.base.norm(dim=1)
        sums, cnt = _cat_means(B, nb.double().cpu().numpy())
        warm_seen = B.item_in_train & ~B.is_cold_item
        warm_seen[0] = False
        gmean = float(nb.double().cpu().numpy()[warm_seen].mean())
        m_c = np.where(cnt > 0, sums / np.maximum(cnt, 1), gmean)
        scale = torch.as_tensor(m_c, dtype=P.dtype, device=device) / (P.norm(dim=1) + EPS)
        R1 = P * scale[:, None]
        W1 = sc.base.clone()
        if bcols.numel():
            W1[bcols] = R1[bcats]
        diag["n1_categories_global_fallback"] = int((cnt == 0).sum())
        modes["id_rows"] = (sc.base, None, False)
        modes["n1_s0"] = (W1, R1, False)
        modes["n2_s0"] = (sc.W / (sc.W.norm(dim=1, keepdim=True) + EPS), P / (P.norm(dim=1, keepdim=True) + EPS), False)
        modes["warm_coldmasked_s0"] = (sc.W, None, True)
    elif sc.family == "srgnn":
        sums, cnt = _cat_means(B, sc.base.double().cpu().numpy())
        R = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], 0.0)
        Rt = torch.as_tensor(R, dtype=sc.base.dtype, device=device)
        Wc = sc.base.clone()
        if bcols.numel():
            Wc[bcols] = Rt[bcats]
        diag["catmean_categories_zero"] = int((cnt[B.cats] == 0).sum()) if len(B.cats) else 0
        modes["catmean_s0"] = (Wc, Rt, False)
        modes["warm_coldmasked_s0"] = (sc.base, None, True)
    return modes, diag


def _cat_counts(sc: Scorer, B: Bundle, device) -> tuple[np.ndarray, np.ndarray]:
    """catg, cate: ties of the target category among the candidate categories (−1 = none)."""
    import torch
    from evaluation import tieaware
    gs, es, off = [], [], 0
    if sc.family == "catprocl":           # G1: sorted unique item2cat values, scores z_s · p_c
        cols = torch.as_tensor(B.cats, device=device)
        tcp = torch.as_tensor(B.target_cat_pos, device=device)
        for z in sc.zs:
            Sc = (z @ sc.C.T)[:, cols]
            tp = tcp[off:off + z.shape[0]]
            g, e = tieaware.counts_from_scores(Sc, tp.clamp(min=0))
            gs.append(torch.where(tp >= 0, g, -1)); es.append(torch.where(tp >= 0, e, -1))
            off += z.shape[0]
    else:                                  # m2trec (G1): categories 1..n_cats, scores h_s · cat_emb[c]
        ic = torch.as_tensor(np.maximum(B.item_cat, 0), device=device)
        for z, t in zip(sc.zs, sc.ts):
            tc = ic[t]
            Sc = z @ sc.cat_emb.T
            g, e = tieaware.counts_from_scores(Sc, tc.clamp(min=1), ignore_index=0)
            gs.append(torch.where(tc > 0, g, -1)); es.append(torch.where(tc > 0, e, -1))
    return (torch.cat(gs).cpu().numpy().astype(np.int32), torch.cat(es).cpu().numpy().astype(np.int32))


# ─── One run ──────────────────────────────────────────────────────────────────
def _num(x) -> float:
    return float(x) if isinstance(x, (int, float)) else float("nan")


def _test_npz_path(s: Spec) -> Path:
    p = Path(os.path.expanduser(str(s.r["test_npz"])))
    return p if p.is_absolute() else s.path.parent / p.name


def preflight(s: Spec, check_run) -> list[str]:
    """tools/check_run.py on the JSON (on-disk data_hash of its data_dir included)."""
    rep = check_run.check(str(s.path), data_dir=s.data_dir, skip_test=False, expect_branch="corrected",
                          expect_seed=s.ms, expect_partition_seed=s.ps)
    return [f"check_run: {f}" for f in rep["fails"]]


def dump_one(s: Spec, B_cache: dict, device, check_run) -> tuple[dict, dict]:
    """Return (arrays, meta) or raise DumpError. Nothing is written here."""
    import torch
    from evaluation import ckpt_rule as CR
    from evaluation import tieaware
    t0 = time.perf_counter()
    errs = preflight(s, check_run)
    ckp = s.r.get("checkpoint_path")
    if not ckp or not Path(ckp).is_file():
        errs.append(f"checkpoint {ckp!r} missing")
    tnp = _test_npz_path(s)
    if not tnp.is_file():
        errs.append(f"test npz {tnp} missing")
    if errs:
        raise DumpError("; ".join(errs))
    ck = _load_ckpt(ckp)
    errs = identity_problems(s, ck)
    if errs:
        raise DumpError("identity: " + "; ".join(errs))
    bs, maxlen = loader_params(s, ck)
    key = (s.data_dir, bs, maxlen)
    if B_cache.get("key") != key:
        B_cache.clear()
        B_cache["bundle"] = Bundle(s.data_dir, bs, maxlen)
        B_cache["key"] = key
    B: Bundle = B_cache["bundle"]
    tz = np.load(tnp, allow_pickle=False)
    tmeta = json.loads(str(tz["meta"]))
    if tmeta.get("run_stem") != s.stem or tmeta.get("split") != "test":
        raise DumpError(f"{tnp}: meta run_stem/split {tmeta.get('run_stem')}/{tmeta.get('split')} "
                        f"!= {s.stem}/test")
    out, chk, diag = {}, {}, {}
    with torch.no_grad():
        sc = Scorer(s, ck, B, device)
        diag.update(sc.extra)
        _, arr = CR.full_eval(sc, B.test_loader, B.n_items, B.cold_items, B.item2cat,
                              device=device, ks=(10, KMAX))
        prim = MODES[s.family][0]
        g0, e0 = arr["g"], arr["e"]
        g_re, e_re = _cached_pass(sc, B, device, sc.W, sc.C)
        modes, d2 = derived_rows(sc, B, device)
        diag.update(d2)
        ge = {prim: (g0, e0)}
        for M, (W, C, mc) in modes.items():
            ge[M] = _cached_pass(sc, B, device, W, C, mask_cold=mc)
        if s.family in ("catprocl", "m2trec"):
            out["catg"], out["cate"] = _cat_counts(sc, B, device)
        norm_rows = sc.base if s.family in ("catprocl", "srgnn") else sc.W
        out["norm_item"] = norm_rows.norm(dim=1).float().cpu().numpy().astype(np.float32)
        out["norm_session"] = torch.cat([z.norm(dim=1) for z in sc.zs]).float().cpu().numpy().astype(np.float32)
        out["norm_proto"] = (sc.C.norm(dim=1).float().cpu().numpy().astype(np.float32) if s.family == "catprocl"
                             else np.zeros(B.n_cats + 1, np.float32))
        if s.family in ("m2trec", "letitgo"):
            out["norm_cat_emb"] = sc.cat_emb.norm(dim=1).float().cpu().numpy().astype(np.float32)
        lens = torch.cat(sc.lens).cpu().numpy().astype(np.int32)
        n_bcols = int(CR.broadcast_plan(B.item2cat, B.cold_items, B.n_items, "cpu")[0].numel())
        del sc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    N = len(B.target)
    is_cold = B.is_cold_item[B.target]
    for M in MODES[s.family]:
        g, e = ge[M]
        if M == "warm_coldmasked_s0":
            g = np.where(is_cold, -1, g)
            e = np.where(is_cold, -1, e)
        if g.max(initial=0) >= 2 ** 31 or e.max(initial=0) >= 2 ** 31:
            raise DumpError(f"int32 overflow in mode {M}")
        out["g__" + M] = g.astype(np.int32)
        out["e__" + M] = e.astype(np.int32)
        out["index_rank__" + M] = np.full(N, -1, np.int32)
    pad = ITEM_CAT_PAD[s.family]
    item_cat = np.where(B.item_cat < 0, pad, B.item_cat).astype(np.int64)
    out.update(target=B.target.copy(), is_cold=is_cold, target_cat=item_cat[B.target],
               sess_len=(B.sess_len_graph if s.family in ("catprocl", "srgnn") else lens),
               qid=np.arange(N, dtype=np.int64), n_items=np.int64(B.n_items), item_cat=item_cat,
               is_cold_item=B.is_cold_item.copy(), item_in_train=B.item_in_train.copy())

    # ---------------- hard check
    jt = s.r["test"]
    em = tieaware.expected_metrics(out["g__" + prim], out["e__" + prim], (10, KMAX))

    def c(name, exp, got, ok):
        chk[name] = {"expected": exp, "got": got, "pass": bool(ok)}

    # contract: HR@20 Overall / Cold; HR@10 and MRR@20 added (HR@20 alone is 1.0 on tiny catalogues)
    for metric in (f"HR@{KMAX}", "HR@10", f"MRR@{KMAX}"):
        for prefix, m in (("", np.ones(N, bool)), ("Cold_", is_cold)):
            got = float(em[metric][m].mean()) if m.any() else 0.0
            c(f"{prefix}{metric}_vs_json", jt.get(prefix + metric), got,
              abs(got - _num(jt.get(prefix + metric))) <= TOL_HR)

    c("target_eq_test_npz", "equal", int((arr["target"] != tz["target"]).sum()) if len(tz["target"]) == N
      else "length differs", len(tz["target"]) == N and np.array_equal(arr["target"], tz["target"]))
    c("target_eq_test_graphs", "equal", "", np.array_equal(arr["target"], B.target))
    c("is_cold_eq_test_npz", "equal", "", len(tz["is_cold"]) == N and np.array_equal(arr["is_cold"], tz["is_cold"])
      and np.array_equal(is_cold, tz["is_cold"]))
    c(f"g_{prim}_eq_test_npz", "equal", int((g0 != tz["g"]).sum()) if len(tz["g"]) == N else "length differs",
      len(tz["g"]) == N and np.array_equal(g0.astype(np.int64), tz["g"].astype(np.int64)))
    c(f"e_{prim}_eq_test_npz", "equal", int((e0 != tz["e"]).sum()) if len(tz["e"]) == N else "length differs",
      len(tz["e"]) == N and np.array_equal(e0.astype(np.int64), tz["e"].astype(np.int64)))
    c("primary_recomputed_from_cached_z", "equal", "",
      np.array_equal(g_re, g0) and np.array_equal(e_re, e0))
    c("n_overall_vs_json", jt.get("n_overall"), N, jt.get("n_overall") == N)
    c("n_cold_vs_json", jt.get("n_cold"), int(is_cold.sum()), jt.get("n_cold") == int(is_cold.sum()))
    exp_b = 0 if s.family == "srgnn" else n_bcols
    c("n_cold_broadcast_columns_vs_json", jt.get("n_cold_broadcast_columns"), exp_b,
      jt.get("n_cold_broadcast_columns") == exp_b)
    c("n_cold_items_seen_in_train", 0, B.n_cold_in_train, B.n_cold_in_train == 0)
    c("cat_offset_applied_vs_json", s.r.get("cat_offset_applied"), B.cat_offset_applied,
      bool(s.r.get("cat_offset_applied")) == B.cat_offset_applied)
    bad = [k for k, v in chk.items() if not v["pass"]]
    if bad:
        raise DumpError("HARD CHECK FAILED: " + "; ".join(f"{k} (expected {chk[k]['expected']!r}, "
                                                          f"got {chk[k]['got']!r})" for k in bad))

    diag.update(n_cold_items_seen_in_train=B.n_cold_in_train, n_designated_cold=n_bcols,
                seconds=round(time.perf_counter() - t0, 3))
    head = G.git_head(REPO)
    meta = {
        "schema": SCHEMA, "label": LABEL, "branch": "corrected", "run_stem": s.stem,
        "family": s.family, "method": s.r["method"], "variant": s.variant, "variant_source": s.variant_src,
        "dataset": s.ds, "dataset_tag": s.r["dataset"], "partition": s.p, "partition_seed": s.ps,
        "model_seed": s.ms, "split": f"partition {s.p} (partition seed {s.ps}, cold_20_p{s.ps})",
        "sigma": 0.0, "lambda": s.r.get("lambda"), "rho": s.r.get("rho"), "use_amp": False,
        "ckpt_path": str(Path(ckp).resolve()), "ckpt_sha256_16": G.sha256_file(ckp)[:16],
        "best_epoch": s.r.get("best_epoch"), "result_json": str(s.path),
        "test_npz": str(tnp), "test_npz_sha256_16": G.sha256_file(tnp)[:16],
        "data_dir": s.data_dir, "data_hash": s.r.get("data_hash"), "data_hash_full": s.r.get("data_hash_full"),
        "data_hash_verified_on_disk": True,      # tools/check_run.py --data_dir passed above
        "cache_dir": _cache_dir(s.data_dir, maxlen), "batch_size": bs, "maxlen": maxlen,
        "code_dir": str(REPO), "code_commit": head, "code_dirty": G.git_dirty(REPO),
        "train_commit": s.r.get("train_commit"),
        "same_commit_as_run": bool(head) and str(s.r.get("train_commit") or "").split("+")[0] == head,
        "evaluator_version": CR.EVALUATOR_VERSION,
        "evaluator": f"{CR.EVALUATOR_VERSION} via evaluation/ckpt_rule.full_eval (primary = the run's test pass)",
        "modes": list(MODES[s.family]), "primary_mode": prim, "noise_modes": [],
        "index_rank_semantics": INDEX_RANK_NOTE,
        "broadcast": "cold items with a category: column = score of the category row (computed once per "
                     "category, ckpt_rule.full_eval); modes without category rows (id_rows, base of srgnn, "
                     "warm_coldmasked_s0) are not broadcast",
        "categories": ("catg/cate over the sorted unique corrected item2cat values, scores z_s . p_c"
                       if s.family == "catprocl" else
                       "catg/cate over categories 1..n_cats, scores h_s . cat_emb[c]; -1 when the target "
                       "category is 0" if s.family == "m2trec" else "none"),
        "category_ids": "corrected (after --cat_offset)",
        "item_cat_padding_value": ITEM_CAT_PAD[s.family],
        "sess_len": ("len(seq_idx) of the test graph" if s.family in ("catprocl", "srgnn") else
                     "valid positions the model sees (letitgo: after its [:, -maxlen:] cut)"),
        "eps": EPS, "checks": chk, "diag": diag,
        "torch": torch.__version__, "device": (torch.cuda.get_device_name(0) if str(device).startswith("cuda")
                                               else "cpu"),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out["meta"] = np.array(json.dumps(meta, default=str))
    return out, meta


def write_npz(dst: Path, out: dict) -> None:
    """Atomic, never overwrites (os.link fails when dst exists)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.stem}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **out)
    try:
        os.link(tmp, dst)
    finally:
        os.unlink(tmp)


def check_dump_manifest(path: Path) -> None:
    if path.exists():
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if tuple(header) != MANIFEST_COLS:
            raise SystemExit(f"{path}: header {header} != {list(MANIFEST_COLS)}")


def manifest_append(path: Path, s: Spec) -> None:
    check_dump_manifest(path)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(MANIFEST_COLS)
        w.writerow([s.ds, s.family, s.variant, s.p, s.ps, s.ms, s.stem, str(s.path), str(s.npz),
                    s.data_dir, LABEL])


# ─── Task files (one per dataset, staging only) ───────────────────────────────
def render_dump_task(ds: str, a, code: Path, head: str) -> tuple[str, str]:
    in_dir = Path(os.path.expanduser(a.results_root)).resolve() / ds
    dump_root = out_guard(a.dump_root, "--dump_root")
    cmd = [a.python, str(code / "tools/g3/dump_partition.py"), str(in_dir), "--datasets", ds,
           "--dump_root", str(dump_root), "--device", "cuda"]
    if a.runs_manifest:
        cmd += ["--runs_manifest", str(Path(os.path.expanduser(a.runs_manifest)).resolve())]
    if a.locked_config:
        cmd += ["--locked_config", str(Path(os.path.expanduser(a.locked_config)).resolve())]
    text = f"""#!/usr/bin/env bash
# G3 task (step 3.7, partition dumps, eval only) written by tools/g3/dump_partition.py; regenerate instead of editing.
# dataset: {ds} | inputs: {in_dir} | dump_root: {dump_root}
# code: {code} @ {head}
set -uo pipefail
export PYTHONDONTWRITEBYTECODE=1
PY={shlex.quote(a.python)}
CODE={shlex.quote(str(code))}
fail() {{ echo "GUARD FAIL: $*" >&2; exit 3; }}
# 1) code guard: clean checkout at the generation commit, protocol v2 (as the E4 tasks)
GS=$(git -C "$CODE" status --porcelain 2>&1) || fail "git status failed in $CODE: $GS"
[[ -z "$GS" ]] || fail "uncommitted changes in $CODE"
HEAD=$(git -C "$CODE" rev-parse HEAD 2>/dev/null) || fail "git rev-parse failed in $CODE"
[[ "$HEAD" == "{head}" ]] || fail "HEAD $HEAD != {head}"
PV=$(cd "$CODE" && "$PY" -c 'from catprocl import run_meta; print(run_meta.PROTOCOL_VERSION)') || fail "cannot import catprocl.run_meta"
[[ "$PV" == "v2" ]] || fail "run_meta.PROTOCOL_VERSION=$PV, expected v2"
# 2) inputs: the E4 results of this dataset
[[ -d {shlex.quote(str(in_dir))} ]] || fail "no E4 results directory {in_dir}"
# 3) dump on the GPU (the queue holds gpu.lock); existing npz are skipped; any failed hard check -> exit 1
cd "$CODE"
{shlex.join(cmd)}
exit $?
"""
    return f"{TASK_PRIO}_{TASK_SLUG}_{ds}.task", text


def make_tasks(a) -> dict:
    out = G.staging_dir(a.make_tasks)
    if not a.code_dir:
        raise SystemExit("--make_tasks needs --code_dir (the committed checkout the task runs from)")
    code = Path(os.path.expanduser(a.code_dir)).resolve()
    for rel in ("tools/g3/dump_partition.py", "catprocl/run_meta.py", "evaluation/ckpt_rule.py"):
        if not (code / rel).is_file():
            raise SystemExit(f"--code_dir {code}: {rel} missing")
    head = a.expect_head or G.git_head(code)
    if not head or not re.fullmatch(r"[0-9a-f]{7,40}", head):
        raise SystemExit(f"code commit {head!r} is not a hex commit hash; pass --expect_head")
    if G.git_dirty(code):
        print(f"WARNING: {code} has uncommitted changes now; every task refuses to run until the "
              f"checkout is clean at {head}.", file=sys.stderr)
    if a.locked_config:
        G.validate_locked(a.locked_config, require_locked=True, datasets=a.datasets)
    rendered = [(ds,) + render_dump_task(ds, a, code, head) for ds in a.datasets]
    conflicts = [n for _, n, t in rendered if (out / n).exists() and (out / n).read_text() != t]
    if conflicts:
        raise SystemExit(f"{len(conflicts)} task file(s) already exist in {out} with different "
                         f"content, e.g. {conflicts[0]}; remove them or use another directory")
    out.mkdir(parents=True, exist_ok=True)
    new = same = 0
    for _, n, t in rendered:
        if (out / n).exists():
            same += 1
            continue
        (out / n).write_text(t)
        new += 1
    with open(out / INDEX_NAME, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "dataset", "inputs", "dump_root", "code_head"])
        for ds, n, _ in rendered:
            w.writerow([n, ds, str(Path(os.path.expanduser(a.results_root)).resolve() / ds),
                        str(out_guard(a.dump_root, "--dump_root")), head])
    return {"out": str(out), "new": new, "unchanged": same, "total": len(rendered),
            "index": str(out / INDEX_NAME)}


# ─── Main ─────────────────────────────────────────────────────────────────────
def process_one(s: Spec, a, rep: dict, device, check_run, B_cache: dict, manifest: Path) -> dict:
    """Dump one run (or skip / report it); updates the counters of `rep`; returns its report row."""
    row = {"run_stem": s.stem, "family": s.family, "variant": s.variant, "dataset": s.ds,
           "partition": s.p, "json": str(s.path), "npz": str(s.npz) if s.npz else None}
    if s.errors:
        row.update(status="FAILED", error="; ".join(s.errors))
    elif s.npz.exists():
        row["status"] = "skip (npz exists)"
    elif a.dry_run:
        row["status"] = "would dump"
    else:
        try:
            out, meta = dump_one(s, B_cache, device, check_run)
            write_npz(s.npz, out)
            manifest_append(manifest, s)
            row.update(status="written", seconds=meta["diag"]["seconds"])
        except DumpError as e:
            row.update(status="FAILED", error=str(e))
        except Exception as e:  # noqa: BLE001 — report and continue with the next run
            row.update(status="FAILED", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
    key = {"FAILED": "failed", "written": "written", "skip (npz exists)": "skipped_existing"}.get(row["status"])
    if key:
        rep[key] += 1
    return row


def pick_device(want: str):
    import torch
    if want == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if want == "cuda":
        raise SystemExit("--device cuda requested but CUDA is not available")
    return torch.device("cpu")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", help="result JSONs, globs or directories (default --results_root)")
    ap.add_argument("--results_root", default=str(DEFAULT_INPUT))
    ap.add_argument("--dump_root", default=str(DEFAULT_DUMP_ROOT))
    ap.add_argument("--locked_config", default=None, help="locked configuration (A11 variant from criteria)")
    ap.add_argument("--runs_manifest", default=str(G.DEFAULT_MANIFEST),
                    help="revision/runs_manifest.csv (A11 variant from exp_code); '' = do not read")
    ap.add_argument("--datasets", nargs="+", default=list(G.DATASETS), choices=list(G.DATASETS))
    ap.add_argument("--partitions", nargs="+", type=int, default=list(range(1, G.N_PARTITIONS + 1)))
    ap.add_argument("--families", nargs="+", default=list(FAMILY_ORDER), choices=list(FAMILY_ORDER))
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--dry_run", action="store_true", help="list what would be dumped; write nothing")
    ap.add_argument("--make_tasks", default=None, metavar="STAGING",
                    help="write one queue task per dataset into this staging directory (~/g1_out refused)")
    ap.add_argument("--code_dir", default=None, help="--make_tasks: committed checkout the tasks run from")
    ap.add_argument("--expect_head", default=None, help="--make_tasks: commit the tasks require")
    ap.add_argument("--python", default=G.DEFAULT_PY)
    a = ap.parse_args(argv)
    dump_root = out_guard(a.dump_root, "--dump_root")
    if a.make_tasks:
        print(json.dumps(make_tasks(a), indent=1))
        return 0
    vs = VariantSource(a.locked_config, a.runs_manifest or None)
    specs = [resolve(p, vs, dump_root) for p in collect_jsons(a.inputs, a.results_root)]
    specs = [s for s in specs if (not s.ds or s.ds in a.datasets) and (not s.p or s.p in a.partitions)
             and (not s.family or s.family in a.families)]
    by_stem = {}
    for s in specs:
        by_stem.setdefault(s.stem, []).append(s)
    for stem, ss in by_stem.items():
        if len(ss) > 1:
            for s in ss:
                s.errors.append(f"{len(ss)} JSONs carry run_stem {stem} (rerun?): {[str(x.path) for x in ss]}")
    specs.sort(key=lambda s: (s.data_dir, FAMILY_ORDER.index(s.family) if s.family else 9, s.stem))
    rep = {"dump_root": str(dump_root), "dry_run": a.dry_run, "n_inputs": len(specs),
           "written": 0, "skipped_existing": 0, "failed": 0, "runs": []}
    device = None if a.dry_run else pick_device(a.device)
    check_run = None if a.dry_run else G.load_check_run()
    rep["device"] = str(device) if device is not None else None
    manifest = dump_root / MANIFEST_NAME
    check_dump_manifest(manifest)
    B_cache: dict = {}
    for s in specs:
        with contextlib.redirect_stdout(sys.stderr):      # stdout carries only the JSON report
            row = process_one(s, a, rep, device, check_run, B_cache, manifest)
        rep["runs"].append(row)
        print(f"[{row['status']}] {s.stem}" + (f" — {row['error']}" if row.get("error") else ""),
              file=sys.stderr, flush=True)
    print(json.dumps(rep, indent=1))
    return 1 if rep["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
