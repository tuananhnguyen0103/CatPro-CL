"""
run_meta.py — run provenance helpers for the revision branch (plan v4 step 1.1)
------------------------------------------------------------------------------
Shared by catprocl/train.py, baselines/m2trec.py, baselines/letitgo.py and
tools/check_run.py.

  * setup_determinism()  : --deterministic flag (S-item E10 / plan step 1.1)
  * data_hash()          : sha256 over the 7 unified files of the evaluated directory
                           (protocol.md §1.8 draft for `data_hash`)
  * run_stem()           : checkpoint / run name that encodes lambda, rho, sigma,
                           partition seed and model seed (S6, protocol.md §1.9)
  * provenance()         : the provenance fields every new result JSON carries
                           (protocol.md §1.8)

G2 prep (2026-10-30): partition slot may be a string (VCP runs: "vcp4242", P1-Q9 provisional
default); corrected-branch M2TRec runs get their own stem slots mp{mask_prob}_lm{lambda_mask}
(P1-Q9 provisional default); `train_commit` (P1-Q8) and the full 64-hex `data_hash_full` are
written next to the 16-hex `data_hash` used by runs_manifest.csv; `ckpt_rule` and
`evaluator_version` are passed by the caller (evaluation/ckpt_rule.py for the corrected rule).

Nothing here changes training. Legacy behaviour is unchanged unless a new flag is set.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# v1 approved at G0 (2026-10-30), committed 2026-11-06 (5b63c40). v2 approved at G2 (relayed by the
# corresponding author 2026-11-06); its commit hash is recorded in revision/decisions.md.
PROTOCOL_VERSION = "v2"

# The 7 unified files of a cold_NN directory (README "Data format").
DATA_FILES = (
    "sessions_train.txt",
    "sessions_val.txt",
    "sessions_test.txt",
    "item2cat.json",
    "cat2items.json",
    "cat_parent.json",
    "meta.json",
)

# Original checkpoint-selection rule of each method (protocol.md §1.1.2).
# The common corrected rule (§1.1.1) lives in evaluation/ckpt_rule.py (--ckpt_rule corrected).
CKPT_RULES = {
    "catprocl": "legacy_original:val_HR@20_full_catalogue_all_item_embeddings_strict_gt",
    "m2trec":   "legacy_original:val_HR@20_full_catalogue_build_item_matrix_strict_gt",
    "letitgo":  "legacy_original:val_HR@20_full_catalogue_all_item_embeddings_strict_gt",
}

REQUIRED_KEYS = (
    "dataset", "method", "branch", "model_seed", "partition_seed",
    "lambda", "rho", "sigma", "run_stem",
    "data_hash", "use_amp", "ckpt_rule", "evaluator_version",
    "protocol_version", "commit", "code_sha256",
    "cat_offset", "cat_offset_applied", "deterministic", "skip_test",
)

# Extra fields required for corrected-branch JSONs (G2 prep; P1-Q8: train_commit).
REQUIRED_KEYS_CORRECTED = ("train_commit", "data_hash_full", "vcp", "selection")

VCP_PARTITION_SLOT = "vcp4242"   # P1-Q9 provisional default (VCP built on split 42, C_val seed 4242)


def setup_determinism(enabled: bool) -> None:
    """--deterministic: deterministic kernels; raises on ops without one.

    CUBLAS_WORKSPACE_CONFIG must be set before the first cuBLAS call, so callers
    invoke this right after argument parsing, before any CUDA work.
    """
    if not enabled:
        return
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def file_sha256(path: str | os.PathLike, n: int | None = 16) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n] if n else h.hexdigest()


def data_hash(data_dir: str, full: bool = False) -> tuple[str, dict]:
    """sha256 over the 7 unified files (name + NUL + bytes, fixed order).

    Returns (hash16, {file: sha16 or None}); with full=True the first element is the
    full 64-hex digest. A missing file contributes its name and the marker b"<missing>",
    so the hash still identifies the directory state.
    """
    data_dir = os.path.expanduser(data_dir)
    h = hashlib.sha256()
    per_file = {}
    for name in DATA_FILES:
        fp = os.path.join(data_dir, name)
        h.update(name.encode() + b"\0")
        if os.path.isfile(fp):
            fh = hashlib.sha256()
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
                    fh.update(chunk)
            per_file[name] = fh.hexdigest()[:16]
        else:
            h.update(b"<missing>")
            per_file[name] = None
        h.update(b"\0")
    return (h.hexdigest() if full else h.hexdigest()[:16]), per_file


def read_meta(data_dir: str) -> dict:
    """meta.json of a data directory, or {} when absent/unreadable."""
    import json
    fp = os.path.join(os.path.expanduser(data_dir), "meta.json")
    try:
        with open(fp) as f:
            return json.load(f)
    except Exception:
        return {}


def is_vcp_dir(data_dir: str) -> bool:
    """A validation-cold-protocol directory written by preprocessing/build_vcp.py."""
    return isinstance(read_meta(data_dir).get("vcp"), dict)


def _norm_partition(p):
    """Partition slot value: int for split 42 / cold_NN_p{seed}; 'vcp4242' for VCP."""
    if isinstance(p, str) and not p.lstrip("-").isdigit():
        return p
    return int(p)


def infer_partition_seed(data_dir: str, explicit=None):
    """Partition seed: explicit flag > meta.json `partition_seed` > `cold_NN_p{seed}` dir name
    > 42 (legacy cold_NN). VCP directories carry partition_seed = "vcp4242" in meta.json."""
    if explicit is not None:
        return _norm_partition(explicit)
    mp = read_meta(data_dir).get("partition_seed")
    if mp is not None:
        return _norm_partition(mp)
    m = re.search(r"cold_\d+_p(\d+)", os.path.expanduser(data_dir).rstrip("/"))
    return int(m.group(1)) if m else 42


def run_stem(dataset, method, branch, lam, rho, sigma, partition_seed, model_seed) -> str:
    """{dataset}_{method}_{branch}_l{λ:.2f}_r{ρ:.2f}_s{σ:.2f}_p{partition_seed}_m{model_seed}

    Corrected-branch M2TRec (E5b tunes mask_prob and λ_mask): the l/r slots become
    mp{mask_prob:.2f}_lm{lambda_mask:.2f} (P1-Q9 provisional default), with lam = λ_mask and
    rho = mask_prob as recorded in the JSON. Legacy M2TRec stems are unchanged."""
    if method == "M2TRec" and branch == "corrected":
        slots = f"mp{float(rho):.2f}_lm{float(lam):.2f}"
    else:
        slots = f"l{float(lam):.2f}_r{float(rho):.2f}"
    return (f"{dataset}_{method}_{branch}_{slots}"
            f"_s{float(sigma):.2f}_p{_norm_partition(partition_seed)}_m{int(model_seed)}")


def unique_path(path: str) -> str:
    """Never overwrite an existing file: x.pt → x_v2.pt, x_v3.pt, ..."""
    if not os.path.exists(path):
        return path
    base, ext = os.path.splitext(path)
    v = 2
    while os.path.exists(f"{base}_v{v}{ext}"):
        v += 1
    return f"{base}_v{v}{ext}"


def code_commit() -> str | None:
    """HEAD of the repo the code runs from, with '+dirty' when the tree has changes."""
    try:
        head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip()
        if not head:
            return None
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain",
                                "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except Exception:
        return None


def evaluator_version() -> str:
    sha = file_sha256(REPO_ROOT / "evaluation" / "evaluator.py")
    return f"legacy_index_order_topk@evaluation/evaluator.py:{sha}"


def branch_of(cat_offset: bool) -> str:
    """Branch is derived from the S18 flag: --cat_offset ON = corrected, OFF = legacy."""
    return "corrected" if cat_offset else "legacy"


def provenance(*, dataset, method, method_key, script_path, data_dir,
               model_seed, partition_seed, lam, rho, sigma,
               use_amp, cat_offset, cat_offset_applied, deterministic, skip_test,
               checkpoint_path=None, max_epochs=None,
               ckpt_rule=None, evaluator=None) -> dict:
    """ckpt_rule / evaluator: None = the method's legacy rule and the legacy evaluator string."""
    branch = branch_of(cat_offset)
    dh, per_file = data_hash(data_dir)
    dh_full, _ = data_hash(data_dir, full=True)
    commit = code_commit()
    return {
        "method": method,
        "branch": branch,
        "model_seed": int(model_seed),
        "partition_seed": _norm_partition(partition_seed),
        "lambda": float(lam),
        "rho": float(rho),
        "sigma": float(sigma),
        "run_stem": run_stem(dataset, method, branch, lam, rho, sigma, partition_seed, model_seed),
        "data_dir": os.path.expanduser(data_dir),
        "data_hash": dh,
        "data_hash_full": dh_full,
        "data_files_sha256": per_file,
        "vcp": is_vcp_dir(data_dir),
        "use_amp": bool(use_amp),
        "ckpt_rule": ckpt_rule or CKPT_RULES[method_key],
        "evaluator_version": evaluator or evaluator_version(),
        "protocol_version": PROTOCOL_VERSION,
        "commit": commit,
        "train_commit": commit,
        "code_sha256": file_sha256(script_path),
        "cat_offset": bool(cat_offset),
        "cat_offset_applied": bool(cat_offset_applied),
        "deterministic": bool(deterministic),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "skip_test": bool(skip_test),
        "checkpoint_path": checkpoint_path,
        "max_epochs": max_epochs,
    }
