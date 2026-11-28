"""
build_vcp.py — validation-cold protocol (VCP) directory (plan v4 §8.2, step 2.1)
--------------------------------------------------------------------------------
Builds `<dataset>_unified/vcp/` next to the development split (`cold_20/`, partition seed 42),
in the same 7-file format, so that catprocl/train.py (A11, A1 = SR-GNN), baselines/m2trec.py and
baselines/letitgo.py train on it unchanged (they read it through catprocl/data_loader.py, which
calls preprocessing/build_graphs.py on first use).

Inputs (read only): the split-42 directory. C_test = meta.cold_items of that directory.
Its sessions_train.txt / sessions_val.txt already have C_test removed from every session (and
sessions shorter than 2 dropped) by preprocessing/cold_start_split.py::apply_cold_to_sessions.

Rules (plan v4 §8.2; protocol v2 draft §2.1):
  C_val  For each category c (item2cat.json; categories visited in ascending integer id):
         m_c = number of items of c that are not in C_test and occur (any position) in the
         split-42 train sessions. If m_c >= 2, choose n_c = max(1, floor(m_c / 10)) of them:
         candidates sorted ascending, shuffled in place with ONE random.Random(4242) shared
         across categories, first n_c taken. If m_c < 2, none (the RNG is not advanced).
  Train  remove C_test and C_val from every train session; drop sessions with < 2 items.
  Val    remove C_test from the whole session and drop sessions with < 2 items; then remove
         C_val from the prefix (session[:-1]) but keep the target; drop the session when the
         prefix becomes empty (same rule as the test split in cold_start_split.py:111-117).
         A query whose target is in C_val is val-cold.
  Test   sessions_test.txt is written EMPTY (0 bytes): no VCP run computes a test number.
  Meta   meta.json = split-42 meta with cold_items = sorted(C_val ∪ C_test) (read by the data
         loader: prototype initialisation, PSM cold-category mask, cold candidates), n_train,
         n_val, n_test = 0, partition_seed = "vcp4242", and a `vcp` block (seed, fraction,
         C_val list, source hash). item2cat / cat2items / cat_parent are copied byte for byte.

The output directory must not exist or be empty; nothing in the source directory is written.

Usage:
  python preprocessing/build_vcp.py --src_dir ~/data/retailrocket_unified/cold_20 \
      --out_dir ~/data/retailrocket_unified/vcp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from fractions import Fraction
from pathlib import Path

BUILDER_VERSION = "build_vcp@1.0"
VCP_SEED = 4242
VCP_FRACTION = Fraction(1, 10)
VCP_PARTITION_SLOT = "vcp4242"
SEVEN_FILES = ("sessions_train.txt", "sessions_val.txt", "sessions_test.txt",
               "item2cat.json", "cat2items.json", "cat_parent.json", "meta.json")
COPIED = ("item2cat.json", "cat2items.json", "cat_parent.json")


# ─── I/O (same text format as cold_start_split.py) ────────────────────────────
def load_sessions(fpath) -> list[list[int]]:
    out = []
    with open(fpath) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(list(map(int, line.split())))
    return out


def write_sessions(sessions, fpath) -> None:
    with open(fpath, "w") as f:
        for s in sessions:
            f.write(" ".join(map(str, s)) + "\n")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_hash(d) -> tuple[str, str]:
    """(hash16, hash64) over the 7 unified files, same definition as catprocl/run_meta.data_hash."""
    h = hashlib.sha256()
    for name in SEVEN_FILES:
        fp = os.path.join(d, name)
        h.update(name.encode() + b"\0")
        if os.path.isfile(fp):
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        else:
            h.update(b"<missing>")
        h.update(b"\0")
    return h.hexdigest()[:16], h.hexdigest()


# ─── Rules ────────────────────────────────────────────────────────────────────
def n_val_for(m: int, fraction: Fraction = VCP_FRACTION) -> int:
    """max(1, floor(fraction * m)) if m >= 2 else 0 (exact integer arithmetic)."""
    if m < 2:
        return 0
    return max(1, (m * fraction.numerator) // fraction.denominator)


def train_items_by_category(train_sessions, item2cat: dict, c_test: set) -> tuple[dict, list]:
    """{cat: sorted items of cat not in C_test that occur in train}, items without a category."""
    seen = {it for s in train_sessions for it in s}
    by_cat: dict[int, list[int]] = {}
    no_cat = []
    for it in sorted(seen):
        if it in c_test:
            continue
        c = item2cat.get(it)
        if c is None:
            no_cat.append(it)
            continue
        by_cat.setdefault(int(c), []).append(it)
    return by_cat, no_cat


def select_c_val(by_cat: dict, all_cats, seed: int = VCP_SEED,
                 fraction: Fraction = VCP_FRACTION) -> tuple[set, list]:
    """C_val and one record per category (every category of item2cat, m_c = 0 included)."""
    rng = random.Random(seed)
    c_val: set[int] = set()
    records = []
    for c in sorted(set(int(x) for x in all_cats) | set(by_cat)):
        cands = sorted(by_cat.get(c, []))
        m = len(cands)
        n = n_val_for(m, fraction)
        chosen = []
        if n > 0:
            rng.shuffle(cands)
            chosen = sorted(cands[:n])
            c_val.update(chosen)
        records.append({"cat": c, "m_c": m, "n_c": n, "c_val": chosen})
    return c_val, records


def apply_train(sessions, c_test: set, c_val: set) -> tuple[list, int]:
    """Remove C_test ∪ C_val everywhere; drop sessions with < 2 items. Returns (kept, n_dropped)."""
    drop = c_test | c_val
    out = []
    for s in sessions:
        f = [it for it in s if it not in drop]
        if len(f) >= 2:
            out.append(f)
    return out, len(sessions) - len(out)


def apply_val(sessions, c_test: set, c_val: set) -> tuple[list, dict]:
    """C_test out of the whole session (drop < 2); C_val out of the prefix, target kept
    (drop when the prefix is empty)."""
    out = []
    n_drop_ctest = n_drop_prefix = 0
    for s in sessions:
        s1 = [it for it in s if it not in c_test]
        if len(s1) < 2:
            n_drop_ctest += 1
            continue
        prefix = [it for it in s1[:-1] if it not in c_val]
        if len(prefix) >= 1:
            out.append(prefix + [s1[-1]])
        else:
            n_drop_prefix += 1
    return out, {"dropped_ctest_lt2": n_drop_ctest, "dropped_empty_prefix": n_drop_prefix}


# ─── Checks (raise AssertionError on any violation) ──────────────────────────
def verify(train_vcp, val_vcp, test_vcp_path, c_test: set, c_val: set, src_train_items: set) -> dict:
    train_items = {it for s in train_vcp for it in s}
    val_all = {it for s in val_vcp for it in s}
    val_prefix = {it for s in val_vcp for it in s[:-1]}
    checks = {
        "c_val_disjoint_c_test": not (c_val & c_test),
        "c_val_subset_of_split42_train_items": c_val <= src_train_items,
        "no_c_val_in_train": not (c_val & train_items),
        "no_c_test_in_train": not (c_test & train_items),
        "no_c_test_in_val": not (c_test & val_all),
        "no_c_val_in_val_prefix": not (c_val & val_prefix),
        "all_train_sessions_len_ge_2": all(len(s) >= 2 for s in train_vcp),
        "all_val_sessions_len_ge_2": all(len(s) >= 2 for s in val_vcp),
        "test_file_empty": os.path.getsize(test_vcp_path) == 0 if test_vcp_path else True,
    }
    bad = [k for k, ok in checks.items() if not ok]
    assert not bad, f"VCP checks failed: {bad}"
    return checks


# ─── Build ────────────────────────────────────────────────────────────────────
def build(src_dir: str, out_dir: str, seed: int = VCP_SEED, fraction: Fraction = VCP_FRACTION,
          overwrite: bool = False) -> dict:
    src = Path(os.path.expanduser(src_dir)).resolve()
    out = Path(os.path.expanduser(out_dir)).resolve()
    if out == src or src in out.parents:
        raise SystemExit("out_dir must not be src_dir or lie inside it (src is never written)")
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise SystemExit(f"Refusing to write into non-empty {out} (never overwrite).")
    for n in SEVEN_FILES:
        if not (src / n).is_file():
            raise SystemExit(f"missing {src / n}")
    src_hash16, src_hash64 = dir_hash(str(src))
    src_file_sha = {n: sha256_file(src / n) for n in SEVEN_FILES}

    meta = json.load(open(src / "meta.json"))
    item2cat = {int(k): int(v) for k, v in json.load(open(src / "item2cat.json")).items()}
    c_test = set(int(i) for i in meta["cold_items"])
    train = load_sessions(src / "sessions_train.txt")
    val = load_sessions(src / "sessions_val.txt")
    src_train_items = {it for s in train for it in s}

    by_cat, no_cat = train_items_by_category(train, item2cat, c_test)
    c_val, records = select_c_val(by_cat, item2cat.values(), seed, fraction)
    train_vcp, n_train_dropped = apply_train(train, c_test, c_val)
    val_vcp, val_drop = apply_val(val, c_test, c_val)

    out.mkdir(parents=True, exist_ok=True)
    write_sessions(train_vcp, out / "sessions_train.txt")
    write_sessions(val_vcp, out / "sessions_val.txt")
    open(out / "sessions_test.txt", "w").close()               # EMPTY
    for n in COPIED:
        shutil.copyfile(src / n, out / n)

    cold = sorted(c_val | c_test)
    vmeta = dict(meta)
    vmeta.update({
        "cold_items": cold,
        "n_cold_items": len(cold),
        "n_train": len(train_vcp),
        "n_val": len(val_vcp),
        "n_test": 0,
        "partition_seed": VCP_PARTITION_SLOT,
        "vcp": {
            "builder": BUILDER_VERSION,
            "seed": seed,
            "fraction": f"{fraction.numerator}/{fraction.denominator}",
            "rule": "C_val: per category m_c = #items not in C_test occurring in split-42 train; "
                    "n_c = max(1, floor(m_c/10)) if m_c >= 2 else 0; categories ascending, "
                    "candidates sorted then random.Random(seed).shuffle, first n_c",
            "c_val_items": sorted(c_val),
            "n_c_val": len(c_val),
            "n_c_test": len(c_test),
            "source_dir": str(src),
            "source_data_hash": src_hash16,
            "source_data_hash_full": src_hash64,
        },
    })
    with open(out / "meta.json", "w") as f:
        json.dump(vmeta, f, indent=2)

    checks = verify(train_vcp, val_vcp, out / "sessions_test.txt", c_test, c_val, src_train_items)
    if dir_hash(str(src)) != (src_hash16, src_hash64):
        raise AssertionError("source directory changed during the build")

    n_items = int(meta["n_items"])
    train_vcp_items = {it for s in train_vcp for it in s}
    val_cold = sum(1 for s in val_vcp if s[-1] in c_val)
    out_hash16, out_hash64 = dir_hash(str(out))
    report = {
        "builder": BUILDER_VERSION,
        "src_dir": str(src), "out_dir": str(out),
        "seed": seed, "fraction": f"{fraction.numerator}/{fraction.denominator}",
        "n_items": n_items, "n_cats_meta": int(meta.get("n_cats", 0)),
        "n_categories_item2cat": len(set(item2cat.values())),
        "n_c_test": len(c_test), "n_c_val": len(c_val), "n_cold_vcp": len(cold),
        "n_categories_m_ge_2": sum(1 for r in records if r["m_c"] >= 2),
        "n_categories_m_lt_2": sum(1 for r in records if r["m_c"] < 2),
        "n_categories_m_eq_0": sum(1 for r in records if r["m_c"] == 0),
        "n_categories_m_eq_1": sum(1 for r in records if r["m_c"] == 1),
        "n_train_items_without_category": len(no_cat),
        "split42": {
            "n_train": len(train), "n_val": len(val),
            "n_items_in_train": len(src_train_items),
            "n_val_cold_queries": sum(1 for s in val if s[-1] in c_test),
        },
        "vcp": {
            "n_train": len(train_vcp), "n_train_dropped": n_train_dropped,
            "n_val": len(val_vcp), **{f"n_val_{k}": v for k, v in val_drop.items()},
            "n_val_cold_queries": val_cold, "n_val_warm_queries": len(val_vcp) - val_cold,
            "n_test": 0, "n_items_in_train": len(train_vcp_items),
        },
        "share_catalogue_designated_cold_split42": len(c_test) / n_items,
        "share_catalogue_designated_cold_vcp": len(cold) / n_items,
        "share_catalogue_absent_from_train_split42": 1 - len(src_train_items) / n_items,
        "share_catalogue_absent_from_train_vcp": 1 - len(train_vcp_items) / n_items,
        "checks": checks,
        "source_data_hash": src_hash16, "source_data_hash_full": src_hash64,
        "source_files_sha256": src_file_sha,
        "data_hash": out_hash16, "data_hash_full": out_hash64,
        "files_sha256": {n: sha256_file(out / n) for n in SEVEN_FILES},
        "categories": records,
    }
    with open(out / "vcp_build.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src_dir", required=True, help="split-42 directory (e.g. ~/data/<ds>_unified/cold_20)")
    ap.add_argument("--out_dir", required=True, help="new directory (e.g. ~/data/<ds>_unified/vcp)")
    ap.add_argument("--seed", type=int, default=VCP_SEED)
    a = ap.parse_args(argv)
    r = build(a.src_dir, a.out_dir, seed=a.seed)
    print(f"VCP built: {r['out_dir']}")
    print(f"  |C_test|={r['n_c_test']:,} |C_val|={r['n_c_val']:,} | train {r['split42']['n_train']:,}"
          f"→{r['vcp']['n_train']:,} | val {r['split42']['n_val']:,}→{r['vcp']['n_val']:,}"
          f" (val-cold {r['vcp']['n_val_cold_queries']:,}) | test 0")
    print(f"  checks: {'PASS' if all(r['checks'].values()) else 'FAIL'} | data_hash={r['data_hash']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
