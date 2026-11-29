"""B8: Yoochoose 1/64 category labels that depend on test-period (non-training) clicks. CPU only, reads raw clicks.

    python revision/g3/review_2026-11-29/scripts/b8_yoochoose_labels.py --raw-clicks <yoochoose-clicks.dat> \
        --data-root <data> [--out <out>]

--raw-clicks is the click file of the public RecSys Challenge 2015 dataset (the full file or the 1/64 subset that
preprocessing/preprocess_yoochoose.py reads); <data> holds yoochoose_unified/ with cold_20/ and cold_20_p101..p110/ built
by preprocessing/ (see docs/USAGE.md). --out defaults to ../results.

1. Rebuild the unified Yoochoose files in memory with the code of preprocessing/preprocess_yoochoose.py (copied below,
   unchanged logic; the file may already be the 1/64 subset, so both --skip_subset and the subset branch are tried and
   the one that reproduces <data>/yoochoose_unified is used).
2. Relabel every catalogue item with the most frequent valid category over the clicks of TRAINING sessions only
   (G0 leakage_check.md section 1: "nếu chỉ dùng click của các phiên train"); list items whose label changes or vanishes.
3. Count, per partition (cold_20_p101..p110) and on the development split (cold_20), the test queries and the cold test
   queries whose target is one of these items.
Outputs (--out): b8_relabelled_items.csv, b8_partition_counts.csv, b8_summary.json.
"""
import argparse
import csv
import json
import os
from collections import defaultdict
from datetime import timedelta

import numpy as np
import pandas as pd

RUN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INVALID = {"0", ""}
MIN_LEN, MAX_LEN, MIN_FREQ, FRACTION = 2, 50, 5, 64


def item2cat_mode(df):
    """preprocess_yoochoose.build_item2cat, keeping the raw category string; also flags ties for the mode."""
    v = df[~df["category"].isin(INVALID)].copy()
    v["category"] = v["category"].str.strip()
    v = v[v["category"] != ""]
    lab, tie = {}, {}
    for item_id, grp in v.groupby("item_id"):
        vc = grp["category"].value_counts()
        lab[int(item_id)] = vc.idxmax()
        tie[int(item_id)] = bool(len(vc) > 1 and vc.iloc[0] == vc.iloc[1])
    return lab, tie


def build(df, lab):
    d = df[df["item_id"].isin(lab)].copy()
    d["ts"] = pd.to_datetime(d["timestamp"], utc=True)
    d = d.sort_values(["session_id", "ts"]).reset_index(drop=True)
    sess, dates, sids = [], [], []
    for sid, grp in d.groupby("session_id", sort=False):
        sess.append(grp["item_id"].tolist())
        dates.append(grp["ts"].iloc[-1].to_pydatetime().replace(tzinfo=None))
        sids.append(int(sid))
    mx = max(dates)
    ts, vs = mx - timedelta(days=1), mx - timedelta(days=2)
    part = ["test" if t >= ts else "val" if t >= vs else "train" for t in dates]
    tr = [s for s, p in zip(sess, part) if p == "train"]
    freq = defaultdict(int)
    for s in tr:
        for it in s:
            freq[it] += 1
    valid = {it for it, c in freq.items() if c >= MIN_FREQ}

    def clean(ss):
        out = []
        for s in ss:
            f = [it for it in s if it in valid]
            if len(f) < MIN_LEN:
                continue
            out.append(f[-MAX_LEN:])
        return out

    splits = {p: clean([s for s, q in zip(sess, part) if q == p]) for p in ("train", "val", "test")}
    items = sorted({it for p in splits.values() for s in p for it in s})
    old2new = {o: i for i, o in enumerate(items, start=1)}
    train_sids = {sid for sid, p in zip(sids, part) if p == "train"}
    return splits, old2new, train_sids


def read_lines(p):
    with open(p) as f:
        return [l.split() for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser(description="B8: Yoochoose 1/64 category labels that depend on test-period clicks")
    ap.add_argument("--raw-clicks", required=True, help="yoochoose-clicks.dat (full file or 1/64 subset)")
    ap.add_argument("--data-root", required=True, help="folder holding yoochoose_unified/ built by preprocessing/")
    ap.add_argument("--out", default=os.path.join(RUN, "results"), help="output folder (default: ../results)")
    a = ap.parse_args()
    RAW, UNI, OUT = a.raw_clicks, os.path.join(a.data_root, "yoochoose_unified"), a.out
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(RAW, header=None, names=["session_id", "timestamp", "item_id", "category"],
                     dtype={"session_id": int, "item_id": int, "category": str})
    summary = {"raw_clicks": int(len(df)), "raw_sessions": int(df["session_id"].nunique()), "pandas": pd.__version__}
    uni = {p: read_lines(os.path.join(UNI, "sessions_%s.txt" % p)) for p in ("train", "val", "test")}
    i2c_uni = {int(k): int(v) for k, v in json.load(open(os.path.join(UNI, "item2cat.json"))).items()}
    chosen = None
    for mode in ("skip_subset", "subset_1over64"):
        d = df
        if mode == "subset_1over64":
            s = sorted(d["session_id"].unique())
            d = d[d["session_id"].isin(set(s[-max(1, len(s) // FRACTION):]))].copy()
        lab, tie = item2cat_mode(d)
        splits, old2new, train_sids = build(d, lab)
        same = all([[str(old2new[it]) for it in s] for s in splits[p]] == uni[p] for p in ("train", "val", "test"))
        summary["reproduce_" + mode] = {"n_items": len(old2new), "n_train": len(splits["train"]), "n_val": len(splits["val"]),
                                        "n_test": len(splits["test"]), "sessions_identical_to_unified": bool(same)}
        if same and chosen is None:
            chosen = (mode, d, lab, tie, old2new, train_sids)
    if chosen is None:
        raise SystemExit("STOP: neither branch reproduces %s" % UNI)
    mode, d, lab, tie, old2new, train_sids = chosen
    summary["mode_used"] = mode
    # category partition of the catalogue must equal item2cat.json up to the re-indexing of category ids
    groups_mine = defaultdict(set)
    groups_uni = defaultdict(set)
    for o, n in old2new.items():
        groups_mine[lab[o]].add(n)
        groups_uni[i2c_uni[n]].add(n)
    summary["category_partition_identical_to_item2cat_json"] = sorted(map(sorted, groups_mine.values())) == sorted(map(sorted, groups_uni.values()))
    summary["n_categories"] = len(groups_mine)
    lab_tr, tie_tr = item2cat_mode(d[d["session_id"].isin(train_sids)])
    rows = []
    for o, n in sorted(old2new.items(), key=lambda kv: kv[1]):
        a, b = lab[o], lab_tr.get(o)
        if a != b:
            rows.append({"item_new_id": n, "item_raw_id": o, "label_all_clicks": a, "label_train_clicks": b if b is not None else "",
                         "change": "lost" if b is None else "changed", "tie_all": tie[o], "tie_train": tie_tr.get(o, ""),
                         "category_id_all_clicks": i2c_uni[n]})
    changed = {r["item_new_id"] for r in rows}
    summary["n_items_relabelled"] = len(rows)
    summary["n_lost"] = sum(r["change"] == "lost" for r in rows)
    summary["n_catalogue_items_with_tied_mode_all_clicks"] = int(sum(tie[o] for o in old2new))
    summary["n_relabelled_with_tie"] = int(sum(bool(r["tie_all"]) or r["tie_train"] is True for r in rows))
    with open(os.path.join(OUT, "b8_relabelled_items.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    cnt = []
    for tag in ["cold_20"] + ["cold_20_p%d" % (100 + p) for p in range(1, 11)]:
        dd = os.path.join(UNI, tag)
        meta = json.load(open(os.path.join(dd, "meta.json")))
        cold = set(int(x) for x in meta["cold_items"])
        tests = read_lines(os.path.join(dd, "sessions_test.txt"))
        tg = np.array([int(s[-1]) for s in tests])
        isc = np.array([t in cold for t in tg])
        hit = np.array([t in changed for t in tg])
        pre = np.array([any(int(x) in changed for x in s[:-1]) for s in tests])
        cnt.append({"split": tag, "partition_seed": meta.get("partition_seed", 42), "n_test": int(len(tg)), "n_cold_test": int(isc.sum()),
                    "n_test_target_relabelled": int(hit.sum()), "n_cold_test_target_relabelled": int((hit & isc).sum()),
                    "share_test_pct": 100 * hit.mean(), "share_cold_test_pct": 100 * (hit & isc).sum() / isc.sum(),
                    "n_relabelled_items_cold": len(changed & cold), "n_cold_items": len(cold),
                    "n_test_prefix_contains_relabelled": int(pre.sum())})
    with open(os.path.join(OUT, "b8_partition_counts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(cnt[0].keys()))
        w.writeheader()
        w.writerows(cnt)
    P = [c for c in cnt if c["split"] != "cold_20"]
    for k in ("n_test_target_relabelled", "n_cold_test_target_relabelled", "share_test_pct", "share_cold_test_pct", "n_relabelled_items_cold",
              "n_test", "n_cold_test", "n_test_prefix_contains_relabelled"):
        v = np.array([c[k] for c in P], float)
        summary["partitions_" + k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())}
    summary["development_split"] = [c for c in cnt if c["split"] == "cold_20"][0]
    json.dump(summary, open(os.path.join(OUT, "b8_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
