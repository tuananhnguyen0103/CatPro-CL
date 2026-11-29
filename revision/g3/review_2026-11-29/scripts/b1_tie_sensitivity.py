"""B1 sensitivity: Cold HR@20 of the cold-first controls when categories with equal keys are put in a uniformly random
order as whole blocks (each block: its cold items, tied, then its warm items) instead of forming one merged key level.
Cold queries only; exact expectation (block_random_hr of b1_b7_coldfirst.py). Writes RUN/results/b1_tie_sensitivity.csv.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b1_b7_coldfirst as b1  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results")


def main():
    man = [r for r in b1.e3.read_manifest(b1.MANIFEST) if r["family"] == "srgnn"]
    merged = {}
    for r in csv.DictReader(open(os.path.join(OUT, "b1_partition_coldfirst_per_seed.csv"))):
        merged[(r["dataset"], int(r["partition"]), r["method"])] = float(r["Cold_HR@20"])
    rows = []
    for r in man:
        ds, p, d = r["dataset"], r["partition"], r["data_dir"]
        z = np.load(r["npz"], allow_pickle=False)
        train = b1.load_sessions(os.path.join(d, "sessions_train.txt"))
        test = b1.load_sessions(os.path.join(d, "sessions_test.txt"))
        test = [test[i] for i in z["qid"]]
        meta = json.load(open(os.path.join(d, "meta.json")))
        i2c = {int(k): int(v) for k, v in json.load(open(os.path.join(d, "item2cat.json"))).items()}
        n = int(meta["n_items"])
        item_cat = np.full(n + 1, -1, np.int64)
        for i, c in i2c.items():
            if 1 <= i <= n:
                item_cat[i] = c
        ic = np.zeros(n + 1, bool)
        ic[list(meta["cold_items"])] = True
        cats = np.unique(item_cat[1:][item_cat[1:] >= 0])
        cmax = int(cats.max()) + 1
        cat_tgt = np.zeros(cmax, np.int64)
        for s in train:
            cat_tgt[item_cat[s[-1]]] += 1
        size = np.bincount(item_cat[1:], minlength=cmax)[cats]
        ncold = np.bincount(item_cat[1:][ic[1:]], minlength=cmax)[cats]
        pos = {int(c): i for i, c in enumerate(cats)}
        BIG = int(cat_tgt.max()) + 1
        vals = {"CatPop-ColdFirst": [], "SessCat-ColdFirst": []}
        for q, s in enumerate(test):
            t = s[-1]
            if not ic[t]:
                continue
            i = pos[int(item_cat[t])]
            sc = np.zeros(cmax, np.int64)
            u, cnt = np.unique(item_cat[np.array(s[:-1])], return_counts=True)
            sc[u] = cnt
            for name, key in (("CatPop-ColdFirst", cat_tgt[cats]), ("SessCat-ColdFirst", sc[cats] * BIG + cat_tgt[cats])):
                hi = key > key[i]
                tie = key == key[i]
                tie[i] = False
                vals[name].append(b1.block_random_hr(int(size[hi].sum()), size[tie], int(ncold[i])))
        for name, v in vals.items():
            m = merged[(ds, p, name)]
            rows.append({"dataset": ds, "partition": p, "partition_seed": 100 + p, "control": name, "n_cold_queries": len(v),
                         "Cold_HR@20_merged_level": m, "Cold_HR@20_block_random": float(np.mean(v)),
                         "diff_pp": 100 * (float(np.mean(v)) - m)})
        print(ds, p, ["%s %+.4f pp" % (x["control"], x["diff_pp"]) for x in rows[-2:]], flush=True)
    with open(os.path.join(OUT, "b1_tie_sensitivity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for ds in dict.fromkeys(r["dataset"] for r in rows):
        for c in ("CatPop-ColdFirst", "SessCat-ColdFirst"):
            dd = [r["diff_pp"] for r in rows if r["dataset"] == ds and r["control"] == c]
            bb = [100 * r["Cold_HR@20_block_random"] for r in rows if r["dataset"] == ds and r["control"] == c]
            print("SUMMARY", ds, c, "block-random mean %.2f" % np.mean(bb), "max |diff| %.4f pp" % max(map(abs, dd)), "mean diff %+.4f pp" % np.mean(dd))


if __name__ == "__main__":
    main()
