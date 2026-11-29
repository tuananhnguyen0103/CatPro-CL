"""B8.4: connect the three Yoochoose 1/64 CatPro-CL Cold HR@20 values at sigma = 0.05 (5.05 / 5.03 / 6.28) and the +2.03 pp.

Sources: WP0_ckpt/checkpoint_map.csv (chosen rows), the run JSONs it names, and E1/e1_sigma_per_seed.csv (re-evaluation
of the archived checkpoints, 10 noise draws per checkpoint). Writes RUN/results/b8_yoochoose_sigma_reconcile.csv and
b8_yoochoose_sigma_summary.json.
"""
import csv
import json
import os

import numpy as np

RUN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(RUN, "results")
G1 = "/home/ds_server/catprocl_v4/local_machine/CatPro-CL/revision/g1"
SEEDS = ("42", "0", "1", "2", "3")
GRID = "/home/ds_server/results/grid_yoochoose/results_a11_l050_p005/yoochoose_1_64/yoochoose_1_64_A11_seed{}.json"


def frac(x):
    x = float(x)
    return x / 100 if x > 1 else x


def main():
    cmap = {r["model_seed"]: r for r in csv.DictReader(open(os.path.join(G1, "WP0_ckpt/checkpoint_map.csv")))
            if r["method"] == "catprocl" and r["variant"] == "l050_p005" and r["dataset"] == "yoochoose" and r["chosen"] == "True"}
    sig = {}
    for r in csv.DictReader(open(os.path.join(G1, "E1/e1_sigma_per_seed.csv"))):
        if r["dataset"] == "yoochoose" and r["method"] == "CatPro-CL":
            sig[(r["model_seed"], r["sigma"], r["tie_policy"], r["subset"])] = r
    rows = []
    for s in SEEDS:
        c = cmap[s]
        ja = json.load(open(c["result_json"]))
        jg = json.load(open(GRID.format(s)))
        r = {"model_seed": s,
             "submitted_grid_json": GRID.format(s), "submitted_Cold_HR@20": frac(jg["test"]["Cold_HR@20"]), "submitted_HR@20": frac(jg["test"]["HR@20"]),
             "submitted_best_epoch": jg.get("best_epoch"),
             "archived_json": c["result_json"], "archived_Cold_HR@20": frac(ja["test"]["Cold_HR@20"]), "archived_HR@20": frac(ja["test"]["HR@20"]),
             "archived_best_epoch": ja.get("best_epoch"), "same_epoch_logs": ja.get("epoch_logs") == jg.get("epoch_logs"),
             "ckpt_path": c["ckpt_path"], "ckpt_sha16": c["ckpt_sha16"], "use_amp": c["use_amp"], "best_epoch_ckpt": c["best_epoch_ckpt"],
             "reeval_sigma0_tieaware_Cold": float(sig[(s, "0.0", "tie_aware_expected", "Cold")]["HR20_mean_draws"]),
             "reeval_sigma0_tieaware_Overall": float(sig[(s, "0.0", "tie_aware_expected", "Overall")]["HR20_mean_draws"]),
             "reeval_sigma005_10draw_mean_Cold": float(sig[(s, "0.05", "noise_sigma", "Cold")]["HR20_mean_draws"]),
             "reeval_sigma005_10draw_min_Cold": float(sig[(s, "0.05", "noise_sigma", "Cold")]["HR20_min_draw"]),
             "reeval_sigma005_10draw_max_Cold": float(sig[(s, "0.05", "noise_sigma", "Cold")]["HR20_max_draw"]),
             "reeval_sigma005_10draw_sd_Cold": float(sig[(s, "0.05", "noise_sigma", "Cold")]["HR20_sd_draws"]),
             "reeval_sigma005_n_draws": int(sig[(s, "0.05", "noise_sigma", "Cold")]["n_draws"]),
             "reeval_sigma005_10draw_mean_Overall": float(sig[(s, "0.05", "noise_sigma", "Overall")]["HR20_mean_draws"])}
        r["delta_sigma005_minus_sigma0_Cold"] = r["reeval_sigma005_10draw_mean_Cold"] - r["reeval_sigma0_tieaware_Cold"]
        r["archived_json_minus_10draw_mean_Cold"] = r["archived_Cold_HR@20"] - r["reeval_sigma005_10draw_mean_Cold"]
        r["archived_json_in_10draw_range_Cold"] = r["reeval_sigma005_10draw_min_Cold"] <= r["archived_Cold_HR@20"] <= r["reeval_sigma005_10draw_max_Cold"]
        rows.append(r)
    with open(os.path.join(OUT, "b8_yoochoose_sigma_reconcile.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def ms(k):
        v = 100 * np.array([r[k] for r in rows], float)
        return {"mean_pct": float(v.mean()), "sd_pct": float(v.std(ddof=1)), "per_seed_pct": [round(x, 3) for x in v]}
    summ = {k: ms(k) for k in rows[0] if k.endswith(("Cold_HR@20", "HR@20", "_Cold", "_Overall")) and not k.endswith("range_Cold")}
    summ["k_positive_delta"] = int(sum(r["delta_sigma005_minus_sigma0_Cold"] > 0 for r in rows))
    summ["n_archived_json_outside_10draw_range_Cold"] = int(sum(not r["archived_json_in_10draw_range_Cold"] for r in rows))
    summ["n_archived_json_below_10draw_mean_Cold"] = int(sum(r["archived_json_minus_10draw_mean_Cold"] < 0 for r in rows))
    summ["same_epoch_logs"] = [r["same_epoch_logs"] for r in rows]
    json.dump(summ, open(os.path.join(OUT, "b8_yoochoose_sigma_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
