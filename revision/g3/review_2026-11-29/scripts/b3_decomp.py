"""B3: Table 8 warm-query decomposition with SR-GNN scored under the same condition (ten partitions, CPU only).

Per partition p and CatPro-CL variant v (scold, scon90), on warm test queries, tie-aware expected Warm HR@20:
  Sf = SR-GNN (mode base: cold items scored with their untrained ID rows), Sm = SR-GNN with every cold candidate removed
  (mode warm_coldmasked_s0), Cf = CatPro-CL (proto_s0), Cm = CatPro-CL with cold candidates removed (warm_coldmasked_s0).
  Table 8 now : Gap = Sf - Cf, Competition = Cm - Cf, Representation = Sf - Cm (SR-GNN keeps its cold candidates).
  Same condition: Gap = [Cm - Cf] + [Sm - Cm] - [Sm - Sf]; the new term "SR-GNN competition" = Sm - Sf.
Reproduces partition_e9_decomposition_per_seed.csv / partition_e9_summary.csv first (scratch copy of E9).
Outputs (RUN/results): b3_decomp_per_partition.csv, b3_decomp_summary.csv, b3_checks.json.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "orig"))
import tieaware as ta  # noqa: E402
import e9_warm_competition as e9  # noqa: E402

assert e9.tieaware is ta
RUN = os.path.dirname(HERE)
OUT = os.path.join(RUN, "results")
MANIFEST = "/home/ds_server/catprocl_v4/results/g3/E4_dump/manifest_dump.csv"
G3A = "/home/ds_server/catprocl_v4/local_machine/CatPro-CL/revision/g3/analysis"
POLS = ("tie_aware_expected", "optimistic", "pessimistic")


def hr(pol, g, e):
    return ta.policy_metrics(pol, g, e, (20,))["HR@20"]


def main():
    os.makedirs(OUT, exist_ok=True)
    unit_checks = []
    rows = [r for r in e9.read_manifest(MANIFEST) if r["family"] in ("srgnn", "catprocl")]
    dumps = {}
    for r in rows:
        d = e9.load_unit(r, unit_checks)
        dumps[(r["family"], r["variant"], r["dataset"], r["partition"])] = (r, d)
    old = {}
    for r in csv.DictReader(open(os.path.join(G3A, "partition_e9_decomposition_per_seed.csv"))):
        old[(r["cp_variant"], r["dataset"], int(r["partition"]), r["tie_policy"])] = r
    out, chk = [], {"run_json_checks_all_pass": all(c["pass"] for c in unit_checks), "e9_reproduction_max_abs_diff": 0.0,
                    "identity_max_abs": 0.0, "srgnn_masked_ge_full_all_partitions": True, "per_unit": {}}
    for (fam, var, ds, p), (r, d) in sorted(dumps.items(), key=lambda kv: (e9.DATASETS.index(kv[0][2]), kv[0][1], kv[0][3])):
        if fam != "catprocl":
            continue
        sr, sd = dumps[("srgnn", "base", ds, p)]
        assert np.array_equal(sd["target"], d["target"]) and np.array_equal(sd["is_cold"], d["is_cold"])
        warm = ~d["is_cold"].astype(bool)
        gSf, eSf = sd["g__base"][warm], sd["e__base"][warm]
        gSm, eSm = sd["g__warm_coldmasked_s0"][warm], sd["e__warm_coldmasked_s0"][warm]
        gCf, eCf = d["g__proto_s0"][warm], d["e__proto_s0"][warm]
        gCm, eCm = d["g__warm_coldmasked_s0"][warm], d["e__warm_coldmasked_s0"][warm]
        u = {"g_masked_le_full_srgnn": bool(np.all(gSm <= gSf)), "g_masked_le_full_cp": bool(np.all(gCm <= gCf)),
             "masked_cold_rows_minus1": bool(np.all(sd["g__warm_coldmasked_s0"][~warm] == -1) and np.all(d["g__warm_coldmasked_s0"][~warm] == -1))}
        chk["per_unit"]["%s/%s/p%d" % (var, ds, p)] = u
        if not all(u.values()):
            raise SystemExit("ABORT %s %s p%d: %s" % (var, ds, p, u))
        for pol in POLS:
            hSf, hSm, hCf, hCm = hr(pol, gSf, eSf), hr(pol, gSm, eSm), hr(pol, gCf, eCf), hr(pol, gCm, eCm)
            Sf, Sm, Cf, Cm = (float(x.mean()) for x in (hSf, hSm, hCf, hCm))
            gap, comp, rep_t8 = Sf - Cf, Cm - Cf, Sf - Cm
            sr_comp, rep_same = Sm - Sf, Sm - Cm
            ident = gap - (comp + rep_same - sr_comp)
            chk["identity_max_abs"] = max(chk["identity_max_abs"], abs(ident))
            chk["srgnn_masked_ge_full_all_partitions"] &= Sm >= Sf
            o = old[(var, ds, p, pol)]
            rep = max(abs(float(o["srgnn_warm_full"]) - Sf), abs(float(o["srgnn_warm_masked"]) - Sm), abs(float(o["cp_warm_full"]) - Cf),
                      abs(float(o["cp_warm_masked"]) - Cm), abs(float(o["gap_srgnn_minus_cp"]) - gap), abs(float(o["competition_part_cp"]) - comp))
            chk["e9_reproduction_max_abs_diff"] = max(chk["e9_reproduction_max_abs_diff"], rep)
            dS = hSm - hSf
            out.append({"cp_variant": var, "dataset": ds, "partition": p, "partition_seed": 100 + p, "model_seed_pair": "%d/%d" % (10 + p, 10 + p),
                        "tie_policy": pol, "sigma": 0, "branch": "corrected", "unit": "partition", "evaluator": ta.EVALUATOR_VERSION,
                        "n_warm": int(warm.sum()),
                        "srgnn_warm": Sf, "srgnn_warm_cold_removed": Sm, "cp_warm": Cf, "cp_warm_cold_removed": Cm,
                        "gap": gap, "competition_cp": comp, "representation_table8": rep_t8,
                        "representation_same_condition": rep_same, "srgnn_competition": sr_comp, "identity_residual": ident,
                        "competition_share_of_gap": comp / gap if gap else float("nan"),
                        "frac_warm_cold_above_target_cp": float((gCf > gCm).mean()),
                        "frac_warm_cold_above_target_srgnn": float((gSf > gSm).mean()),
                        "n_warm_queries_srgnn_hr_changed": int((np.abs(dS) > 0).sum()),
                        "srgnn_run_stem": sr["run_stem"], "cp_run_stem": r["run_stem"],
                        "srgnn_ckpt": sd["meta"].get("ckpt_path", ""), "cp_ckpt": d["meta"].get("ckpt_path", "")})
    with open(os.path.join(OUT, "b3_decomp_per_partition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    mets = ["srgnn_warm", "srgnn_warm_cold_removed", "cp_warm", "cp_warm_cold_removed", "gap", "competition_cp", "representation_table8",
            "representation_same_condition", "srgnn_competition", "identity_residual", "competition_share_of_gap",
            "frac_warm_cold_above_target_cp", "frac_warm_cold_above_target_srgnn", "n_warm_queries_srgnn_hr_changed"]
    summ = []
    t8 = {(r["cp_variant"], r["dataset"]): r for r in csv.DictReader(open(os.path.join(G3A, "partition_e9_summary.csv")))
          if r["tie_policy"] == "tie_aware_expected"}
    for var in ("scold", "scon90"):
        for ds in e9.DATASETS:
            for pol in POLS:
                rr = [r for r in out if r["cp_variant"] == var and r["dataset"] == ds and r["tie_policy"] == pol]
                if not rr:
                    continue
                s = {"cp_variant": var, "dataset": ds, "tie_policy": pol, "sigma": 0, "branch": "corrected", "unit": "partition",
                     "n_partitions": len(rr), "partitions": ";".join(str(r["partition"]) for r in rr)}
                for k in mets:
                    v = np.array([r[k] for r in rr], float)
                    s[k + "_mean"] = float(v.mean())
                    s[k + "_std"] = float(v.std(ddof=1))
                s["srgnn_competition_max"] = float(max(r["srgnn_competition"] for r in rr))
                s["n_warm_queries_srgnn_hr_changed_total"] = int(sum(r["n_warm_queries_srgnn_hr_changed"] for r in rr))
                s["n_warm_total"] = int(sum(r["n_warm"] for r in rr))
                if pol == "tie_aware_expected":
                    o = t8[(var, ds)]
                    s["check_vs_partition_e9_summary"] = max(abs(float(o[a + "_mean"]) - s[b + "_mean"]) for a, b in
                                                             (("S_full", "srgnn_warm"), ("S_mask", "srgnn_warm_cold_removed"), ("C_full", "cp_warm"),
                                                              ("C_mask", "cp_warm_cold_removed"), ("gap", "gap"), ("comp_cp", "competition_cp"),
                                                              ("comp_srgnn", "srgnn_competition"))) < 1e-12
                summ.append(s)
    with open(os.path.join(OUT, "b3_decomp_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(summ[0].keys()))
        w.writeheader()
        w.writerows(summ)
    json.dump(chk, open(os.path.join(OUT, "b3_checks.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in chk.items() if k != "per_unit"}, indent=1))
    for s in summ:
        if s["tie_policy"] == "tie_aware_expected":
            f = lambda k: "%.4f±%.4f" % (100 * s[k + "_mean"], 100 * s[k + "_std"])
            print(s["cp_variant"], s["dataset"], "Sf", f("srgnn_warm"), "Sm", f("srgnn_warm_cold_removed"), "Cf", f("cp_warm"), "Cm",
                  f("cp_warm_cold_removed"), "gap", f("gap"), "comp", f("competition_cp"), "repT8", f("representation_table8"),
                  "repSame", f("representation_same_condition"), "srComp", f("srgnn_competition"), "max srComp %.5f" % (100 * s["srgnn_competition_max"]),
                  "changed %d/%d" % (s["n_warm_queries_srgnn_hr_changed_total"], s["n_warm_total"]), "check", s.get("check_vs_partition_e9_summary"))


if __name__ == "__main__":
    main()
