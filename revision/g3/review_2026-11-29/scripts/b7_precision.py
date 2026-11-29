"""B7: largest partition-level gaps (pp) between the prior-order RWPC bounds and the two expected values."""
import csv
import os

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
rows = list(csv.DictReader(open(os.path.join(R, "b7_rwpc_prior_per_partition.csv"))))
k = lambda r, s: float(r["RWPC_prior_HR@20_" + s])
for ds in dict.fromkeys(r["dataset"] for r in rows):
    rr = [r for r in rows if r["dataset"] == ds]
    print(ds, "max|opt-pess| pp %.5f" % max(100 * abs(k(r, "opt") - k(r, "pess")) for r in rr),
          "max|block-merged| pp %.5f" % max(100 * abs(k(r, "block") - k(r, "merged")) for r in rr),
          "max|block-opt| pp %.5f" % max(100 * abs(k(r, "block") - k(r, "opt")) for r in rr))
