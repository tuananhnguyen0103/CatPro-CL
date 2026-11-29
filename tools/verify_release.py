#!/usr/bin/env python3
"""Verify the headline numbers of the paper from the raw per-run result files of this release.

    python tools/verify_release.py

Standard library only; no GPU, no data download. It checks, in order:
  1. the checksums of the released cold-item partition files (artifacts/partitions/SHA256SUMS);
  2. that every per-partition value of revision/g3/stats/stats_values.csv (Supplementary Table S7) equals the
     test metric stored in the corresponding run file under artifacts/results/;
  3. the main comparison of the paper (Table 3: CatPro-CL at S-Cold minus the tuned M2TRec-style fallback,
     Cold HR@20 on ten partitions), recomputed from the run files: mean difference, 95% t-interval, k/10,
     exact two-sided Wilcoxon signed-rank p and Holm correction over the four datasets, compared with
     revision/g3/stats/stats_main.csv;
  4. that the three protocol versions are in the git history (when run inside a git clone).
Exit code 0 when every check passes.
"""
import csv, hashlib, itertools, json, math, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS = ['retailrocket', 'diginetica', 'yoochoose', 'cellphones']
NAMES = {'retailrocket': 'RetailRocket', 'diginetica': 'Diginetica', 'yoochoose': 'Yoochoose 1/64', 'cellphones': 'CellPhones'}
T975_DF9 = 2.2621571627409915  # Student t quantile, 0.975, 9 degrees of freedom
PROTOCOL = [('v1', '5b63c40'), ('v2', '4fddf49'), ('v3', 'dd8f2ce')]
failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)
    return cond


def rows(path):
    with open(os.path.join(ROOT, path), encoding='utf-8') as f:
        return list(csv.DictReader(f))


def run_file(source):
    """stats_values.csv names the original run directory; the release stores it as artifacts/results/<run_id>.json."""
    run_id = os.path.basename(os.path.dirname(source))
    p = os.path.join(ROOT, 'artifacts', 'results', run_id + '.json')
    return p if os.path.isfile(p) else None


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def wilcoxon_exact(d):
    """Exact two-sided Wilcoxon signed-rank p by enumerating the 2^n sign patterns (zeros dropped)."""
    nz = [x for x in d if x != 0]
    rk = ranks([abs(x) for x in nz])
    w_plus = sum(r for r, x in zip(rk, nz) if x > 0)
    total = sum(rk)
    observed = min(w_plus, total - w_plus)
    count = 0
    for signs in itertools.product((0, 1), repeat=len(nz)):
        w = sum(r for r, s in zip(rk, signs) if s)
        if min(w, total - w) <= observed + 1e-12:
            count += 1
    return count / 2 ** len(nz)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def main():
    print('CatPro-CL release verification\n')
    # 1. partition checksums
    sums = os.path.join(ROOT, 'artifacts', 'partitions', 'SHA256SUMS')
    n_ok = n_all = 0
    for line in open(sums, encoding='utf-8'):
        h, rel = line.split(None, 1)
        rel = rel.strip()
        n_all += 1
        with open(os.path.join(ROOT, rel), 'rb') as f:
            n_ok += check(hashlib.sha256(f.read()).hexdigest() == h, 'checksum ' + rel)
    print('[1] cold-item partition files: %d / %d checksums match' % (n_ok, n_all))

    # 2. per-partition values (Table S7) against the run files
    sv = rows('revision/g3/stats/stats_values.csv')
    n_ok = n_all = 0
    per = {}
    for r in sv:
        p = run_file(r['source'])
        if p is None:
            continue  # analysis-only rows (category-only controls) have no single run file
        test = json.load(open(p, encoding='utf-8'))['test']
        for m in ('Cold_HR@20', 'HR@20'):
            n_all += 1
            n_ok += check(abs(test[m] - float(r[m])) < 1e-12, 'value %s %s p%s %s' % (r['dataset'], r['series'], r['p'], m))
        per[(r['dataset'], r['series'], int(r['p']))] = test
    print('[2] per-partition values (Supplementary Table S7): %d / %d equal the run files' % (n_ok, n_all))

    # 3. main comparison (Table 3)
    ref = {r['dataset']: r for r in rows('revision/g3/stats/stats_main.csv')
           if r['family'] == 'main' and r['metric'] == 'Cold_HR@20'}
    res = {}
    for ds in DATASETS:
        cp = [per[(ds, 'main', p)]['Cold_HR@20'] * 100 for p in range(1, 11)]
        fb = [per[(ds, 'M2TRec', p)]['Cold_HR@20'] * 100 for p in range(1, 11)]
        d = [a - b for a, b in zip(cp, fb)]
        mean = sum(d) / 10
        sd = math.sqrt(sum((x - mean) ** 2 for x in d) / 9)
        half = T975_DF9 * sd / math.sqrt(10)
        res[ds] = dict(cp=cp, fb=fb, mean=mean, lo=mean - half, hi=mean + half, k=sum(x > 0 for x in d),
                       p=wilcoxon_exact(d))
    for ds, h in zip(DATASETS, holm([res[ds]['p'] for ds in DATASETS])):
        res[ds]['holm'] = h
    print('[3] main comparison, Cold HR@20 (%), ten partitions, recomputed from the run files (Table 3):\n')
    print('    %-15s %-13s %-13s %-8s %-17s %-6s %-9s %s' % ('Dataset', 'CatPro-CL', 'Fallback', 'Delta', '95% CI', 'k/10', 'p exact', 'p Holm'))
    for ds in DATASETS:
        r, f = res[ds], ref[ds]
        msd = lambda v: '%.2f±%.2f' % (sum(v) / 10, math.sqrt(sum((x - sum(v) / 10) ** 2 for x in v) / 9))
        print('    %-15s %-13s %-13s %+-8.2f %-17s %-6s %-9.4f %.4f' % (
            NAMES[ds], msd(r['cp']), msd(r['fb']), r['mean'], '[%.2f, %.2f]' % (r['lo'], r['hi']),
            '%d/10' % r['k'], r['p'], r['holm']))
        for key, ours, theirs in (('mean', r['mean'], f['mean']), ('ci95_lo', r['lo'], f['ci95_lo']),
                                  ('ci95_hi', r['hi'], f['ci95_hi']), ('k_higher', r['k'], f['k_higher']),
                                  ('p_exact', r['p'], f['p_exact_enum']), ('holm_p', r['holm'], f['holm_p'])):
            check(abs(float(ours) - float(theirs)) < 1e-6, 'Table 3 %s %s: %s vs %s' % (ds, key, ours, theirs))
    print()

    # 4. protocol versions in the git history
    if os.path.isdir(os.path.join(ROOT, '.git')) or os.path.isfile(os.path.join(ROOT, '.git')):
        found = []
        for v, h in PROTOCOL:
            ok = subprocess.run(['git', '-C', ROOT, 'cat-file', '-e', h + '^{commit}'], capture_output=True).returncode == 0
            check(ok, 'protocol %s commit %s missing' % (v, h))
            found.append('%s %s %s' % (v, h, 'present' if ok else 'MISSING'))
        print('[4] protocol versions in the git history: ' + '; '.join(found))
    else:
        print('[4] protocol versions: not a git clone, skipped (see revision/PROTOCOL_LOCKS.md)')

    print('\nRESULT: %s' % ('all checks passed' if not failures else '%d check(s) failed' % len(failures)))
    for m in failures[:20]:
        print('  FAILED: ' + m)
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
