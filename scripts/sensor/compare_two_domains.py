"""Phase 3d: does one regressor serve two datasets, and does widening the data favour the guided prior? (spec 2026-12-17
two-dataset, section 4). Reads the records of the specialists and of the models trained on both domains, pairs them per cube and
applies the pre-registered rules to Q1, Q2 and Q3. Written once.

    python scripts/sensor/compare_two_domains.py
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import git_head  # noqa: E402
from scripts.paired_stats import cluster_se  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402

SNRS = (60, 40, 30, 20)
SETTINGS = tuple(('device1', s) for s in SNRS) + (('device2', 30),)
TOL = float(np.log(1.05))
# the flower specialists on flower cubes are Phase 3 / 3b records; everything else is written by this phase's queue
SPEC_F = {('device1', s): (f'e1_dev1_seq_{s}_main', f'e1_dev1_seq_{s}_Bp') for s in SNRS}
SPEC_F[('device2', 30)] = ('e2_device2_sequential_30_main', 'e2_device2_sequential_30_Bp')


def record_names(model, domain, dev, snr):
    """(record of L and D, record of B and B+) of a model (F, V or M = trained on both) on a domain's test cubes (F, V)."""
    if model == 'F' and domain == 'F':
        return SPEC_F[(dev, snr)]
    base = f'p3d_{model}_on_{domain}_{dev}_{snr}'
    return base + '_main', base + '_Bp'


def log_ratio(a, b, files):
    """mean over files of log(a / b) with its clustered SE."""
    d = np.array([np.log(a[f] / b[f]) for f in files])
    se, G = cluster_se(d, files)
    return dict(log=float(d.mean()), se=se, ratio=float(np.exp(d.mean())), n_clusters=G, wins=int((d < 0).sum()), n=len(files))


def q1(p):
    if p['log'] + 2 * p['se'] <= TOL:
        return 'yes'
    return 'no' if p['log'] - 2 * p['se'] > TOL else 'undecided'


def sign(p, neg, pos, zero):
    return neg if p['log'] + 2 * p['se'] < 0 else pos if p['log'] - 2 * p['se'] > 0 else zero


def compare(load):
    cells, res = {}, dict(Q2={}, means={}, Q1={}, Q3={}, cross={})
    for dom in ('F', 'V'):
        files = None
        for dev, snr in SETTINGS:
            for m in (dom, 'M') + (('F',) if dom == 'V' else ()):
                main, bp = (load(n) for n in record_names(m, dom, dev, snr))
                if main['setting']['sigma'] != bp['setting']['sigma']:
                    raise ValueError(f'{m} on {dom} at {dev} {snr}: the two records have different noise')
                files = files or bp['files']
                c = dict(L=rmse_by_file(main, 'L'), D=rmse_by_file(main, 'D'), B=rmse_by_file(bp, 'B'), Bp=rmse_by_file(bp, 'Bp'))
                cells[(m, dom, dev, snr)] = c
                cov = bp['means']['Bp']
                res['means'][f'{m}_on_{dom}_{dev}_{snr}'] = dict({k: float(np.mean([v[f] for f in files])) for k, v in c.items()},
                                                                Bp_crps=cov['crps'], Bp_cov90=cov['cov90'])
            spec, mix, key = cells[(dom, dom, dev, snr)], cells[('M', dom, dev, snr)], f'{dom}_{dev}_{snr}'
            p = log_ratio(mix['D'], spec['D'], files)
            res['Q1'][key] = dict(p, Bp=log_ratio(mix['Bp'], spec['Bp'], files), verdict=q1(p) if dev == 'device1' else 'reported only')
            p = log_ratio(mix['Bp'], mix['D'], files)
            res['Q3'][key] = dict(p, specialist=log_ratio(spec['Bp'], spec['D'], files), verdict=sign(p, 'diffusion', 'regression', 'tie'))
            if dom == 'V':
                u = cells[('F', 'V', dev, snr)]
                res['cross'][key] = dict(D=log_ratio(u['D'], spec['D'], files), Bp=log_ratio(u['Bp'], spec['Bp'], files))
        one, zero = {f: 1.0 for f in files}, {}
        for f in files:                          # per cube: the change of log(B+ / D) from specialist to both, averaged over the SNRs
            g = lambda m, s: np.log(cells[(m, dom, 'device1', s)]['Bp'][f] / cells[(m, dom, 'device1', s)]['D'][f])
            zero[f] = float(np.exp(np.mean([g('M', s) - g(dom, s) for s in SNRS])))
        p = log_ratio(zero, one, files)
        res['Q2'][dom] = dict(p, verdict=sign(p, 'diffusion gains', 'regression gains', 'no detectable change'))
    v = [c['verdict'] for k, c in res['Q1'].items() if 'device1' in k]
    res['Q1_answer'] = 'no' if 'no' in v else 'yes' if all(x == 'yes' for x in v) else 'undecided'
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'report__p3d_two_domains.json'))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = compare(load)
    res.update(spec='docs/superpowers/specs/2026-12-17-two-dataset-design.md', git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for k, m in res['means'].items():
        print(f'{k:24s} ' + '  '.join(f'{n} {v:6.3f}' for n, v in m.items()))
    for q in ('Q1', 'Q2', 'Q3'):
        for k, p in res[q].items():
            print(f"{q} {k:16s} ratio {p['ratio']:.3f} (log {p['log']:+.3f} +- {p['se']:.3f}) {p['verdict']}")
    print('Q1 answer:', res['Q1_answer'], '| wrote', a.out)


if __name__ == '__main__':
    main()
