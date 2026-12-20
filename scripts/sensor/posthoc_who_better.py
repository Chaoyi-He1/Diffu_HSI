"""Post hoc (not pre-registered) summaries after the flower-seeds report (spec 2026-12-19 flower-seeds, results note section 7):
the diffusion prior against each regressor per setting, with the regressor's seed variation in the interval of
compare_flower_seeds.interval; the flower verdicts with seeds 42-45 only; and each run's geometric-mean RMSE on the flowers.
Written once to sensor/diag__p3f_who_better.json. B+ is one run per prior, so its own seed variation is not in any interval.

    python scripts/sensor/posthoc_who_better.py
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
from scripts.sensor import compare_flower_seeds as cfs  # noqa: E402
from scripts.sensor.compare_seed_repeat import seed_name as seed_name_p3s  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, record_names  # noqa: E402

SEEDS6 = (42, 43, 44, 45, 46, 47)
SEEDS_V = (42, 43)                       # the HSI-Drive specialist D_V has two seeds


def run(load):
    logv = lambda rec, m, files: np.log(np.array([rmse_by_file(rec, m)[f] for f in files], np.float64))
    files = {dom: load(cfs.seed_name('M', dom, 'device1', SNRS[0], 43))['files'] for dom in ('F', 'V')}
    rows = {}
    for dom in ('F', 'V'):
        fs = files[dom]
        for dev, snr in SETTINGS:
            cell = f'{dev}_{snr}'
            bM = logv(load(record_names('M', dom, dev, snr)[1]), 'Bp', fs)
            bS = logv(load(record_names(dom, dom, dev, snr)[1]), 'Bp', fs)
            if dom == 'F':
                spec = [bS - logv(load(cfs.seed_name('F', 'F', dev, snr, s)), 'D', fs) for s in SEEDS6]
                orig = [bS - logv(load(cfs.seed_name('F', 'F', dev, snr, 42, 'original')), 'D', fs)]
                rows.setdefault('F_specialists_6_seeds', {})[cell] = cfs.interval(spec, fs)
                rows.setdefault('F_specialists_seeds_42_45', {})[cell] = cfs.interval(spec[:4], fs)
                rows.setdefault('F_specialists_original_seed_42', {})[cell] = cfs.interval(orig, fs)
            else:
                spec = [bS - logv(load(seed_name_p3s('V', 'V', dev, snr, s)), 'D', fs) for s in SEEDS_V]
                rows.setdefault('V_specialists_2_seeds', {})[cell] = cfs.interval(spec, fs)
            for net in ('M', 'X'):
                v = [bM - logv(load(cfs.seed_name(net, dom, dev, snr, s)), 'D', fs) for s in SEEDS6]
                rows.setdefault(f'{dom}_joint_D_{net}_6_seeds', {})[cell] = cfs.interval(v, fs)
    logD, Bp, ck, files_of = cfs.load_all(load, SEEDS6)
    k4 = {f42: cfs.verdicts(r) | dict(result=r) for f42 in ('rerun', 'original')
          for r in [cfs.flower(logD, Bp, files_of['F'], SEEDS6[:4], f42)]}
    gm = {}
    for net in ('F', 'PF', 'M', 'X'):
        keys = (['42r', '42o'] if net == 'F' else [42]) + list(SEEDS6[1:])
        gm[net] = {str(s): float(np.exp(np.mean([logD[(net, s, 'F', 'device1', q)] for q in SNRS]))) for s in keys}
    gm['Bp'] = {m: float(np.exp(np.mean([Bp[(m, 'device1', q)] for q in SNRS]))) for m in ('F', 'M')}
    return dict(B_over_D=rows, seeds_42_45=k4, geometric_mean_rmse_F=gm,
                note='post hoc; ratio = exp(log); B+ is one run per prior and its seed variation is not in any interval')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'diag__p3f_who_better.json'))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; written once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = run(load)
    res.update(git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for row, cells in res['B_over_D'].items():
        print(f'{row:32s}', '  '.join(f"{c.split('_', 1)[1]}:{np.exp(e['log']):.3f}[{np.exp(e['lo']):.3f},{np.exp(e['hi']):.3f}]"
                                      for c, e in cells.items()))
    print('seeds 42-45:', {k: {kk: vv for kk, vv in v.items() if kk != 'result'} for k, v in res['seeds_42_45'].items()})
    print('wrote', a.out)


if __name__ == '__main__':
    main()
