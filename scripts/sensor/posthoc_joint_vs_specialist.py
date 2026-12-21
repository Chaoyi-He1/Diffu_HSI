"""Post hoc (not pre-registered) summary for the conclusion page (docs/conclusion_report.zh.html, section "one model for both"):
each network trained on both datasets against the specialist of each dataset, per setting.

    joint diffusion   B+_M / B+_F (flowers), B+_M / B+_V (HSI-Drive): one run per prior, interval from the test cubes only
    joint regressors  D_M / D_spec and D_X / D_spec, paired by seed: seeds 42-47 on the flowers (D_F's seed 42 = its rerun; the
                      original run is the sensitivity variant), seeds 42 and 43 on HSI-Drive (D_V has two seeds)

Intervals are compare_flower_seeds.interval (seed part + clustered cube part, Welch-Satterthwaite df). With two seeds the seed part
has one degree of freedom, so the HSI-Drive regressor intervals are wide; the pre-registered two-seed verdicts of the seed-repeat
report (S3, seed-averaged, cube part only) are a different and narrower rule. Also the geometric-mean RMSE of every model per setting.
Written once to sensor/diag__p3f_joint_vs_specialist.json.

    python scripts/sensor/posthoc_joint_vs_specialist.py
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
from scripts.sensor.compare_two_domains import SETTINGS, record_names  # noqa: E402

SEEDS6 = (42, 43, 44, 45, 46, 47)
SPEC_SEEDS = dict(F=SEEDS6, V=(42, 43))


def run(load):
    files = {dom: load(cfs.seed_name('M', dom, 'device1', 60, 43))['files'] for dom in ('F', 'V')}
    logv = lambda rec, m, dom: np.log(np.array([rmse_by_file(rec, m)[f] for f in files[dom]], np.float64))

    def d_spec(dom, dev, snr, s, f42='rerun'):
        if dom == 'V':
            return logv(load(seed_name_p3s('V', 'V', dev, snr, s)), 'D', dom)
        return logv(load(cfs.seed_name('F', 'F', dev, snr, s, f42)), 'D', dom)

    gm = lambda arrs: float(np.exp(np.mean([a.mean() for a in arrs])))
    out, rmse = {}, {}
    for dom in ('F', 'V'):
        fs, seeds = files[dom], SPEC_SEEDS[dom]
        for dev, snr in SETTINGS:
            cell = f'{dev}_{snr}'
            spec = {s: d_spec(dom, dev, snr, s) for s in seeds}
            joint = {net: {s: logv(load(cfs.seed_name(net, dom, dev, snr, s)), 'D', dom) for s in SEEDS6} for net in ('M', 'X')}
            b_spec = logv(load(record_names(dom, dom, dev, snr)[1]), 'Bp', dom)
            b_joint = logv(load(record_names('M', dom, dev, snr)[1]), 'Bp', dom)
            lin = logv(load(cfs.seed_name('M', dom, dev, snr, 43)), 'L', dom)
            e = dict(B_M_over_B_spec=cfs.interval([b_joint - b_spec], fs))
            for net in ('M', 'X'):
                e[f'D_{net}_over_D_spec'] = cfs.interval([joint[net][s] - spec[s] for s in seeds], fs)
                if dom == 'F':
                    orig = {**spec, 42: d_spec(dom, dev, snr, 42, 'original')}
                    e[f'D_{net}_over_D_spec_original_42'] = cfs.interval([joint[net][s] - orig[s] for s in seeds], fs)
            out.setdefault(dom, {})[cell] = e
            rmse.setdefault(dom, {})[cell] = dict(L=float(np.exp(lin.mean())), D_spec=gm(spec.values()),
                                                  D_M=gm(joint['M'].values()), D_X=gm(joint['X'].values()),
                                                  B_spec=float(np.exp(b_spec.mean())), B_M=float(np.exp(b_joint.mean())))
    return dict(joint_over_specialist=out, geometric_mean_rmse=rmse, spec_seeds={k: list(v) for k, v in SPEC_SEEDS.items()},
                note=('post hoc; ratio = exp(log); B+ is one run per prior and its seed variation is not in any interval; '
                      'D_spec on HSI-Drive has seeds 42 and 43 only (seed part with 1 df); geometric_mean_rmse of D is over '
                      'all seeds of that network (6 for D_M and D_X, 6 for D_F, 2 for D_V)'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'diag__p3f_joint_vs_specialist.json'))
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
    for dom, cells in res['joint_over_specialist'].items():
        for cell, e in cells.items():
            print(f'{dom} {cell:12s}', '  '.join(f"{k}:{np.exp(v['log']):.3f}[{np.exp(v['lo']):.3f},{np.exp(v['hi']):.3f}]"
                                                   for k, v in e.items()))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
