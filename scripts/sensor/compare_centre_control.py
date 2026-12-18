"""Phase 3d addendum (spec 2026-12-17 two-dataset, section 8): is the joint regressor's loss the pooled centre's or the mixing's?

Reads, per domain and setting, the regressor records of the specialist, of the control (trained on that domain only, with the
pooled prior as centre and scale) and of the model trained on both domains, pairs them per cube and splits the total loss
T = log(D_M / D_specialist) into the centre part C = log(D_control / D_specialist) and the mixing part X = log(D_M / D_control).
The pre-registered rule is applied to share = mean C / mean T per domain. Written once.

    python scripts/sensor/compare_centre_control.py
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
from scripts.paired_stats import cluster_se, source_image  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, record_names  # noqa: E402

N_BOOT, SEED = 10000, 0                          # spec 8.3
BOUND = dict(F=1.10, V=1.15)                     # prediction 1 (spec 8.4): D_control / D_specialist at every device-1 SNR
L_ATOL = 1e-4                                    # % of the range: L of the control against L of the joint model, per cube


def control_name(dom, dev, snr):
    return f'p3d_P{dom}_on_{dom}_{dev}_{snr}_main'


def entry(d, files):
    """mean, clustered SE and exp(mean) of a per-cube log ratio."""
    d = np.asarray(d, np.float64)
    se, G = cluster_se(d, files)
    return dict(log=float(d.mean()), se=se, ratio=float(np.exp(d.mean())), n_clusters=G, wins=int((d < 0).sum()), n=len(files))


def share_interval(c, t, files, n_boot=N_BOOT, seed=SEED):
    """share = mean(c) / mean(t) with a 95 % percentile interval from a cluster bootstrap: whole clusters (source_image) are
    drawn with replacement, as many as there are, and the share is the ratio of the sums of what was drawn."""
    c, t = np.asarray(c, np.float64), np.asarray(t, np.float64)
    if t.mean() <= 0:
        raise ValueError(f'the total loss is not positive (mean {t.mean():.4f}): there is nothing to split')
    keys = sorted({source_image(f) for f in files})
    pos = {k: i for i, k in enumerate(keys)}
    idx = np.array([pos[source_image(f)] for f in files])
    G = len(keys)
    cs, ts = np.bincount(idx, weights=c, minlength=G), np.bincount(idx, weights=t, minlength=G)
    draw = np.random.default_rng(seed).integers(0, G, size=(n_boot, G))
    num, den = cs[draw].sum(1), ts[draw].sum(1)
    ok = den > 0
    lo, hi = np.percentile(num[ok] / den[ok], [2.5, 97.5])
    return dict(share=float(c.mean() / t.mean()), lo=float(lo), hi=float(hi), n_clusters=G, n_boot=n_boot, n_dropped=int((~ok).sum()))


def verdict(s):
    """Spec 8.3: mostly the centre if the interval lies above 0.5, mostly the mixing if it lies below, otherwise both."""
    return 'centre' if s['lo'] > 0.5 else 'mixing' if s['hi'] < 0.5 else 'both'


def compare(load):
    res = dict(cells={}, domains={}, means={}, checkpoints={})
    for dom in ('F', 'V'):
        files, per = None, {}
        for dev, snr in SETTINGS:
            spec, mix, ctl = load(record_names(dom, dom, dev, snr)[0]), load(record_names('M', dom, dev, snr)[0]), load(control_name(dom, dev, snr))
            if len({r['setting']['sigma'] for r in (spec, mix, ctl)}) != 1:
                raise ValueError(f'{dom} at {dev} {snr}: the three records have different noise')
            files = files or mix['files']
            if ctl['files'] != files or mix['files'] != files or not set(files) <= set(spec['files']):
                raise ValueError(f'{dom} at {dev} {snr}: the records are not of the same cubes')
            m = dict(spec=rmse_by_file(spec, 'D'), ctl=rmse_by_file(ctl, 'D'), mix=rmse_by_file(mix, 'D'))
            Ls, Lc, Lm = rmse_by_file(spec, 'L'), rmse_by_file(ctl, 'L'), rmse_by_file(mix, 'L')
            worst = max(abs(Lc[f] - Lm[f]) for f in files)
            if worst > L_ATOL:                   # same prior, same noise: the two linear estimates must be one
                raise ValueError(f'{dom} at {dev} {snr}: L of the control and of the joint model differ by up to {worst:.2e}')
            lg = {k: np.log(np.array([v[f] for f in files])) for k, v in m.items()}
            c, x, t = lg['ctl'] - lg['spec'], lg['mix'] - lg['ctl'], lg['mix'] - lg['spec']
            key = f'{dom}_{dev}_{snr}'
            res['cells'][key] = dict(C=entry(c, files), X=entry(x, files), T=entry(t, files))
            res['means'][key] = dict(L_specialist=float(np.mean([Ls[f] for f in files])), L_pooled=float(np.mean([Lc[f] for f in files])),
                                     D_specialist=float(np.exp(lg['spec']).mean()), D_control=float(np.exp(lg['ctl']).mean()),
                                     D_joint=float(np.exp(lg['mix']).mean()))
            if dev == 'device1':
                per[snr] = (c, t)
            res['checkpoints'].setdefault(dom, {k: ctl['provenance']['checkpoints']['regress'][k] for k in ('path', 'epoch', 'sha256')})
        c, t = np.mean([per[s][0] for s in SNRS], axis=0), np.mean([per[s][1] for s in SNRS], axis=0)
        s = share_interval(c, t, files)
        cs = {snr: res['cells'][f'{dom}_device1_{snr}']['C'] for snr in SNRS}
        res['domains'][dom] = dict(C=entry(c, files), X=entry(t - c, files), T=entry(t, files), share=s, verdict=verdict(s),
                                   prediction_1=dict(share_below_half=bool(s['share'] < 0.5), bound=BOUND[dom],
                                                     ratio_within_bound=bool(all(p['ratio'] <= BOUND[dom] for p in cs.values()))),
                                   prediction_2=dict(C_largest_at_20=bool(max(cs, key=lambda k: cs[k]['log']) == 20)))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'report__p3d_centre_control.json'))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = compare(load)
    res.update(spec='docs/superpowers/specs/2026-12-17-two-dataset-design.md section 8', git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'),
               rule='share = mean C / mean T over the four device-1 SNRs; centre if the 95 % cluster-bootstrap interval lies above 0.5, '
                    'mixing if it lies below, otherwise both')
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for k, m in res['means'].items():
        p = res['cells'][k]
        print(f"{k:16s} D spec {m['D_specialist']:6.3f}  control {m['D_control']:6.3f}  joint {m['D_joint']:6.3f} | "
              f"C {p['C']['log']:+.3f} +- {p['C']['se']:.3f}  X {p['X']['log']:+.3f} +- {p['X']['se']:.3f}  T {p['T']['log']:+.3f}")
    for dom, r in res['domains'].items():
        s = r['share']
        print(f"{dom}: C {r['C']['log']:+.3f} +- {r['C']['se']:.3f}  X {r['X']['log']:+.3f} +- {r['X']['se']:.3f}  T {r['T']['log']:+.3f} | "
              f"share {s['share']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}] -> {r['verdict']} | predictions {r['prediction_1']} {r['prediction_2']}")
    print('wrote', a.out)


if __name__ == '__main__':
    main()
