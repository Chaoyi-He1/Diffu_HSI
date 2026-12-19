"""Seed repeat of the six sensor regressors of Phases 3d and 3e (spec 2026-12-19 seed-repeat): seed variation (S1), the centre
control on two seeds (S2) and the earlier verdicts on two seeds (S3). Reads the seed-42 records of each regressor and its seed-43
records, pairs them per cube and applies the pre-registered rules. Written once.

    python scripts/sensor/compare_seed_repeat.py
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import git_head  # noqa: E402
from scripts.sensor.compare_centre_control import N_BOOT, SEED, control_name, entry, share_interval, verdict  # noqa: E402
from scripts.sensor.compare_mixture_prior import mixture_name  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, q1, record_names, sign  # noqa: E402

NETS = dict(F=('F',), V=('V',), M=('F', 'V'), PF=('F',), PV=('V',), X=('F', 'V'))     # network -> the domains it is scored on
SEEDS = (42, 43)
L_ATOL = 1e-4                                    # % of the range: L of the two seeds' records, per cube
P1_D, P1_SIGMA, P2_RANGE = 0.02, 0.01, (0.45, 0.65)   # predictions 1 and 2 (spec 4)


def seed_name(net, dom, dev, snr, seed):
    """The record of L and D of network `net` (spec 2) with seed `seed` on domain `dom`'s test cubes."""
    if seed == 43:
        return f'p3s_{net}_on_{dom}_{dev}_{snr}_main'
    if net in ('F', 'V', 'M'):
        return record_names(net, dom, dev, snr)[0]
    if net in ('PF', 'PV'):
        return control_name(dom, dev, snr)
    return mixture_name(dom, dev, snr)


def spec_net(dom):
    return dom                                   # the specialist of a domain is the network named after it


def compare(load):
    res = dict(S1={}, S2={}, S3={}, cells={}, checkpoints={})
    logD, files_of = {}, {}                      # (net, dom, dev, snr, seed) -> per-cube log RMSE of D [n]; dom -> files
    Bp = {}                                      # (model, dom, dev, snr) -> {file: B+ RMSE}, model F / V / M
    for net, doms in NETS.items():
        for dom in doms:
            for dev, snr in SETTINGS:
                a, b = (load(seed_name(net, dom, dev, snr, s)) for s in SEEDS)
                if a['setting']['sigma'] != b['setting']['sigma']:
                    raise ValueError(f'{net} on {dom} at {dev} {snr}: the two seeds\' records have different noise')
                files = files_of.setdefault(dom, b['files'])
                if b['files'] != files or not set(files) <= set(a['files']):
                    raise ValueError(f'{net} on {dom} at {dev} {snr}: the records are not of the same cubes')
                La, Lb = rmse_by_file(a, 'L'), rmse_by_file(b, 'L')
                worst = max(abs(La[f] - Lb[f]) for f in files)
                if worst > L_ATOL:               # same prior, same noise: one linear estimate
                    raise ValueError(f'{net} on {dom} at {dev} {snr}: L of the two seeds differs by up to {worst:.2e}')
                for s, r in zip(SEEDS, (a, b)):
                    d = rmse_by_file(r, 'D')
                    logD[(net, dom, dev, snr, s)] = np.log(np.array([d[f] for f in files]))
                    res['checkpoints'].setdefault(f'{net}_s{s}', {k: r['provenance']['checkpoints']['regress'][k] for k in ('path', 'epoch', 'sha256')})
    for dom in ('F', 'V'):
        for dev, snr in SETTINGS:
            for m in (dom, 'M'):
                bp = load(record_names(m, dom, dev, snr)[1])
                if bp['setting']['sigma'] != load(seed_name(m, dom, dev, snr, 43))['setting']['sigma'] or not set(files_of[dom]) <= set(bp['files']):
                    raise ValueError(f'B+ of {m} on {dom} at {dev} {snr} does not pair with the regressor records')
                v = rmse_by_file(bp, 'Bp')
                Bp[(m, dom, dev, snr)] = np.log(np.array([v[f] for f in files_of[dom]]))

    avg = lambda net, dom, dev, snr: 0.5 * (logD[(net, dom, dev, snr, 42)] + logD[(net, dom, dev, snr, 43)])
    one = lambda s: (lambda net, dom, dev, snr: logD[(net, dom, dev, snr, s)])
    snr_mean = lambda f: np.mean([f(s) for s in SNRS], axis=0)

    # S1: seed variation
    ds = []
    for net, doms in NETS.items():
        for dom in doms:
            files = files_of[dom]
            cells = {f'{dev}_{snr}': entry(logD[(net, dom, dev, snr, 43)] - logD[(net, dom, dev, snr, 42)], files) for dev, snr in SETTINGS}
            d = entry(snr_mean(lambda s: logD[(net, dom, 'device1', s, 43)] - logD[(net, dom, 'device1', s, 42)]), files)
            res['S1'][f'{net}_on_{dom}'] = dict(device1_mean=d, cells=cells)
            ds.append(d['log'])
    sigma = float(np.sqrt(np.mean(np.square(ds)) / 2))
    res['S1_sigma_seed'] = sigma
    res['prediction_1'] = dict(max_abs_d=float(np.max(np.abs(ds))), sigma_seed=sigma,
                               held=bool(np.max(np.abs(ds)) <= P1_D and sigma <= P1_SIGMA))

    # S2: the centre control on two seeds
    def split(dom, spec_f, ctl_f, mix_f):
        files = files_of[dom]
        c = snr_mean(lambda s: ctl_f('P' + dom, dom, 'device1', s) - spec_f(dom, dom, 'device1', s))
        t = snr_mean(lambda s: mix_f('M', dom, 'device1', s) - spec_f(dom, dom, 'device1', s))
        return c, t, files
    settled = {}
    for dom in ('F', 'V'):
        c, t, files = split(dom, avg, avg, avg)
        s = share_interval(c, t, files)
        v = verdict(s)
        combos = {f'spec{a}_ctl{b}_joint{m}': float(np.mean(split(dom, one(a), one(b), one(m))[0]) / np.mean(split(dom, one(a), one(b), one(m))[1]))
                  for a, b, m in itertools.product(SEEDS, repeat=3)}
        side = (lambda x: x > 0.5) if v == 'centre' else (lambda x: x < 0.5)
        settled[dom] = bool(v in ('centre', 'mixing') and all(side(x) for x in combos.values()))
        res['S2'][dom] = dict(C=entry(c, files), X=entry(t - c, files), T=entry(t, files), share=s, verdict=v, seed_combinations=combos,
                              settled=settled[dom], larger_part=(v if settled[dom] else 'not settled'))
    res['prediction_2'] = dict(range=list(P2_RANGE), held=bool(all(P2_RANGE[0] <= res['S2'][d]['share']['share'] <= P2_RANGE[1] for d in 'FV')
                                                               and not all(settled.values())))

    # S3: Phase 3d's Q1 / Q2 and Phase 3e's QX1 / QX2 with seed-averaged regressors (B+ unchanged), next to seed 42 alone
    for label, f in (('two_seeds', avg), ('seed_42', one(42))):
        out = dict(Q1={}, QX1={}, Q2={}, QX2={})
        for dom in ('F', 'V'):
            files = files_of[dom]
            for dev, snr in SETTINGS:
                key = f'{dom}_{dev}_{snr}'
                for q, net in (('Q1', 'M'), ('QX1', 'X')):
                    p = entry(f(net, dom, dev, snr) - f(dom, dom, dev, snr), files)
                    out[q][key] = dict(p, verdict=q1(p) if dev == 'device1' else 'reported only')
            for q, net in (('Q2', 'M'), ('QX2', 'X')):
                delta = snr_mean(lambda s: (Bp[('M', dom, 'device1', s)] - f(net, dom, 'device1', s))
                                 - (Bp[(dom, dom, 'device1', s)] - f(dom, dom, 'device1', s)))
                p = entry(delta, files)
                out[q][dom] = dict(p, verdict=sign(p, 'diffusion gains', 'regression gains', 'no detectable change'))
        for q in ('Q1', 'QX1'):
            v = [c['verdict'] for k, c in out[q].items() if 'device1' in k]
            out[q + '_answer'] = 'no' if 'no' in v else 'yes' if all(x == 'yes' for x in v) else 'undecided'
        res['S3'][label] = out
    s3 = res['S3']
    res['prediction_3'] = dict(Q2_diffusion_gains=bool(all(s3['two_seeds']['Q2'][d]['verdict'] == 'diffusion gains' for d in 'FV')),
                               QX_unchanged=bool(all(s3['two_seeds']['QX2'][d]['verdict'] == s3['seed_42']['QX2'][d]['verdict'] for d in 'FV')
                                                 and s3['two_seeds']['QX1_answer'] == s3['seed_42']['QX1_answer']))
    res['prediction_3']['held'] = res['prediction_3']['Q2_diffusion_gains'] and res['prediction_3']['QX_unchanged']
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'report__p3s_seed_repeat.json'))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = compare(load)
    res.update(spec='docs/superpowers/specs/2026-12-19-seed-repeat-design.md', git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'),
               n_boot=N_BOOT, boot_seed=SEED)
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for k, r in res['S1'].items():
        d = r['device1_mean']
        print(f"S1 {k:8s} seed 43 / 42 {d['ratio']:.4f} (log {d['log']:+.4f} +- {d['se']:.4f})")
    print(f"S1 sigma_seed {res['S1_sigma_seed']:.4f} | prediction 1 held: {res['prediction_1']['held']}")
    for dom, r in res['S2'].items():
        s = r['share']
        print(f"S2 {dom}: share {s['share']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}] -> {r['verdict']}; seed combinations "
              f"{min(r['seed_combinations'].values()):.3f}..{max(r['seed_combinations'].values()):.3f}; larger part: {r['larger_part']}")
    for label, o in res['S3'].items():
        print(f"S3 {label}: Q1 {o['Q1_answer']} QX1 {o['QX1_answer']} | Q2 " + ', '.join(f"{d} {o['Q2'][d]['verdict']}" for d in 'FV')
              + ' | QX2 ' + ', '.join(f"{d} {o['QX2'][d]['verdict']}" for d in 'FV'))
    print('predictions held:', {k: res[k]['held'] for k in ('prediction_1', 'prediction_2', 'prediction_3')}, '| wrote', a.out)


if __name__ == '__main__':
    main()
