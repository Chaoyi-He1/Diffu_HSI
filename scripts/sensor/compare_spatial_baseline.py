"""Reports of the spatial-baseline spec (2026-12-21) on the test cubes.

    python scripts/sensor/compare_spatial_baseline.py --part a     # W against the existing regressors and diffusion priors
    python scripts/sensor/compare_spatial_baseline.py --part b     # the repaired networks D_W and B+f against W and their originals

Every value is log(other / W) or log(a / b) of per-cube RMSEs; an estimate over several seeds counts their variation
(compare_flower_seeds.interval), one over a single run the cubes alone (clustered SE, t interval). Each report is written once.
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
from scripts.sensor import compare_flower_seeds as CFS  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_oral_domain import t_interval  # noqa: E402
from scripts.sensor.compare_seed_repeat import seed_name as seed_name_p3s  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, record_names  # noqa: E402
from scripts.sensor.scenarios_3b import SCENARIOS  # noqa: E402

D_SEEDS = dict(F=(42, 43, 44, 45, 46, 47), V=(42, 43))
J_SEEDS = (42, 43, 44, 45, 46, 47)
MEAN = 'mean_of_4_snrs'
SPEC = 'docs/superpowers/specs/2026-12-21-spatial-linear-baseline-design.md'
REPORTS = dict(a='report__w0_spatial_baseline.json', b='report__w1_repaired_networks.json')


def d_record(dom, dev, snr, seed):
    """The specialist regressor's record (D_F's seed 42 is its rerun on this machine)."""
    return CFS.seed_name('F', 'F', dev, snr, seed) if dom == 'F' else seed_name_p3s('V', 'V', dev, snr, seed)


class Book:
    """Per-cube log RMSEs on fixed test cubes; every record of a setting must share one noise level."""

    def __init__(self, load, files):
        self.load, self.files, self.sigma, self.ck = load, files, {}, {}

    def rec(self, name, setting):
        r = self.load(name)
        if self.sigma.setdefault(setting, r['setting']['sigma']) != r['setting']['sigma']:
            raise ValueError(f'{name}: another noise level than the other records of {setting}')
        for k, c in (r['provenance'].get('checkpoints') or {}).items():
            self.ck[f'{name}:{k}'] = dict(run=os.path.basename(os.path.dirname(c['path'])), epoch=c['epoch'], sha256=c['sha256'])
        return r

    def log(self, name, method, dom, setting):
        r = self.rec(name, setting)
        if not set(self.files[dom]) <= set(r['files']):
            raise ValueError(f'{name}: the record lacks test cubes')
        d = rmse_by_file(r, method)
        v = np.array([d[f] for f in self.files[dom]], np.float64)
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            raise ValueError(f'{name}: {method} has a non-finite or non-positive RMSE')
        return np.log(v)

    def col(self, name, method, key, dom, setting):
        r = self.rec(name, setting); d = dict(zip(r['files'], r['per_cube'][method][key]))
        return np.array([d[f] for f in self.files[dom]], np.float64)


def seed_variance(*groups):
    """(s^2, df): the variance between the runs' cube means, pooled over the groups of runs (each a list of arrays), df-weighted."""
    g = [[float(np.mean(x)) for x in runs] for runs in groups if len(runs) > 1]
    df = sum(len(v) - 1 for v in g)
    return float(sum((len(v) - 1) * np.var(v, ddof=1) for v in g) / df), df


def contrast(a, b, files, var_a=None, var_b=None):
    """log(a / b) with a, b lists of runs (arrays per cube), given as ratio > 1 when b is more accurate. The variation between the runs of
    a side counts, the sides being unpaired; var_a / var_b = (s^2, df) replaces a side's own estimate (rulings 1 and 2), also for
    a single run."""
    a, b = [np.asarray(x) for x in a], [np.asarray(x) for x in b]
    se, G = cluster_se(np.mean(a, axis=0) - np.mean(b, axis=0), files)
    runs = []
    for s, v in ((a, var_a), (b, var_b)):
        if v is None and len(s) > 1:
            v = seed_variance(s)
        if v is not None:
            runs.append((v[0] / len(s), v[1]))
    e = t_interval(float(np.mean(a) - np.mean(b)), se, G, runs)
    return dict(e, runs=[len(a), len(b)], wins_of_b=int(np.sum(np.mean(a, axis=0) > np.mean(b, axis=0))), n=len(files))


def winner(e, a, b):
    """Who is more accurate; e is log(a / b)."""
    return b if e['lo'] > 0 else a if e['hi'] < 0 else 'undecided'


def over_settings(get):
    """{key: runs} of get(dev, snr) for the five settings and for the per-cube mean over the four device-1 SNRs."""
    out = {f'{d}_{q}': get(d, q) for d, q in SETTINGS}
    out[MEAN] = [np.mean([out[f'device1_{q}'][i] for q in SNRS], axis=0) for i in range(len(out['device1_60']))]
    return out


def geo(runs):
    return float(np.exp(np.mean([np.mean(r) for r in runs])))


def part_a(load, files):
    B = Book(load, files)
    res = dict(specialists={}, joint={}, snapshot={}, changed_sensor={}, pixel_patterns={}, wrong_prior={}, uncertainty={}, geometric_mean_rmse={}, by_seed={}, by_folder={})
    spread = {}

    def put(group, key, w, others, dom, spread={}):
        for name, runs in others.items():
            e = contrast(runs, w, files[dom], var_a=spread.get(name))
            res[group][f'{name}_over_W_{key}'] = dict(e, verdict=winner(e, name, 'W'))
        res['geometric_mean_rmse'][f'{group}_{key}'] = {k: geo(v) for k, v in dict(others, W=w).items()}
    for dom in ('F', 'V'):
        other = 'V' if dom == 'F' else 'F'
        W = over_settings(lambda d, q: [B.log(N.w_name(dom, dom, d, q), 'L', dom, (d, q))])
        X = over_settings(lambda d, q: [B.log(N.w_name(other, dom, d, q), 'L', dom, (d, q))])
        D = over_settings(lambda d, q: [B.log(d_record(dom, d, q, s), 'D', dom, (d, q)) for s in D_SEEDS[dom]])
        P = over_settings(lambda d, q: [B.log(record_names(dom, dom, d, q)[1], 'Bp', dom, (d, q))])
        J = {n: over_settings(lambda d, q, n=n: [B.log(CFS.seed_name(n, dom, d, q, s), 'D', dom, (d, q)) for s in J_SEEDS]) for n in ('M', 'X')}
        PM = over_settings(lambda d, q: [B.log(record_names('M', dom, d, q)[1], 'Bp', dom, (d, q))])

        def pick(d, q):                          # one filter for both datasets: each cube takes the prior its readings favour (Phase 3e's weights)
            r = B.rec(CFS.seed_name('X', dom, d, q, 42), (d, q)); k = dict(zip(r['files'], np.argmax(r['mix_weights'], axis=1)))
            own = np.array([k[f] == 'FV'.index(dom) for f in files[dom]])
            res['uncertainty'].setdefault('cubes_given_the_other_prior', {})[f'{dom}_{d}_{q}'] = int((~own).sum())
            return [np.where(own, W[f'{d}_{q}'][0], X[f'{d}_{q}'][0])]
        WM = over_settings(pick)
        for key in W:
            v = seed_variance(D[key], J['M'][key], J['X'][key]) if dom == 'V' else None      # ruling 1: D_V has two seeds
            put('specialists', f'{dom}_{key}', W[key], dict(D=D[key], Bp=P[key]), dom, dict(D=v))
            own = contrast(D[key], W[key], files[dom])
            res['by_seed'][f'{dom}_{key}'] = dict(own_seed_variance=[own['ratio_lo'], own['ratio_hi']], per_seed={
                str(s): [contrast([x], W[key], files[dom])[q] for q in ('ratio', 'ratio_lo', 'ratio_hi')] for s, x in zip(D_SEEDS[dom], D[key])})
            if dom == 'F':                       # P022 is the one test folder that also holds training patches
                seen = np.array(['/P022/' in f for f in files['F']]); d = np.mean(D[key], axis=0) - W[key][0]
                res['by_folder'][key] = {n: dict(n=int(m.sum()), D_over_W=float(np.exp(d[m].mean()))) for n, m in (('P022', seen), ('others', ~seen)) if m.any()}
            spread[(dom, key)] = seed_variance(D[key])
            put('joint', f'{dom}_{key}', WM[key], dict(D_M=J['M'][key], D_X=J['X'][key], Bp_M=PM[key]), dom)
            res['wrong_prior'][f'{dom}_{key}'] = geo(X[key]) / geo(W[key])
        for d, q in SETTINGS:
            w, p = N.w_name(dom, dom, d, q), record_names(dom, dom, d, q)[1]
            c = [np.log(B.col(p, 'Bp', 'crps', dom, (d, q)))], [np.log(B.col(w, 'L', 'crps', dom, (d, q)))]
            e = contrast(*c, files[dom])
            res['uncertainty'][f'{dom}_{d}_{q}'] = dict(crps_Bp_over_W=dict(e, verdict=winner(e, 'Bp', 'W')), cov90={
                'W': float(B.col(w, 'L', 'cov90', dom, (d, q)).mean()), 'Bp': float(B.col(p, 'Bp', 'cov90', dom, (d, q)).mean())})
    for d, q in N.SNAPSHOTS:
        base = f'e3_device1_snapshot_{q}' if d == 'device1' else f'e4_device2_snapshot_{q}'
        st = ('snapshot', d, q)
        put('snapshot', f'{d}_{q}', [B.log(N.w_snapshot(d, q), 'L', 'F', st)], dict(D=[B.log(N.d_snapshot(s, d, q), 'D', 'F', st) for s in N.DF_SEEDS], Bp=[B.log(base + '_Bp', 'Bp', 'F', st)]), 'F')
    for n in N.CLOSED:                           # D's one run gets D_F's seed variance at the same SNR on the unchanged sensor (ruling 2)
        snr = int(SCENARIOS[n]['snr_db'])
        put('changed_sensor', n, [B.log(N.w_scenario(n), 'L', 'F', n)], dict(D=[B.log(f'g_{n}_main', 'D', 'F', n)], Bp=[B.log(f'g_{n}_B', 'Bp', 'F', n)]), 'F',
            dict(D=spread[('F', f'device1_{snr}')]))
    for n in N.PIXELS:
        o = dict(Bp=[B.log(f'g_{n}_B', 'Bp', 'F', n)], L_interp=[B.log(f'g_{n}_interp', 'L_interp_plain', 'F', n)])
        if n.startswith('stride'):
            o['DT'] = [B.log(f'g_{n}_DT', 'DT', 'F', n)]
        put('pixel_patterns', n, [B.log(N.w_scenario(n), 'L', 'F', n)], o, 'F')
    res['main'] = {f'{n}_{dom}': res['specialists'][f'{n}_over_W_{dom}_{MEAN}']['verdict'] for dom in ('F', 'V') for n in ('D', 'Bp')}
    s, r = res['specialists'], lambda k: res['specialists'][k]['ratio']
    res['predictions'] = {
        '1': all(v == 'W' for v in res['main'].values()) and all(r(f'D_over_W_F_{d}_{q}') >= 1.4 for d, q in SETTINGS),
        '2': 1.0 <= r('D_over_W_V_device1_20') <= 1.25 and r('D_over_W_V_device1_60') >= 1.15,
        '3': res['snapshot']['D_over_W_device1_60']['verdict'] == 'W' and res['snapshot']['D_over_W_device1_30']['verdict'] == 'undecided'
             and all(res['snapshot'][f'Bp_over_W_device1_{q}']['verdict'] == 'W' for q in (60, 40, 30, 20)),
        '4': sum(res['changed_sensor'][f'Bp_over_W_{n}']['verdict'] == 'W' for n in N.CLOSED) >= 12,
        '5': all(res['pixel_patterns'][f'Bp_over_W_{n}']['verdict'] == 'W' for n in N.PIXELS),
        '6': all(res['joint'][f'{n}_over_W_{dom}_{MEAN}']['verdict'] == 'W' for n in ('D_M', 'D_X', 'Bp_M') for dom in ('F', 'V')),
        '7': all(0.86 <= res['uncertainty'][f'{dom}_{d}_{q}']['cov90']['W'] <= 0.95 for dom in ('F', 'V') for d, q in SETTINGS)}
    return res, B


def part_b(load, files):
    B = Book(load, files)
    res = dict(against_W={}, against_original={}, Bf_over_DW={}, geometric_mean_rmse={}, uncertainty={}, by_seed={})
    T = {}
    for dom in ('F', 'V'):
        J = lambda n: over_settings(lambda d, q: [B.log(CFS.seed_name(n, dom, d, q, s), 'D', dom, (d, q)) for s in J_SEEDS])
        T[dom] = dict(W=over_settings(lambda d, q: [B.log(N.w_name(dom, dom, d, q), 'L', dom, (d, q))]),
                      D=over_settings(lambda d, q: [B.log(d_record(dom, d, q, s), 'D', dom, (d, q)) for s in D_SEEDS[dom]]),
                      Bp=over_settings(lambda d, q: [B.log(record_names(dom, dom, d, q)[1], 'Bp', dom, (d, q))]),
                      D_W=over_settings(lambda d, q: [B.log(N.dw_name(dom, s, d, q), 'D', dom, (d, q)) for s in N.DW_SEEDS]),
                      Bf=over_settings(lambda d, q: [B.log(N.bf_name(dom, d, q), 'Bf', dom, (d, q))]), M=J('M'), X=J('X'))
    for dom in ('F', 'V'):
        t = T[dom]
        for key in t['W']:
            k, vw = f'{dom}_{key}', seed_variance(T['F']['D_W'][key], T['V']['D_W'][key])                # ruling 1
            vd = seed_variance(t['D'][key], t['M'][key], t['X'][key]) if dom == 'V' else None
            for name, old, va, vb in (('D_W', 'D', vw, vd), ('Bf', 'Bp', None, None)):
                e = contrast(t[name][key], t['W'][key], files[dom], var_a=va)
                res['against_W'][f'{name}_over_W_{k}'] = dict(e, verdict=winner(e, name, 'W'))
                e = contrast(t[name][key], t[old][key], files[dom], var_a=va, var_b=vb)
                res['against_original'][f'{name}_over_{old}_{k}'] = dict(e, verdict=winner(e, name, old))
            e = contrast(t['Bf'][key], t['D_W'][key], files[dom], var_b=vw)
            res['Bf_over_DW'][k] = dict(e, verdict=winner(e, 'diffusion', 'regression'))
            res['by_seed'][k] = {str(s): float(np.exp(np.mean(x - t['W'][key][0]))) for s, x in zip(N.DW_SEEDS, t['D_W'][key])}
            res['geometric_mean_rmse'][k] = {n: geo(t[n][key]) for n in ('W', 'D', 'Bp', 'D_W', 'Bf')}
        for d, q in SETTINGS:
            res['uncertainty'][f'{dom}_{d}_{q}'] = {n: {m: float(B.col(r, meth, m, dom, (d, q)).mean()) for m in ('crps', 'cov90')}
                                                   for n, r, meth in (('W', N.w_name(dom, dom, d, q), 'L'), ('Bf', N.bf_name(dom, d, q), 'Bf'))}
    res['main'] = {f'{n}_{dom}': res['against_W'][f'{n}_over_W_{dom}_{MEAN}']['verdict'] for dom in ('F', 'V') for n in ('D_W', 'Bf')}
    return res, B


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', choices=('a', 'b'), required=True)
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval')); ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(SENSOR_DIR, REPORTS[a.part])
    if os.path.exists(out):
        raise FileExistsError(f'{out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    files = {dom: load(CFS.seed_name('M', dom, 'device1', SNRS[0], 43))['files'] for dom in ('F', 'V')}
    res, B = dict(a=part_a, b=part_b)[a.part](load, files)
    res.update(checkpoints=B.ck, spec=SPEC, git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)
    for g in ('specialists', 'joint', 'snapshot', 'changed_sensor', 'pixel_patterns', 'against_W', 'against_original', 'Bf_over_DW'):
        for k, e in res.get(g, {}).items():
            print(f"{g:16s} {k:40s} {e['ratio']:.3f} [{e['ratio_lo']:.3f}, {e['ratio_hi']:.3f}] {e['verdict']}")
    print({k: res[k] for k in ('main', 'predictions') if k in res}, '| wrote', out)


if __name__ == '__main__':
    main()
