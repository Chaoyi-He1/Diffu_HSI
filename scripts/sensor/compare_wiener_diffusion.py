"""The report of section 4 of the Wiener-centred diffusion spec (2026-12-22): the statements of ruling 6 from the records of eval_wiener_diffusion.py.

    python scripts/sensor/compare_wiener_diffusion.py            # sensor/report__p5_wiener_diffusion.json, written once

Every comparison is B_W against one opponent: the mean over cubes of log(B_W / opponent), where a cube's value is the mean over the settings of the
statement and over a method's runs. Its standard error holds the cubes, clustered by paired_stats.source_image, and the variation between the runs of
each side (compare_spatial_baseline.contrast), with a t interval. better: the 95 % interval lies below 1; worse: above 1; undecided otherwise. The fresh
cubes decide; the old ones are reported next to them. Records that are missing, there twice or do not fit together are refused.

Where the spec leaves a choice, the reading that is hardest on B_W is taken (READINGS, copied into the report).
"""
import argparse
import collections
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, git_head  # noqa: E402
from scripts.sensor import eval_wiener_diffusion as E  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_spatial_baseline import MEAN, contrast, geo, seed_variance  # noqa: E402
from scripts.sensor.compare_two_domains import SNRS  # noqa: E402

OUT, SPEC = os.path.join(SENSOR_DIR, 'report__p5_wiener_diffusion.json'), 'docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md'
CLASSICAL = ('W', 'W_mix')
REGRESSORS = {d: tuple(k + c for k in E.KINDS[d] for c in ('', '+cm')) for d in N.DOMS}
CHANGED = 'mean_of_15_changed_sensors'
MEANS = {MEAN: tuple(f'device1_{q}' for q in SNRS), CHANGED: ('device2_30',) + N.CLOSED}
NEAR = ('P031', 'P083', 'P070', 'P054', 'P035')  # ruling 4: recorded within 10 minutes of a listed class
MARGIN, FEW_STATES, VERDICTS = 1.05, ('states_5_40', 'states_5_20'), ('better', 'worse', 'undecided')
READINGS = (
    'Seed variance: pooled over the two datasets on device 1 and device 2 (4 df). M3a, M3b, M7 and every changed sensor exist for flowers only, so there '
    'is nothing to pool: a method has the variance of its own three runs (2 df). D_WR has flowers only (2 df everywhere).',
    'M5 (ruling 6 names no settings): device 1, mean of the four SNRs, as in the table of section 4. "The best regressor" is every regressor.',
    'M5: the K draws moved to the estimate are 1.6 % too narrow because their own mean is taken out of them; this is corrected (crps_draws). The '
    'Gaussians are clamped to the range like the draws, and centred on the clamped estimate.',
    'M6: both block sizes on both datasets, mean of the four SNRs, against W, W_mix and every regressor with its Gaussian error field, and also '
    "against the Gaussian field around B_W's own estimate, which ruling 6 does not ask for.",
    'M7: 5 states at 40 dB and 5 states at 20 dB must each hold against every opponent.',
    'M6 and M7 hold only if all their comparisons do, so the p value of a statement is its largest one; Holm over these two.')
LIMITS = (
    'Flowers: unseen classes, one cube each. HSI-Drive: new patches of 12 recording runs that were compared before; 12 clusters.',
    'D_WR was trained on the kinds of change that M3 tests (shifts, gains, fewer states, blends, never device 2): it is one network for many sensors.',
    'White Gaussian noise of known level and a known response matrix.')


# ----------------------------------------------------------------------------- the statistics
class Scores:
    """v[cubes, dom, setting, method, metric] = {seed: [n] array}; files[cubes, dom]: the cubes, in that order. keep (a bool per flower cube) leaves
    cubes out."""

    def __init__(self, v, files):
        self.v, self.files = v, files

    def runs(self, cubes, dom, key, method, metric, over=None, keep=None):
        """The method's runs: per cube, the mean log score over the settings of `key`; over: relative to that other score of the same run."""
        at = MEANS.get(key, (key,)); out = []
        for seed in sorted(self.v[cubes, dom, at[0], method, metric]):
            log = lambda m: np.mean([np.log(self.v[cubes, dom, s, method, m][seed]) for s in at], axis=0)
            x = log(metric) - log(over) if over else log(metric); out.append(x[keep] if keep is not None and dom == 'F' else x)
        return out

    def spread(self, cubes, key, method, metric, over=None, keep=None):
        """(variance between the runs, df), pooled over the datasets that hold the method in this setting; None for a method without runs."""
        have = [d for d in N.DOMS if all((cubes, d, s, method, metric) in self.v for s in MEANS.get(key, (key,)))]
        groups = [self.runs(cubes, d, key, method, metric, over, keep) for d in have]
        return seed_variance(*groups) if any(len(g) > 1 for g in groups) else None

    def against(self, cubes, dom, key, opponent, metric='rmse_pct', other=None, keep=None):
        """B_W's `metric` over the opponent's `other` (default: the same score). opponent 'own_field': `other` is a score of the same B_W run, so the
        runs are paired and what they share cancels."""
        files, other = self.files[cubes, dom], other or metric
        if keep is not None and dom == 'F':
            files = [f for f, k in zip(files, keep) if k]
        if opponent == 'own_field':
            a, b = self.runs(cubes, dom, key, 'B_W', metric, other, keep), [np.zeros(len(files))]
            va, vb = self.spread(cubes, key, 'B_W', metric, other, keep), None
        else:
            a, b = self.runs(cubes, dom, key, 'B_W', metric, None, keep), self.runs(cubes, dom, key, opponent, other, None, keep)
            va, vb = self.spread(cubes, key, 'B_W', metric, None, keep), self.spread(cubes, key, opponent, other, None, keep)
        e = contrast(a, b, files, var_a=va, var_b=vb)
        p = float(2.0 * stats.t.cdf(e['log'] / e['se'], e['df'])) if e['log'] < 0 and e['se'] > 0 else float(e['log'] >= 0)
        return dict(e, p_better=p, verdict=VERDICTS[0] if e['hi'] < 0 else VERDICTS[1] if e['lo'] > 0 else VERDICTS[2])

    # the three kinds of comparison
    def rmse(self, cubes, dom, key, opponents, keep=None):
        return {o: self.against(cubes, dom, key, o, keep=keep) for o in opponents}

    def draws(self, cubes, dom, key, keep=None):
        """M5: the draws moved to the estimate against Gaussian error fields around B_W's and around every regressor's estimate."""
        return {o: self.against(cubes, dom, key, o, 'crps_moved', 'crps_field', keep) for o in ('own_field',) + REGRESSORS[dom]}

    def blocks(self, cubes, dom, key, n, keep=None):
        """M6: the draws' block means against the joint posteriors of W and W_mix and the Gaussian error fields."""
        q = f'crps_{n}x{n}'; other = lambda o: q if o in CLASSICAL else f'crps_field_{n}x{n}'
        return {o: self.against(cubes, dom, key, o, q, other(o), keep) for o in CLASSICAL + ('own_field',) + REGRESSORS[dom]}


def holm(p):
    """{name: Holm-adjusted p value}."""
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - i) * p[k])); out[k] = top
    return out


# ----------------------------------------------------------------------------- the records
def expected_names(cubes=E.TEST_CUBES):
    return {E.record_name(c, d, s, g): (c, d, s, g) for c in cubes for d in N.DOMS for s in E.PRIMARY[d] + E.SECONDARY[d] for g in E.groups_of(d, s)}


def expected_metrics(setting, method):
    """The scores that a record must hold of a method."""
    m, blocks = ['rmse_pct'], [f'{n}x{n}' for n in E.BLOCKS]
    if method in ('B_W',) + CLASSICAL and not (method == 'W' and setting in N.PIXELS):
        m += ['crps', 'cov90'] + ([] if setting in E.SECONDARY['F'] else [f'crps_{b}' for b in blocks])
    if method not in CLASSICAL and setting in E.SCALED:
        m += ['crps_field', 'cov90_field'] + [f'crps_field_{b}' for b in blocks]
    return m + (['crps_moved'] if method == 'B_W' else [])


def collect(records, lists=None):
    """Scores of [(file name without .json, record)]. A ValueError for a record that is missing, unknown or there twice, for files, noise levels,
    responses, sampler settings, checkpoints or hashes that do not agree, and for a score that is not one positive finite number per cube. lists:
    {(cubes, dom): relative paths} that the records must hold."""
    want, seen, bad = expected_names(), {}, []
    for file, r in records:
        key = E.record_name(r['cubes'], r['dom'], r['setting']['name'], r['group'])
        if key in seen or r['name'] != key or file != key:
            bad.append(f'{file}: a second record, or a renamed copy, of {key}')
        seen[key] = r
    bad += [f'{n}: missing' for n in want if n not in seen] + [f'{n}: not part of section 4' for n in seen if n not in want]
    if bad:
        raise ValueError(f'{len(bad)} records do not fit: ' + '; '.join(sorted(bad)[:8]))
    v, files, same = {}, {}, collections.defaultdict(dict)

    def agree(name, value, *what):
        """Every record that shares `what` must hold the same value."""
        same[what].setdefault(json.dumps(value, sort_keys=True), name)
    for name, r in seen.items():
        c, d, s, g = want[name]; p, st = r['provenance'], r['setting']; n = len(files.setdefault((c, d), r['files']))
        agree(name, r['files'], 'files', c, d)
        agree(name, [st[k] for k in ('sigma', 'R_sha256', 'snr_db', 'mode', 'sensor_device', 'scenario_sha')], 'noise level, response and scenario',
              d, s)
        agree(name, [p[k] for k in ('spatial_prior_sha256', 'sensor_config_sha', 'rho_files_sha256', 'k_rho')], 'prior and rho cubes', d)
        agree(name, [p[k]['sha256'] for k in ('checkpoint', 'cube_mean', 'mixture') if k in p], 'networks', d, g)
        if n != r['n'] or len(set(r['files'])) != n or [r['K'], r['steps'], p['epoch_rule']] != [E.K, E.STEPS, 'select_epoch_clean']:
            raise ValueError(f"{name}: n {r['n']} for {n} files, a cube twice, or not K = {E.K}, {E.STEPS} steps and the epoch rule")
        kind, seed = (None, 0) if g == 'classical' else E.parse_group(g)
        methods = ['B_W'] if kind == 'B_W' else [kind, kind + '+cm'] if kind else ['W'] + (['W_mix'] if s in E.PRIMARY[d] else [])
        if set(r['per_cube']) != set(methods):
            raise ValueError(f"{name}: methods {sorted(r['per_cube'])}, expected {methods}")
        for m in methods:
            for q in expected_metrics(s, m):
                x = np.asarray(r['per_cube'][m].get(q, []), np.float64)
                if x.shape != (n,) or not np.all(np.isfinite(x)) or (not q.startswith('cov') and np.any(x <= 0)):
                    raise ValueError(f'{name}: {m} {q} is not one positive finite number per cube')
                v.setdefault((c, d, s, m, q), {})[seed] = x
    split = [f'{what}: {list(x.values())[:2]}' for what, x in same.items() if len(x) > 1]
    if split:
        raise ValueError('records that must agree do not: ' + '; '.join(split[:6]))
    owner = collections.defaultdict(list)
    for (what, *k), x in same.items():
        if what == 'networks' and k[1] != 'classical':
            owner[json.loads(next(iter(x)))[0]].append(' '.join(k))
    if any(len(k) > 1 for k in owner.values()):
        raise ValueError(f'one checkpoint stands for several runs: {[k for k in owner.values() if len(k) > 1][:3]}')
    wrong = [k for k, f in (lists or {}).items() if files[k] != list(f)]
    if wrong:
        raise ValueError(f'{wrong}: the records do not hold the listed cubes')
    return Scores(v, files)


# ----------------------------------------------------------------------------- the statements
def statements(S, cubes, keep=None):
    """{statement: dict(holds, comparisons)} on one cube set."""
    named = lambda what, q: {f'{what} {o}': e for o, e in q.items()}; join = lambda parts: {k: e for q in parts for k, e in q.items()}
    c = dict(M1=named('F', S.rmse(cubes, 'F', MEAN, CLASSICAL, keep)), M2=named('V', S.rmse(cubes, 'V', MEAN, CLASSICAL)),
             M3a=named('F', S.rmse(cubes, 'F', CHANGED, CLASSICAL, keep)), M3b=named('F', S.rmse(cubes, 'F', CHANGED, REGRESSORS['F'], keep)),
             M4=join(named(d, S.rmse(cubes, d, MEAN, REGRESSORS[d], keep)) for d in N.DOMS),
             M5=join(named(d, S.draws(cubes, d, MEAN, keep)) for d in N.DOMS),
             M6=join(named(f'{d} {n}x{n}', S.blocks(cubes, d, MEAN, n, keep)) for d in N.DOMS for n in E.BLOCKS),
             M7=join(named(f'F {s}', S.rmse(cubes, 'F', s, CLASSICAL + REGRESSORS['F'], keep)) for s in FEW_STATES))
    out = {k: dict(holds=all(e['verdict'] == 'better' for e in q.values()), comparisons=q) for k, q in c.items()}
    out['fixed'] = dict(holds=out['M4']['holds'], what="every comparison of M4 below 1: B_W beats every regressor on the training sensor")
    out['M4'].update(holds=all(e['ratio_hi'] < MARGIN for e in c['M4'].values()), margin=MARGIN)
    for k, p in holm({k: max(e['p_better'] for e in c[k].values()) for k in ('M6', 'M7')}).items():
        out[k].update(p_holm=p, holds=out[k]['holds'] and p < 0.05)
    return out


SNR4, OTHER_SENSOR = 'mean of four SNRs', 'Flowers, changed sensor (mean over device 2 and 14 changed versions of device 1)'
WHERE = dict(M1=f'Flowers, device 1, {SNR4}', M2=f'HSI-Drive, device 1, {SNR4}', M3a=OTHER_SENSOR, M3b=OTHER_SENSOR,
             M4=f'Training sensor, both datasets, {SNR4}',
             M5=f'Device 1, both datasets, {SNR4}', M6=f'Secondary, Holm-corrected; device 1, both datasets, {SNR4}, 8 x 8 and 16 x 16 blocks',
             M7='Secondary, Holm-corrected; flowers, 5 states at 40 dB and at 20 dB')
CLAIM = dict(M1='B_W is more accurate than both classical methods, W and W_mix', M2='B_W is more accurate than both classical methods, W and W_mix',
             M3a='B_W, trained once and for no sensor, is more accurate than W and W_mix',
             M3b='B_W, trained once and for no sensor, is more accurate than every regressor, among them D_WR, one network trained for many sensors',
             M4='B_W is at most 5 % less accurate than every regressor',
             M5='the draws of B_W describe its error better than a Gaussian field scaled to that error, around the same estimate, and better than such a field '
                'around the estimate of every regressor describes the error of that regressor',
             M6='the draws of B_W describe the error of block means better than W, W_mix and the Gaussian error fields around B_W and every regressor',
             M7='B_W is more accurate than every opponent')
BEST = 'Diffusion is the best choice for this sensor'
SENSOR_CHANGE = 'One diffusion prior is the better choice when the sensor changes; for a fixed sensor a regressor is within 5 % or better'


def text(holds, worse=None, numbers=None):
    """dict(headline, rows): what ruling 6 allows to be written. holds: {M1 ... M7, fixed: bool}; worse: {statement: the opponents that beat B_W there};
    numbers: {statement: str}. A statement that fails is 'not established'; all that may be added is that B_W is worse, where an interval says so."""
    if holds['fixed'] and not holds['M4']:
        raise ValueError('intervals below 1 against every regressor but not below 1.05')
    num = lambda k: f' ({numbers[k]})' if (numbers or {}).get(k) else ''
    loses = lambda k: f" B_W is worse than {', '.join(worse[k])}." if (worse or {}).get(k) else ''
    headline = None
    if all(holds[k] for k in ('M1', 'M2', 'M3a', 'M3b', 'M4')):
        headline = (BEST if holds['fixed'] else SENSOR_CHANGE) + num('M4') + '.'
    return dict(headline=headline, rows={k: f"{WHERE[k]}: {'' if holds[k] else 'not established that '}{CLAIM[k]}{num(k)}.{loses(k)}" for k in WHERE})


def show(e):
    return f"{e['ratio']:.3f} [{e['ratio_lo']:.3f}, {e['ratio_hi']:.3f}]"


def written(st):
    """text() of a set of statements, with the ratios B_W / opponent."""
    c = {k: s['comparisons'] for k, s in st.items() if 'comparisons' in s}
    worse = {k: [f'{o} ({show(e)})' for o, e in q.items() if e['verdict'] == 'worse'] for k, q in c.items()}
    return text({k: s['holds'] for k, s in st.items()}, worse,
                {k: 'B_W over ' + '; '.join(f'{o} {show(e)}' for o, e in q.items()) for k, q in c.items()})


# ----------------------------------------------------------------------------- the report
def table(S, records):
    """{'cubes dataset setting': {method: geometric mean of every score over cubes and runs, mean coverage, network calls and seconds per cube}}"""
    out, cost = {}, collections.defaultdict(list)
    for r in records:
        for m in r['per_cube']:
            cost[r['cubes'], r['dom'], r['setting']['name'], m].append((r['network_calls'][m], r['seconds_per_cube'][m]))
    for (c, d, s, m, q), runs in S.v.items():
        x = list(runs.values()); calls, sec = zip(*cost[c, d, s, m])
        row = out.setdefault(f'{c} {d} {s}', {}).setdefault(m, dict(runs=len(x), network_calls=max(calls), seconds_per_cube=float(np.mean(sec))))
        row[q] = float(np.mean(x)) if q.startswith('cov') else geo([np.log(a) for a in x])
    return out


def report(S, records):
    """Everything but the provenance."""
    keep = np.array([not any(f'/{c}/' in f for c in NEAR) for f in S.files['fresh', 'F']])
    fresh, without = statements(S, 'fresh'), statements(S, 'fresh', keep)
    res = dict(statements=fresh, text=written(fresh), statements_old_cubes=statements(S, 'old'),
               old_cubes_note='compared since Phase 3; they decide nothing',
               without_the_five_classes=dict(classes=NEAR, n=int(keep.sum()), statements={k: without[k] for k in ('M1', 'M3a', 'M3b')}),
               comparisons={}, wins_and_losses={}, uncertainty={}, table=table(S, records))
    for c in E.TEST_CUBES:
        for d in N.DOMS:
            for s in E.PRIMARY[d] + E.SECONDARY[d] + ((MEAN, CHANGED) if d == 'F' else (MEAN,)):
                k = f'{c} {d} {s}'; q = res['comparisons'][k] = S.rmse(c, d, s, ('W',) if s in E.SECONDARY[d] else CLASSICAL + REGRESSORS[d])
                res['wins_and_losses'][k] = {v: [f'{o} {show(e)}' for o, e in q.items() if e['verdict'] == v] for v in VERDICTS}
            for s in E.SCALED + (MEAN,):
                own = {o: S.against(c, d, s, o, 'crps') for o in CLASSICAL}
                res['uncertainty'][f'{c} {d} {s}'] = dict(M5=S.draws(c, d, s), M6={f'{n}x{n}': S.blocks(c, d, s, n) for n in E.BLOCKS},
                                                          crps_of_the_draws_as_they_are=own)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval')); ap.add_argument('--out', default=OUT)
    ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')
    named = []
    for path in sorted(glob.glob(os.path.join(a.eval_dir, 'p5_*.json'))):
        with open(path) as f:
            named.append((os.path.basename(path)[:-len('.json')], json.load(f)))
    lists = {(c, d): [os.path.relpath(f, a.data_root) for f in E.test_files(c, d, a.data_root)] for c in E.TEST_CUBES for d in N.DOMS}
    S = collect(named, lists); recs = [r for _, r in named]; res = report(S, recs); prov = [r['provenance'] for r in recs]
    runs = {f"{r['dom']} {r['group']}": {k: p[k] for k in ('checkpoint', 'cube_mean', 'mixture') if k in p} for r, p in zip(recs, prov)}
    res.update(readings=READINGS, limits=LIMITS, runs=runs, K=E.K, steps=E.STEPS, n_records=len(recs),
               record_git_heads=sorted({str(p['git_head']) for p in prov}),
               record_code_sha256=sorted({json.dumps(p['code_sha256'], sort_keys=True) for p in prov}), spec=SPEC, git_head=git_head(),
               created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    print(res['text']['headline'] or 'No headline: every row stands for itself.')
    print('\n'.join(f'{k}: {t}' for k, t in res['text']['rows'].items()) + f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
