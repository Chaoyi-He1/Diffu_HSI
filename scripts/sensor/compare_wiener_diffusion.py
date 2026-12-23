"""The report of section 4 of the Wiener-centred diffusion spec (2026-12-22): the statements of rulings 6, 9 and 10 from the records of
eval_wiener_diffusion.py, for the datasets on which the pilot opened the gate.

    python scripts/sensor/compare_wiener_diffusion.py            # sensor/report__p5_wiener_diffusion.json, written once

Every comparison is B_W against one opponent: the mean over cubes of log(B_W / opponent), where a cube's value is the mean over the settings of the
statement and over a method's runs. Its standard error holds the cubes, clustered by paired_stats.source_image, and the variation between the runs of
each side (compare_spatial_baseline.contrast), with a t interval. better: the 95 % interval lies below 1; worse: above 1; undecided otherwise. The fresh
cubes decide; the old ones are reported next to them. Records that are missing, there twice or do not fit together are refused, and so are records whose
code is not that of the commit they state: the report is made in a checkout.

A comparison whose seed variance is pooled over the datasets also holds `own_seeds`, the interval with the runs of its own dataset alone;
depends_on_seed_variance marks a verdict (in M4: whether the upper bound is below 1.05), or a statement, that would then be another one.

Where the spec leaves a choice, the reading that is hardest on B_W is taken (readings, copied into the report).
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import subprocess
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
from scripts.sensor.p5_networks import frozen_networks  # noqa: E402
from scripts.sensor.pilot_wiener_diffusion import OUT as PILOT  # noqa: E402

OUT, SPEC = os.path.join(SENSOR_DIR, 'report__p5_wiener_diffusion.json'), 'docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md'
CLASSICAL = ('W', 'W_mix')
REGRESSORS = {d: tuple(k + c for k in E.KINDS[d] for c in ('', '+cm')) for d in N.DOMS}
CHANGED = 'mean_of_15_changed_sensors'
MEANS = {MEAN: tuple(f'device1_{q}' for q in SNRS), CHANGED: ('device2_30',) + N.CLOSED}
NEAR = ('P031', 'P083', 'P070', 'P054', 'P035')  # ruling 4: recorded within 10 minutes of a listed class
MARGIN, FEW_STATES, VERDICTS = 1.05, ('states_5_40', 'states_5_20'), ('better', 'worse', 'undecided')
CRPS = ('M5', 'M6')                              # the statements about the CRPS; the others are about the RMSE
OWN = 'own_field'                                # the opponent "a Gaussian error field around B_W's own estimate"
READ = ('D_WA was trained only on readings that hold every state at every pixel (sequential), as they are scored here; half of the training readings of D_W and '
        'D_WR hold one state per pixel (snapshot). On the development cubes, one run each, sequential readings alone made D_WA 3.2 % more accurate on HSI-Drive '
        '(RMSE ratio 0.968 [0.957, 0.980]) and 0.4 % on flowers (0.996 [0.990, 1.002]), and D_WR 1.3 % less accurate (1.013 [1.007, 1.018]). So D_WR kept its '
        'recipe, against the letter of ruling 14 and to the disadvantage of B_W (ruling 15). D_W, the regressor of the earlier spec, was not tried without snapshots.')
SAME_NOISE = ('The runs of a regressor differ in their initial weights and in the order of the cubes; noise, turns and drawn sensors are the same in all of them. The noise '
              'of B_W differs from run to run. The seed variance of the regressors may therefore be slightly too small, and the intervals against them slightly too '
              'narrow (ruling 14).')
LIMITS = dict(F=('Flowers: unseen classes, one cube each. The choice was made for cleanliness, but it was expected to help methods that carry over to unseen classes, '
                 'and D_W was known to do that less well (ruling 4). Five of the classes were recorded within 10 minutes of a listed class: without_the_five_classes.',
                 'D_WR was trained on the kinds of change that M3 tests (shifts, gains, fewer states, '
                 'blends, never device 2): it is one network for many sensors.'),
              V=('HSI-Drive: new patches of 12 recording runs that were compared before; 12 clusters. The numbers of the test runs follow directly on those of training or monitoring '
                 'runs with other scene codes, so it is not proven that they show other places.',))


def readings(doms):
    """What rulings 6, 9 and 10 fix or leave to the reading that is hardest on B_W, with the numbers of runs as they are."""
    df = {d: len(E.SEEDS[d]) - 1 for d in doms}; runs = ', '.join(f'{len(E.SEEDS[d])} on {SAID[d]}' for d in doms)
    if len(doms) == 1:
        first = (f'Runs per method: {runs}. The gate opened on this dataset only: the rows that need the other one (M6 among them) are left out, there is '
                 f"no headline, and a method's seed variance is that of its own runs ({df[doms[0]]} df).",)
    else:
        first = (f'Runs per method: {runs}. Seed variance: per method, pooled over the two datasets on device 1 and device 2 ({sum(df.values())} df); the '
                 f"interval with the dataset's own runs ({df['F']} and {df['V']} df) is given next to it (own runs), and a verdict that depends on the choice is "
                 f"marked (M4: its upper bound crosses {MARGIN}). M3a, M3b, M7, every changed sensor and D_WR exist for flowers only: there a method has the "
                 f"variance of its own runs ({df['F']} df).",)
    calls = ', '.join(f"{dict(square=8, mirror=2)[N.SYMMETRY[d]]} on {SAID[d]}" for d in doms) + ('; D_W, trained without turns, is not averaged on HSI-Drive, where that '
                                                                                            'made it worse: 1' if 'V' in doms else '')
    return first + (
        'Every regressor is an opponent twice: bare, and "with the additions B_W has" (+cm in the records). These are the average of its estimate over the '
        f'symmetries of the dataset (network calls: {calls}), a small network of its own for the mean spectrum of the cube, and factors per frequency bin '
        'and spectral direction for its correction to W. The factors are fitted on the clean monitoring cubes, read by the sensors it was trained for, and '
        'not again for a changed sensor.',
        'M4 and M5 are judged per dataset, M5 also per part: (a) against the Gaussian field around the estimate of B_W, (b) against the regressors.',
        'M5: device 1, mean of the four SNRs. "The best regressor" is every regressor: each must be beaten.',
        'M5: the K draws moved to the estimate are 1.6 % too narrow because their own mean is taken out of them; this is corrected (crps_draws). The '
        'Gaussians are clamped to the range like the draws, and centred on the clamped estimate.',
        'M5 (b) and M6 compare the CRPS of two methods, which contains the difference in accuracy; the RMSE ratio of the same pair (device 1, mean of the '
        'four SNRs) stands next to it; in M6 it is that of the same block means. Only M5 (a), at one estimate, is about the description of the error alone.',
        'M6: both block sizes on both datasets, mean of the four SNRs, against W, W_mix and every regressor with its Gaussian error field. The Gaussian '
        'field around the estimate of B_W is reported next to them (not_judged) and decides nothing.',
        'M7: 5 states at 40 dB and 5 states at 20 dB must each hold against every opponent.',
        'M6 and M7 hold only if all their comparisons do, so the p value of a statement is its largest one; Holm over these two, also if M6 is left out.',
        'A single changed sensor is judged by its own 95 % interval, not corrected for the number of sensors and opponents.',
        'Costs: network_calls are those of one estimate (B_W: 32 draws of 49 steps, because two of the 50 step sizes fall on the same trained level; a regressor with the '
        'additions: one per turn). seconds_per_cube are measured in batches on one GPU that nothing else used; those of B_W include W and the draws without a network, those of a regressor leave out '
        'W, which its data loader computes, and those of W_mix leave out its draws.',
        'The hardest opponent of a statement is the one whose interval reaches highest: it decides whether the statement holds. The size of a sentence that '
        'holds is taken from the opponent with the largest ratio, which may be another one; its "at least" is about the estimated ratios and is no bound.')


# ----------------------------------------------------------------------------- the statistics
class Scores:
    """v[cubes, dom, setting, method, metric] = {seed: [n] array}; files[cubes, dom]: the cubes, in that order. keep (a bool per flower cube) leaves
    cubes out."""

    def __init__(self, v, files):
        self.v, self.files, self.doms = v, files, tuple(d for d in N.DOMS if any(k[1] == d for k in files))

    def runs(self, cubes, dom, key, method, metric, over=None, keep=None):
        """The method's runs: per cube, the mean log score over the settings of `key`; over: relative to that other score of the same run."""
        at = MEANS.get(key, (key,)); out = []
        for seed in sorted(self.v[cubes, dom, at[0], method, metric]):
            log = lambda m: np.mean([np.log(self.v[cubes, dom, s, method, m][seed]) for s in at], axis=0)
            x = log(metric) - log(over) if over else log(metric); out.append(x[keep] if keep is not None and dom == 'F' else x)
        return out

    def spread(self, cubes, key, method, metric, over=None, keep=None):
        """(variance between the runs, df), pooled over the datasets that hold the method in this setting; None for a method without runs."""
        have = [d for d in self.doms if all((cubes, d, s, method, metric) in self.v for s in MEANS.get(key, (key,)))]
        groups = [self.runs(cubes, d, key, method, metric, over, keep) for d in have]
        return seed_variance(*groups) if any(len(g) > 1 for g in groups) else None

    def against(self, cubes, dom, key, opponent, metric='rmse_pct', other=None, keep=None):
        """B_W's `metric` over the opponent's `other` (default: the same score). opponent OWN: `other` is a score of the same B_W run, so the runs are
        paired and what they share cancels."""
        files, other = self.files[cubes, dom], other or metric
        if keep is not None and dom == 'F':
            files = [f for f, k in zip(files, keep) if k]
        if opponent == OWN:
            a, b = self.runs(cubes, dom, key, 'B_W', metric, other, keep), [np.zeros(len(files))]
            va, vb = self.spread(cubes, key, 'B_W', metric, other, keep), None
        else:
            a, b = self.runs(cubes, dom, key, 'B_W', metric, None, keep), self.runs(cubes, dom, key, opponent, other, None, keep)
            va, vb = self.spread(cubes, key, 'B_W', metric, None, keep), self.spread(cubes, key, opponent, other, None, keep)
        e = judged(contrast(a, b, files, var_a=va, var_b=vb))
        if any(s and s[1] != len(runs) - 1 for runs, s in ((a, va), (b, vb))):           # pooled: also with this dataset's runs alone
            o = judged(contrast(a, b, files))
            e.update(own_seeds={k: o[k] for k in ('lo', 'hi', 'ratio_lo', 'ratio_hi', 'se', 'df', 'p_better', 'verdict')},
                     depends_on_seed_variance=o['verdict'] != e['verdict'])
        return e

    def run_sd(self, cubes, dom, key):
        """{method: SD between its runs' mean log RMSEs, in %}, from the runs of this dataset alone."""
        return {m: 100.0 * float(np.sqrt(seed_variance(self.runs(cubes, dom, key, m, 'rmse_pct'))[0])) for m in ('B_W',) + REGRESSORS[dom]}

    # the three kinds of comparison
    def rmse(self, cubes, dom, key, opponents, keep=None):
        return {o: self.against(cubes, dom, key, o, keep=keep) for o in opponents}

    def draws(self, cubes, dom, key, keep=None):
        """M5: the draws moved to the estimate against Gaussian error fields around B_W's and around every regressor's estimate."""
        return {o: self.against(cubes, dom, key, o, 'crps_moved', 'crps_field', keep) for o in (OWN,) + REGRESSORS[dom]}

    def blocks(self, cubes, dom, key, n, keep=None):
        """M6: the draws' block means against the joint posteriors of W and W_mix and the Gaussian error fields."""
        q = f'crps_{n}x{n}'; other = lambda o: q if o in CLASSICAL else f'crps_field_{n}x{n}'
        return {o: self.against(cubes, dom, key, o, q, other(o), keep) for o in CLASSICAL + (OWN,) + REGRESSORS[dom]}


def judged(e):
    """A contrast with its verdict and the two-sided p value of "B_W is better" (1 if it is not)."""
    p = float(2.0 * stats.t.cdf(e['log'] / e['se'], e['df'])) if e['log'] < 0 and e['se'] > 0 else float(e['log'] >= 0)
    return dict(e, p_better=p, verdict=VERDICTS[0] if e['hi'] < 0 else VERDICTS[1] if e['lo'] > 0 else VERDICTS[2])


def holm(p):
    """{name: Holm-adjusted p value}."""
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - i) * p[k])); out[k] = top
    return out


# ----------------------------------------------------------------------------- the records
def expected_names(cubes=E.TEST_CUBES, doms=tuple(N.DOMS)):
    return {E.record_name(c, d, s, g): (c, d, s, g) for c in cubes for d in doms for s in E.PRIMARY[d] + E.SECONDARY[d] for g in E.groups_of(d, s)}


def expected_metrics(setting, method):
    """The scores that a record must hold of a method."""
    blocks = [f'{n}x{n}' for n in E.BLOCKS]; m = ['rmse_pct'] + [f'rmse_{b}' for b in blocks]
    if method in ('B_W',) + CLASSICAL and not (method == 'W' and setting in N.PIXELS):
        m += ['crps', 'cov90'] + ([] if setting in E.SECONDARY['F'] else [f'crps_{b}' for b in blocks])
    if method not in CLASSICAL and setting in E.SCALED:
        m += ['crps_field', 'cov90_field'] + [f'crps_field_{b}' for b in blocks]
    return m + (['crps_moved'] if method == 'B_W' else [])


def collect(records, lists=None, doms=tuple(N.DOMS)):
    """Scores of [(file name without .json, record)] of the datasets doms. A ValueError for a record that is missing, unknown or there twice, for files,
    noise levels, responses, sampler settings, networks or versions of the code that do not agree, for a network of another run than the group's or one
    that stands for several, and for a score that is not one positive finite number per cube. lists: {(cubes, dom): relative paths} that the records must
    hold."""
    want, seen, bad = expected_names(doms=doms), {}, []
    for file, r in records:
        key = E.record_name(r['cubes'], r['dom'], r['setting']['name'], r['group'])
        if key in seen or r['name'] != key or file != key:
            bad.append(f'{file}: a second record, or a renamed copy, of {key}')
        seen[key] = r
    bad += [f'{n}: missing' for n in want if n not in seen] + [f'{n}: not part of section 4' for n in seen if n not in want]
    if bad:
        raise ValueError(f'{len(bad)} records do not fit: ' + '; '.join(sorted(bad)[:8]))
    v, files, same, owner = {}, {}, collections.defaultdict(dict), collections.defaultdict(set)

    def agree(name, value, *what):
        """Every record that shares `what` must hold the same value."""
        same[what].setdefault(json.dumps(value, sort_keys=True), name)
    for name, r in seen.items():
        c, d, s, g = want[name]; p, st = r['provenance'], r['setting']; n = len(files.setdefault((c, d), r['files']))
        agree(name, r['files'], 'files', c, d)
        agree(name, [st[k] for k in ('sigma', 'R_sha256', 'snr_db', 'mode', 'sensor_device', 'scenario_sha')], 'noise level, response and scenario',
              d, s)
        agree(name, [p[k] for k in ('spatial_prior_sha256', 'sensor_config_sha', 'rho_files_sha256', 'k_rho')], 'prior and rho cubes', d)
        agree(name, p['git_head'], 'commit'); agree(name, p['networks_sha256'], 'list of frozen networks', d)
        for path, sha in p['code_sha256'].items():                                       # a record names the files its process had imported by then
            agree(name, sha, 'version of', path)
        if n != r['n'] or len(set(r['files'])) != n or [r['K'], r['steps'], p['epoch_rule']] != [E.K, E.STEPS, 'select_epoch_clean']:
            raise ValueError(f"{name}: n {r['n']} for {n} files, a cube twice, or not K = {E.K}, {E.STEPS} steps and the epoch rule")
        kind, seed = (None, 0) if g == 'classical' else E.parse_group(g)
        nets = {k: p[k] for k in {None: ('mixture',), 'B_W': ('checkpoint', 'cube_mean')}.get(kind, ('checkpoint', 'checkpoint_cm', 'cube_mean'))}
        agree(name, {k: x['sha256'] for k, x in nets.items()}, 'networks', d, g)
        for k, x in nets.items():                # D_W and D_WA may share a cube-mean part, two runs of one method may not
            owner[(k, d, kind) if k == 'cube_mean' else k.split('_')[0], x['sha256']].add(f'{d} {g}')
            if k.startswith('checkpoint') and x['run'] != E.run_name(d, kind, seed):
                raise ValueError(f"{name}: {k} is of another run, {x['run']}, not {E.run_name(d, kind, seed)}")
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
    several = [f'{what}: {sorted(g)}' for (what, _), g in owner.items() if len(g) > 1]
    if several:
        raise ValueError(f'one file stands for several runs: {several[:3]}')
    wrong = [k for k, f in (lists or {}).items() if files[k] != list(f)]
    if wrong:
        raise ValueError(f'{wrong}: the records do not hold the listed cubes')
    return Scores(v, files)


# ----------------------------------------------------------------------------- the statements
SAID = {'F': 'flowers', 'V': 'HSI-Drive', 'states_5_40': '5 states at 40 dB', 'states_5_20': '5 states at 20 dB',
        OWN: "a Gaussian field around B_W's own estimate", **{f'{n}x{n}': f'{n} x {n} blocks' for n in E.BLOCKS}}
AT, CHANGE = 'device 1, mean of four SNRs', 'Flowers, changed sensor (mean over device 2 and 14 changed versions of device 1)'
CLASSICS = 'B_W is more accurate than both classical methods, W and W_mix'
ROWS = {                                         # {statement: (where, what)}
    'M1': (f'Flowers, {AT}', CLASSICS), 'M2': (f'HSI-Drive, {AT}', CLASSICS),
    'M3a': (CHANGE, 'B_W, trained once and for no sensor, is more accurate than W and W_mix'),
    'M3b': (CHANGE, 'B_W, trained once and for no sensor, is more accurate than every regressor, among them D_WR, one network trained for many sensors'),
    **{f'M4 {d}': (f'{x}, training sensor ({AT})', 'B_W is at most 5 % less accurate than every regressor') for d, x in (('F', 'Flowers'), ('V', SAID['V']))},
    **{f'M5{part} {d}': (f'{x}, uncertainty ({AT})', 'the draws of B_W ' + what)
       for d, x in (('F', 'Flowers'), ('V', SAID['V']))
       for part, what in (('a', 'describe its error better than a Gaussian field around the same estimate, scaled to that error'),
                          ('b', 'have a lower CRPS than every regressor with a Gaussian field around its estimate, scaled to its error'))},
    'M6': (f'Secondary, Holm-corrected; both datasets, uncertainty of 8 x 8 and 16 x 16 block means ({AT})', 'the draws of B_W have a lower CRPS than the '
           'posteriors of W and W_mix and than every regressor with a Gaussian field around its estimate, scaled to its error'),
    'M7': ('Secondary, Holm-corrected; flowers, 5 states at 40 dB and at 20 dB', 'B_W is more accurate than every opponent')}
HEAD = ('M1', 'M2', 'M3a', 'M3b', 'M4 F', 'M4 V')
BEST = 'Diffusion is the best choice for this sensor'
SENSOR = {'device2_30': 'device 2', **{f'blend_0{a}': f'blend with {a} % of device 2' for a in (25, 50, 75)}, **{f'shift_{n}': f'shift by {n} band{"s" * (n > 1)}' for n in (1, 2, 4)},
          'gain_02': 'state gains of SD 0.2', 'gain_05': 'state gains of SD 0.5', **{f'states_{n}_{q}': f'{n} states at {q} dB' for n in (15, 10, 5) for q in (40, 20)}}
SENSOR_CHANGE = ('On flowers, one diffusion prior is on average over 15 changed sensors the better choice, also against one regressor trained for many sensors (D_WR); '
                 'on the training sensor it is at most 5 % less accurate than every regressor, on both datasets')
OWN_RUNS = " (own runs: with the seed variance of the dataset's runs alone)"
RATIOS = (f' RMSE of B_W over that of the opponent whose 95 % interval reaches highest, interval in brackets{OWN_RUNS}, below 1 where B_W is more accurate; '
          'where another opponent has the larger ratio, it is given too.')
CHANGED_PART = ' Changed sensor, on flowers only: classical methods, {M3a}; regressors (among them D_WR, trained for many sensors), {M3b}.{apart}'
FIXED_PART = ' Training sensor, regressors: on flowers {M4 F}; on HSI-Drive {M4 V}.'
NUMBERS = {BEST: ' Training sensor, classical methods: on flowers {M1}; on HSI-Drive {M2}.' + FIXED_PART + CHANGED_PART,
           SENSOR_CHANGE: CHANGED_PART + FIXED_PART}


def judge(c):
    """{statement: dict(holds, ...)} from {statement: {opponent: comparison}}. fixed: B_W beats every regressor on the training sensor."""
    out = {k: dict(holds=all(e['verdict'] == 'better' for e in q.values())) for k, q in c.items()}; m4 = [k for k in c if k.startswith('M4')]
    out['fixed'] = dict(holds=all(out[k]['holds'] for k in m4), what='every comparison of M4 below 1')
    for k in m4:
        out[k] = dict(holds=all(e['ratio_hi'] < MARGIN for e in c[k].values()), margin=MARGIN)
    for k, p in holm({k: max(e['p_better'] for e in c[k].values()) if k in c else 1.0 for k in ('M6', 'M7')}).items():
        if k in c:
            out[k].update(p_holm=p, holds=out[k]['holds'] and p < 0.05)
    return out


def statements(S, cubes, keep=None):
    """{statement: dict(holds, depends_on_seed_variance, comparisons)} on one cube set, for the datasets it has. rmse_ratio, in a comparison of the CRPS of
    two methods: their RMSE ratio in the same settings, in M6 that of the block means."""
    c, aside, acc = {}, {}, {}; beside = lambda q, d: {k: dict(e, rmse_ratio=acc[d][k.split()[-1]]['ratio']) for k, e in q.items()}
    for d in S.doms:
        a, b = (S.rmse(cubes, d, MEAN, o, keep) for o in (CLASSICAL, REGRESSORS[d])); acc[d] = {**a, **b}; c[dict(F='M1', V='M2')[d]] = a
        c[f'M4 {d}'] = {o: dict(e, depends_on_seed_variance=below(e) != below(own(e))) if 'own_seeds' in e else e for o, e in b.items()}
        q = S.draws(cubes, d, MEAN, keep); c[f'M5a {d}'] = {OWN: q.pop(OWN)}; c[f'M5b {d}'] = beside(q, d)
    if 'F' in S.doms:
        c.update(M3a=S.rmse(cubes, 'F', CHANGED, CLASSICAL, keep), M3b=S.rmse(cubes, 'F', CHANGED, REGRESSORS['F'], keep),
                 M7={f'{s} {o}': e for s in FEW_STATES for o, e in S.rmse(cubes, 'F', s, CLASSICAL + REGRESSORS['F'], keep).items()})
    if len(S.doms) == len(N.DOMS):
        c['M6'] = {}
        for d in S.doms:
            q = {f'{d} {n}x{n} {o}': e for n in E.BLOCKS for o, e in S.blocks(cubes, d, MEAN, n, keep).items()}
            aside.update({k: q.pop(k) for k in list(q) if k.endswith(OWN)})
            c['M6'].update({k: dict(e, rmse_ratio=S.against(cubes, d, MEAN, k.split()[2], f'rmse_{k.split()[1]}', keep=keep)['ratio']) for k, e in q.items()})
    singly = {k: {s: S.rmse(cubes, 'F', s, c[k], keep) for s in MEANS[CHANGED]} for k in ('M3a', 'M3b') if k in c}
    here, other = judge(c), judge({k: {o: own(e) for o, e in q.items()} for k, q in c.items()})
    out = {k: dict(here[k], depends_on_seed_variance=here[k]['holds'] != other[k]['holds']) for k in (*ROWS, 'fixed') if k in here}
    for k, q in c.items():
        out[k].update({'p_holm_own_seeds': other[k]['p_holm']} if 'p_holm' in here[k] and out[k]['depends_on_seed_variance'] else {}, comparisons=q)
    for k, q in singly.items():
        out[k]['singly'] = {s: {v: [o for o, e in x.items() if e['verdict'] == v] for v in ('better', 'worse', 'undecided')} for s, x in q.items()}
    if aside:
        out['M6']['not_judged'] = aside
    return out


def text(holds, say=None, depends=()):
    """dict(headline, rows): what rulings 6, 9 and 10 allow to be written. holds: {statement or 'fixed': bool}; depends: the ones that the dataset's own
    seed variance would turn over; say: {statement: dict(size, accuracy, numbers, hardest, worse, holm: str; runs: [str])} (written). A statement
    that fails is 'not established'; all that may be added is that B_W is worse, where an interval says so."""
    if holds.get('fixed') and not all(v for k, v in holds.items() if k.startswith('M4')):
        raise ValueError('intervals below 1 against every regressor but not below 1.05')
    get = lambda k, what: (say or {}).get(k, {}).get(what, '')
    head = lambda h: None if not all(h.get(k) for k in HEAD) else BEST if h['fixed'] else SENSOR_CHANGE

    def row(k):
        where, what = ROWS[k]; two = k[:3] in ('M5b', 'M6')
        worse = 'The CRPS of B_W is higher than that of' if k[:2] in CRPS else 'B_W is less accurate than'
        runs = ([f"this would {'not ' if holds[k] else ''}hold{get(k, 'holm')}"] if k in depends else []) + list(get(k, 'runs'))
        return (f"{where}: {'' if holds[k] else 'not established that '}{what}{get(k, 'size') if holds[k] else ''}"
                + (f"; this includes the difference in accuracy{get(k, 'accuracy')}." if two else '.') + (f" {worse} {get(k, 'worse')}." if get(k, 'worse') else '')
                + (f" Undecided, because the interval holds 1, against: {get(k, 'undecided')}." if get(k, 'undecided') else '')
                + (f" {get(k, 'numbers')}." if get(k, 'numbers') else '') + get(k, 'apart')
                + (f" With the seed variance of the dataset's own runs: {'; '.join(runs)}." if runs else ''))
    main, other = head(holds), head({k: v != (k in depends) for k, v in holds.items()}); headline = None
    if main:
        headline = f'{main}.' + (RATIOS + NUMBERS[main].format(**{k: get(k, 'hardest') for k in HEAD}, apart=get('M3b', 'apart')) if say else '')
        if other != main:
            why = '; '.join([f"on {SAID[dict(M1='F', M2='V').get(k, k[-1])]} {x}" for k in HEAD if k in depends for x in get(k, 'runs')]
                            + list(get('fixed', 'runs') if 'fixed' in depends else ()))
            headline += (f" With the seed variance of each dataset's own runs {'the other' if other else 'no'} headline would be written"
                         + (f': {why}.' if why else '.'))
    return dict(headline=headline, rows={k: row(k) for k in ROWS if k in holds})


def said(key):
    """An opponent's key in words: 'F 8x8 D_W+cm' -> 'D_W with the additions B_W has, flowers, 8 x 8 blocks'."""
    *at, o = key.split()
    return ', '.join(SAID.get(k, k.replace('+cm', ' with the additions B_W has')) for k in (o, *at))


def show(e):
    return f"{e['ratio']:.3f} [{e['ratio_lo']:.3f}, {e['ratio_hi']:.3f}]"


def own(e):
    """The comparison with the seed variance of the dataset's own runs."""
    return {**e, **e.get('own_seeds', {})}


def below(e):
    return e['ratio_hi'] < MARGIN


def turned(k, e):
    """What the dataset's own runs would make of a comparison of statement k, if that is something else. M4 asks for the margin, and for 'worse'."""
    o, m4 = own(e), k.startswith('M4')
    if m4 and below(e) != below(o):
        return f"upper bound {'' if below(o) else 'not '}below {MARGIN}"
    return o['verdict'] if o['verdict'] != e['verdict'] and (not m4 or 'worse' in (e['verdict'], o['verdict'])) else ''


def both(e):
    """Ratio and interval, and next to them the interval with the dataset's own runs."""
    return show(e) + (f" (own runs [{own(e)['ratio_lo']:.3f}, {own(e)['ratio_hi']:.3f}])" if 'own_seeds' in e else '')


def listed(q):
    """All opponents of a statement, those of one dataset, block size or setting together."""
    at = {}
    for k, e in q.items():
        *where, o = k.split(); rmse = f", RMSE ratio {e['rmse_ratio']:.3f}" if 'rmse_ratio' in e else ''
        at.setdefault(', '.join(SAID[w] for w in where), []).append(f'{said(o)}: {both(e)}{rmse}')
    return '; '.join((f'({w}) ' if w else '') + '; '.join(x) for w, x in at.items())


def size(k, q, o):
    """How much lower the score is, by the opponent o with the largest ratio."""
    r, what = 100.0 * (q[o]['ratio'] - 1.0), 'the CRPS' if k[:2] in CRPS else 'its RMSE'
    x = f"{abs(r):.{1 if abs(r) >= 1 else 2}f} % {'lower' if r < 0 else 'higher'}"
    if len(q) == 1:
        return f'; on average {what} is {x}'
    if q[o]['verdict'] == 'undecided':           # M4 may hold without a win: then the size may not sound like one
        return f"; the largest estimated ratio is {q[o]['ratio']:.3f}, against {said(o)}, where it is undecided which of the two is more accurate"
    return (f"; on average {what} is at {'least' if r < 0 else 'most'} {x} ({'smallest gain' if r < 0 else 'largest loss'} against {said(o)})"
            + (', but not every interval lies below 1' if r < 0 and any(e['verdict'] != 'better' for e in q.values()) else ''))


def apart(singly):
    """What the mean over the changed sensors hides: on how many of them B_W wins and loses, each sensor taken singly."""
    win, lose = ([s for s, x in singly.items() if t(x)] for t in (lambda x: not x['worse'] and not x['undecided'], lambda x: x['worse']))
    return (f' Each of the {len(singly)} sensors taken singly: B_W is more accurate than every one of these opponents on {len(win)}, less accurate than at least one on {len(lose)}'
            + (f" ({', '.join(SENSOR[s] for s in lose)})" if lose else '') + ' (single 95 % intervals, not corrected for their number).')


def beside(st, old, near=None):
    """What the report says next to its rows: the statements that come out differently on the old cubes, and M1, M3a and M3b without the five classes."""
    of = lambda x, k: max(x[k]['comparisons'].items(), key=lambda i: i[1]['ratio_hi']); rows = [k for k in ROWS if k in st]
    say = lambda x, k: f"{k} {'holds' if x[k]['holds'] else 'does not hold'}, hardest opponent {said(of(x, k)[0])}: {show(of(x, k)[1])}"
    other = [k for k in rows if st[k]['holds'] != old[k]['holds']]
    out = ['The old cubes, compared since Phase 3, decide nothing. ' + (f"There the outcome of {len(other)} of {len(rows)} statements would be another one: {'; '.join(say(old, k) for k in other)}."
                                                                        if other else f'There all {len(rows)} statements come out the same.')]
    return out + ([f"Without the five classes recorded within 10 minutes of a listed class: {'; '.join(say(near, k) for k in near)}."] if near else [])


def written(st):
    """text() of a set of statements, with the ratios B_W / opponent."""
    say = {}
    for k, s in st.items():
        q = s.get('comparisons')
        if q:
            top, hard = (max(q, key=lambda o: q[o][x]) for x in ('ratio', 'ratio_hi')); rmse, new = q[top].get('rmse_ratio'), {o: turned(k, e) for o, e in q.items()}
            of = ' of the block means' if k == 'M6' else ''
            note = OWN_RUNS if any('own_seeds' in e for e in q.values()) else ''
            say[k] = dict(size=size(k, q, top), accuracy=f' (RMSE ratio{of} {rmse:.3f} against {said(top)})' if rmse else '',
                          numbers=f"{'CRPS' if k[:2] in CRPS else 'RMSE'} ratio B_W / opponent, 95 % interval in brackets{note}: {listed(q)}"
                          + (f"; Holm p {s['p_holm']:.2g}" if 'p_holm' in s else '') + (f"; not judged: {listed(s['not_judged'])}" if 'not_judged' in s else ''),
                          hardest=f'{both(q[hard])} against {said(hard)}' + (f', largest ratio {both(q[top])} against {said(top)}' if top != hard else ''),
                          worse=', '.join(f'{said(o)} ({show(e)})' for o, e in q.items() if e['verdict'] == 'worse'),
                          undecided=', '.join(f'{said(o)} ({show(e)})' for o, e in q.items() if e['verdict'] == 'undecided'),
                          apart=apart(s['singly']) if 'singly' in s else '',
                          holm=f" (Holm p {s['p_holm_own_seeds']:.2g})" if 'p_holm_own_seeds' in s else '',
                          runs=[f'against {said(o)}: {x}' for o, x in new.items() if x])
    say['fixed'] = dict(runs=[f"on {SAID[k[-1]]} against {said(o)}: {own(e)['verdict']}" for k in st if k.startswith('M4')
                              for o, e in st[k]['comparisons'].items() if (e['verdict'] == 'better') != (own(e)['verdict'] == 'better')])
    return text({k: s['holds'] for k, s in st.items()}, say, {k for k, s in st.items() if s['depends_on_seed_variance']})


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
    fresh = statements(S, 'fresh')
    res = dict(datasets=S.doms, seeds={d: E.SEEDS[d] for d in S.doms}, statements=fresh, text=written(fresh), statements_old_cubes=statements(S, 'old'),
               old_cubes_note='compared since Phase 3; they decide nothing', run_sd_note="between the runs' mean log RMSEs, in %, per dataset", run_sd={},
               comparisons={}, wins_and_losses={}, uncertainty={}, table=table(S, records))
    if 'F' in S.doms:
        keep = np.array([not any(f'/{c}/' in f for c in NEAR) for f in S.files['fresh', 'F']]); without = statements(S, 'fresh', keep)
        res['without_the_five_classes'] = dict(classes=NEAR, n=int(keep.sum()), statements={k: without[k] for k in ('M1', 'M3a', 'M3b')})
    res['text']['beside'] = beside(fresh, res['statements_old_cubes'], res.get('without_the_five_classes', {}).get('statements'))
    for c in E.TEST_CUBES:
        for d in S.doms:
            for s in E.PRIMARY[d] + E.SECONDARY[d] + ((MEAN, CHANGED) if d == 'F' else (MEAN,)):
                k = f'{c} {d} {s}'; q = res['comparisons'][k] = S.rmse(c, d, s, ('W',) if s in E.SECONDARY[d] else CLASSICAL + REGRESSORS[d])
                res['wins_and_losses'][k] = {v: [f'{said(o)} {show(e)}' + (f" (with the dataset's own runs {turned('', e)}, {show(own(e))})" if turned('', e) else '')
                                                    for o, e in q.items() if e['verdict'] == v] for v in VERDICTS}
                if s not in E.SECONDARY[d]:
                    res['run_sd'][k] = S.run_sd(c, d, s)
            for s in E.SCALED + (MEAN,):
                res['uncertainty'][f'{c} {d} {s}'] = dict(M5=S.draws(c, d, s), M6={f'{n}x{n}': S.blocks(c, d, s, n) for n in E.BLOCKS},
                                                          crps_of_the_draws_as_they_are={o: S.against(c, d, s, o, 'crps') for o in CLASSICAL})
    return res


def check_code(commit, code, repo=REPO):
    """The code of the records, {path: sha256}, must be that of the commit they state: an export can have been changed after it was made."""
    git = lambda *a: subprocess.run(['git', '-C', repo, *a], capture_output=True)
    if not re.fullmatch('[0-9a-f]{7,40}', commit or '') or git('cat-file', '-e', commit + '^{commit}').returncode:
        raise ValueError(f'the records state the commit {commit}, which {repo} does not know: the report is made in a checkout that holds it')
    got = {f: git('show', f'{commit}:{f}') for f in code}
    other = [f for f, r in got.items() if r.returncode or hashlib.sha256(r.stdout).hexdigest() != code[f]]
    if other:
        raise ValueError(f'the records were made by other code than that of the commit {commit} that they state: {sorted(other)}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval')); ap.add_argument('--out', default=OUT)
    ap.add_argument('--pilot', default=PILOT); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')
    E.check_tree()
    with open(a.pilot) as f:
        gate = json.load(f)['gate']
    doms, named = tuple(d for d in N.DOMS if d in gate), []
    if not doms:
        raise ValueError('the gate of the pilot opened on no dataset: there is no section 4 to report')
    for path in sorted(glob.glob(os.path.join(a.eval_dir, 'p5_*.json'))):
        with open(path) as f:
            named.append((os.path.basename(path)[:-len('.json')], json.load(f)))
    lists = {(c, d): [os.path.relpath(f, a.data_root) for f in E.test_files(c, d, a.data_root)] for c in E.TEST_CUBES for d in doms}
    S = collect(named, lists, doms); recs = [r for _, r in named]; prov = [r['provenance'] for r in recs]
    head, code = prov[0]['git_head'], {k: v for p in prov for k, v in p['code_sha256'].items()}; check_code(head, code)
    networks = {r['dom']: p['networks_sha256'] for r, p in zip(recs, prov)}
    if networks != {d: frozen_networks(d)[1] for d in doms}:
        raise ValueError('the records were made with another list of frozen networks than the one on disk')
    res = report(S, recs)
    runs = {f"{r['dom']} {r['group']}": {k: p[k] for k in ('checkpoint', 'checkpoint_cm', 'cube_mean', 'mixture') if k in p} for r, p in zip(recs, prov)}
    res.update(readings=readings(doms), limits=[t for d in doms for t in LIMITS[d]] + [READ, SAME_NOISE, 'White Gaussian noise of known level and a known response matrix.'],
               runs=runs, K=E.K, steps=E.STEPS, n_records=len(recs), record_git_head=head, record_code_sha256=code, networks_sha256=networks, spec=SPEC,
               gpus=sorted({p['gpu'] for p in prov if p.get('gpu')}), git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    print(res['text']['headline'] or 'No headline: every row stands for itself.')
    print('\n'.join(f'{k}: {t}' for k, t in res['text']['rows'].items()) + '\n' + '\n'.join(res['text']['beside']) + f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
