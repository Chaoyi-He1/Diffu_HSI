"""The report of Phase 6 (spec 2026-12-23 one-model-three-datasets, sections 6 and 7) from the records of p6_eval.py.

    python scripts/sensor/p6_report.py                                   # sensor/report__p6_one_model.json, written once; the text on stdout
    python scripts/sensor/p6_report.py --clean <dir> --out <file>        # the chain on monitoring cubes: records without a manifest, never a result

B and D are the diffusion prior B_W and the regressor D_WA; 1 the switch (the specialist of the dataset that the reading picks), S and P the two versions of
one model for three datasets. Everything is a mean over cubes of log RMSE ratios; the three datasets F (flowers), V (HSI-Drive) and O (the oral patches of
all three folds) count the same. Main statements: Q2 = B_S / D_S and Q1 = (B_S / B_1) / (D_S / D_1), Holm over these two.

Records that are missing, there twice, unknown or do not fit together are refused, and so are networks that are not the frozen ones and code that is not that
of the commit it states. The report holds no name of an oral file and no label of a person (leaks). Where the spec leaves a choice: READINGS.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, git_head  # noqa: E402
from model.residual_wrapper import build_residual_model  # noqa: E402
from scripts.paired_stats import cluster_se  # noqa: E402
from scripts.sensor import eval_wiener_diffusion as E  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import p6_eval as P6  # noqa: E402
from scripts.sensor.compare_oral_domain import run_variance, t_interval  # noqa: E402
from scripts.sensor.compare_wiener_diffusion import NEAR, check_code, holm, show  # noqa: E402

OUT = os.path.join(SENSOR_DIR, 'report__p6_one_model.json')
SPEC = 'docs/superpowers/specs/2026-12-23-one-model-three-datasets-design.md'
ROWS = ('F', 'V', 'O')                           # the datasets of the report; O: the 150 patches of O0, O1, O2, each under the networks of its fold
SAID = dict(F='flowers', V='HSI-Drive', O='oral', mean='mean of the three')
ON_MEAN = 'on the mean over the three datasets'
N_CUBES = dict(F=152, V=100, O0=50, O1=50, O2=50)                                         # spec, section 4
MEAN, MEAN3 = 'mean_of_4_snrs', 'mean_of_40_30_20'
KEYS = {MEAN: D6.JUDGED, MEAN3: tuple(s for s in D6.JUDGED if not s.endswith('_60')), **{s: (s,) for s in D6.SETTINGS}}
METRICS = ('rmse_pct', 'rmse31_pct')             # the first decides; a verdict that would differ on the second (the 31 bands) is marked
SPREAD = ('crps', 'cov90')                       # of every method but D
LEVEL, MARGIN, BAND = 0.05, 1.05, (0.97, 1.03)
KIND = dict(B='the diffusion model', D='the regressor')
Q = {name: [(1, 'B', v), (-1, 'D', v)] + ([(-1, 'B', '1'), (1, 'D', '1')] if name[1] == '1' else []) for v in 'SP' for name in (f'Q1-{v}', f'Q2-{v}')}
CONTRASTS = {**Q, **{f'{k}_{v} / switch': [(1, k, v), (-1, k, '1')] for v in 'SP' for k in 'BD'}, 'B_1 / D_1': [(1, 'B', '1'), (-1, 'D', '1')],
             **{f'{k}_P / {k}_S': [(1, k, 'P'), (-1, k, 'S')] for k in 'BD'}}
READINGS = (
    'Q1 and Q2 are judged by the p value of the mean over the datasets (Holm over the two: the smaller below 0.025, then the other below 0.05); "a dataset below / above 1" is its own '
    '95 % interval. One dataset below 1 and another above decides first ("depends on the dataset"); a dataset on the other side than a significant mean makes it "not established".',
    'The sentence "less than 3 %" stands for Q1 if its 95 % interval lies inside 0.97-1.03 and Q1 is not established in a direction; if it is, it is added behind that sentence.',
    '"Costs the regressor (the diffusion model) more" needs the interval of its own loss, D_S / D_1 (B_S / B_1), mean over the datasets, above 1.',
    'The sentences speak of the mean over the three datasets (ruling 6); the rows of the single datasets stand below them for every outcome. If a statement depends on the dataset, its mean is given in '
    'this file but not in the text.',
    'By x %: how much lower the RMSE of the winner is (1 - ratio, or 1 - 1 / ratio where the ratio is above 1).',
    'The switch and version S use the same pick. On flowers and HSI-Drive a cube is picked once per fold, with the mixture of that fold\'s oral patches; the switch is there the mean over the three '
    'picks. A cube with a wrong pick gets the mean over all runs of the specialist that was picked; S its own runs with that dataset\'s tables.',
    'Runs of version P on oral patches: the larger of two variances per run, that of its three runs on flowers and HSI-Drive and that of version S inside a fold on oral patches, over 3 runs.',
    'Three folds alone (oral and mean rows): one value per fold, the mean over the datasets of what the networks of that fold and its switch give, and a t interval of the three (2 df). In the mean row it '
    'leaves out what the folds share: the test cubes and the specialists of flowers and HSI-Drive.',
    'Coverage of the 95 % intervals, simulated with this code before the runs (20,000 experiments per case, scatter of Phase 5, no true difference): version S 94-96 % in every row, also if the joint runs err '
    'alike on all datasets and three times as much; version P 92-98 %, the lower end if the joint runs err three times as much. If the persons of a fold share an effect of 2 %, the oral row falls '
    'to 85-94 % and the mean to 89-93 %; the three folds alone then hold the truth in 95 % (oral) and 93-95 % (mean). Without such an effect they hold it in 95 % (oral) and 91-95 % (mean).',
    'Control (300 epochs over 100, seed 42 of both): one run each, so the interval counts the variance between the five specialists for both.',
    'Networks of another dataset: against all runs of the right specialist of the true dataset, at 30 dB.',
    'Version P is judged by its 95 % intervals with the same guard for datasets that disagree; its sentences are not corrected for their number, and neither are the rows of single datasets.',
    'All runs of the regressor see the same noise and turns, those of the diffusion model do not, so the variance between the regressor\'s runs may be too small. If this hid as much variation as a run of '
    'the diffusion model shows in all, the intervals of Q1 and Q2 would be wider by about 0.01 percentage points (0.04 with twice as much).',
    'Rulings 8 and 9 (which step of an oral cube-mean part is kept; how the cubes count in the factors of the oral worlds) hold for both methods, but were made knowing that on monitoring patches, with '
    'untrained image networks, they help the diffusion model more: together by about 0.4 % on the oral row of Q2 and 0.1 to 0.15 % on its mean.',
    'Storage counts the weights of the networks; the tables of a dataset (field, mixture, factors) come on top and are the same for the switch and version S.')


# ----------------------------------------------------------------------------- the statistics
# Per run r and cube i: x_ri, the log RMSE, averaged over the SNRs. Every side of a comparison is held as [fold, run, cube]; on flowers and HSI-Drive the
# networks of all folds score the same cubes, on oral patches every fold its own 50.
#
# Estimates. Flowers, HSI-Drive: the mean over the cubes of (mean over the runs of one side - mean over those of the other). Oral: each patch inside its fold, then the
# mean over all 150. Mean: (F + V + O) / 3.
# Cubes. CR1 over the clusters (class, recording run, person) of the per-cube differences, G - 1 df; in the mean each dataset's variance / 9, because the datasets
# are independent and weigh 1/3 each.
# Specialists. Flowers, HSI-Drive: 5 independent runs, their mean has s^2 / 5, 4 df. Oral: the 150 patches are three blocks of 50 with weight 1/3, and in fold f
# stands the mean of that fold's own 2 runs, with variance s^2 / 2; together 3 (1/3)^2 s^2 / 2 = s^2 / 6 (six independent runs, 1/6 each). s^2 can only be
# taken inside a fold, because different folds score different persons: pooled over the folds, 3 (2 - 1) = 3 df. In the mean: each / 9.
# Joint runs, version S. One dataset: flowers, HSI-Drive: 6 runs on the same cubes, s^2 / 6, 5 df; oral: as the specialists, s^2 / 6, 3 df. Mean over the datasets:
# one run is scored on all three and errs on all three together, so the three variances may not be added. The estimate is the mean over the 6 runs of
# q_r = (F_r + V_r + O_r) / 3 (each oral fold weighs 1/3, each of its runs half of that: 1/6, as on the other two); centred inside the fold, var(q) / 6, 3 df.
# (The mean deviation from the runs that score the same cubes, as the spec says it, differs from q_r by a constant of the fold.)
# Joint runs, version P. One run per fold. Flowers, HSI-Drive: s^2 / 3, 2 df. Mean: q_r cannot be centred on oral patches, so it is taken from flowers and
# HSI-Drive alone, var((F_r + V_r) / 2) / 3, 2 df. Oral row: the larger variance per run of this one and of version S's inside a fold, over the 3 runs.
# df: Welch-Satterthwaite (t_interval).
def cube_term(d, clusters):
    """(variance of mean(d), df) with paired_stats' CR1 over the clusters that the list states."""
    se, G = cluster_se(d, [f'{i}/x_0' for i in np.unique(clusters, return_inverse=True)[1]])      # cluster_se takes file names: class / image_patch
    if G < 2:
        raise ValueError('the cubes of a dataset come from one cluster')
    return se ** 2, G - 1


def across(m):
    """(s^2, df) of runs that score the same cubes."""
    m = np.ravel(m)
    return float(m.var(ddof=1)), m.size - 1


def run_terms(version, x, like=None):
    """{row: [(variance that the runs of one side add to the estimate of the row, df)]}. x: {dataset: [fold, run, cube]}; like: version S of the same
    method, for the oral row of version P."""
    m = {d: a.mean(2) for d, a in x.items()}; over = lambda v, n: [(v[0] / n, v[1])]
    if version == '1':                           # the copies per fold hold the same 5 runs on flowers and HSI-Drive
        out = {**{d: over(across(m[d].mean(0)), m[d].shape[1]) for d in 'FV'}, 'O': over(run_variance(m['O']), m['O'].size)}
        return dict(out, mean=[(v / 9.0, df) for d in ROWS for v, df in out[d]])
    if version == 'S':
        return {**{d: over(across(m[d]), m[d].size) for d in 'FV'}, 'O': over(run_variance(m['O']), m['O'].size),
                'mean': over(run_variance(sum(m.values()) / 3.0), m['O'].size)}
    shared, own = across((m['F'] + m['V']) / 2.0), run_variance(like['O'].mean(2)); n = m['F'].size
    return {**{d: over(across(m[d]), n) for d in 'FV'}, 'O': over(max(shared, own), n), 'mean': over(shared, n)}


def interval(r, cubes, runs):
    """compare_oral_domain.t_interval with several cube terms, its two-sided p value and a verdict."""
    e = t_interval(r, 0.0, 2, cubes + runs); c = sum(v for v, _ in cubes)                 # its own cube term is 0 and does not count
    if not e['se'] > 0:
        raise ValueError('a comparison without any scatter')
    del e['n_clusters']; e.update(se_cube=float(np.sqrt(c)), se_run=float(np.sqrt(sum(v for v, _ in runs))), p=float(2.0 * stats.t.sf(abs(r) / e['se'], e['df'])))
    return dict(e, verdict='below' if e['hi'] < 0 else 'above' if e['lo'] > 0 else 'open')


def contrast(sides, clusters):
    """{row: interval} of sum(sign * side). sides: [(sign, version, x, like)] as in run_terms; clusters: {dataset: one key per cube}."""
    d = {r: sum(sign * x[r].mean(1) for sign, _, x, _ in sides) for r in ROWS}; per = dict(F=d['F'].mean(0), V=d['V'].mean(0), O=d['O'].ravel())
    cubes = {r: [cube_term(per[r], clusters[r])] for r in ROWS}; cubes['mean'] = [(v / 9.0, df) for r in ROWS for v, df in cubes[r]]
    runs = [run_terms(v, x, like) for _, v, x, like in sides]; est = {r: float(per[r].mean()) for r in ROWS}; est['mean'] = sum(est.values()) / 3.0
    out = {r: interval(est[r], cubes[r], [t for q in runs for t in q[r]]) for r in (*ROWS, 'mean')}
    for r, m in (('O', d['O'].mean(1)), ('mean', sum(d[q].mean(1) for q in ROWS) / 3.0)):
        e = t_interval(float(m.mean()), float(m.std(ddof=1) / np.sqrt(len(m))), len(m)); out[r]['folds'] = dict(ratios=np.exp(m).tolist(), ratio_lo=e['ratio_lo'], ratio_hi=e['ratio_hi'])
    return out


# ----------------------------------------------------------------------------- the records
def specialists(kind, name):
    return [g for g in D6.groups() if g[:3] == (kind, '1', name)]


def joint(kind, version, fold):
    return [g for g in D6.groups() if g[:3] == (kind, version, f'f{fold}')]


def crossed():
    """[(group, set)] of the addition: flower and HSI-Drive specialists on the other datasets, the oral ones on flowers and HSI-Drive."""
    return [(g, s) for g in D6.groups() if g.version == '1' and (g.where not in 'FV' or g.seed in D6.CROSS_SEEDS)
            for s in D6.SETS if s != g.where and (g.where in 'FV' or s in 'FV')]


def expected():
    """{record name: (set, setting, world, group)}; group: 'classical' or a D6.Group. The records of wrong picks come on top (needed). Written out here from the spec, not taken
    from p6_eval.wanted: a record that the scoring forgot must be missed."""
    out = [(s, q, w, 'classical') for s in D6.SETS for w in (s, *(f'P{f}' for f in P6.folds_of(s))) for q in D6.SETTINGS]
    out += [(s, q, s if s in D6.worlds_of(g) else D6.worlds_of(g)[0], g) for g in D6.groups() for s in D6.sets_of(g) for q in D6.SETTINGS]
    out += [(s, D6.CROSS, g.where, g) for g, s in crossed()]
    return {P6.record_name(s, q, w, g if g == 'classical' else D6.name_of(g)): (s, q, w, g) for s, q, w, g in out}


def classical_methods(name, world):
    """In a pooled world only W, the start of version P; W_mix3: over all three datasets, for flowers and HSI-Drive with the oral mixture of each fold."""
    return ('W',) if world != name else ('W', 'W_mix') + (tuple(f'W_mix3_f{f}' for f in D6.FOLDS) if name in 'FV' else ('W_mix3',))


def needed(picks):
    """{name of a *_picked record: (set, setting, world, group, cubes)}: where a reading picks another dataset than the true one, version S of that fold and
    the specialists of the picked dataset, with that dataset's statistics. A specialist serves the wrong picks of all folds."""
    cubes = collections.defaultdict(set)
    for (s, q, f), pick in picks.items():
        for i, p in enumerate(pick):
            if p != s:
                for g in [g for k in 'BD' for g in joint(k, 'S', f) + specialists(k, p)]:
                    cubes[s, q, p, g].add(i)
    return {P6.record_name(s, q, p, D6.name_of(g), True): (s, q, p, g, sorted(i)) for (s, q, p, g), i in cubes.items()}


def classical_row(name, world, method):
    """Its row in the table; W_P: W with the pooled field."""
    return 'W_P' if world != name else method.split('_f')[0]


class Scores:
    """v[set, setting, world, who, metric]: [n] array, who a D6.Group or a classical method; picked[...]: {cube: score} of the wrong picks; picks[set,
    setting, fold]: the dataset that the reading of every cube picks; files, clusters: per set."""

    def __init__(self, v, picked, picks, files, clusters):
        self.v, self.picked, self.picks, self.files = v, picked, picks, files
        self.clusters = dict(F=np.array(clusters['F']), V=np.array(clusters['V']), O=np.concatenate([clusters[f'O{f}'] for f in D6.FOLDS]))
        self.near = np.array([c not in NEAR for c in clusters['F']]); self.sides = {}     # near: flowers, not one of the five classes

    def wrong(self, s, q, f):
        """{picked dataset: cubes} of the wrong picks."""
        pick = self.picks[s, q, f]
        return {str(p): np.flatnonzero(pick == p) for p in np.unique(pick) if p != s}

    def mispicked(self, key, sets=D6.SETS):
        return any(self.wrong(s, q, f) for s, q, f in self.picks if q in KEYS[key] and s in sets)

    def runs(self, kind, version, s, q, f, metric, true):
        """[run, cube]: what the networks of one side give on a set, in fold f. true: every cube with the statistics of its true dataset."""
        t = (lambda a: a) if metric.startswith('cov') else np.log; gs = specialists(kind, s) if version == '1' else joint(kind, version, f); w = f'P{f}' if version == 'P' else s
        x = np.stack([t(self.v[s, q, w, g, metric]) for g in gs])
        for p, i in ({} if true or version == 'P' else self.wrong(s, q, f)).items():
            got = lambda g: t(np.array([self.picked[s, q, p, g, metric][j] for j in i]))
            x[:, i] = np.mean([got(g) for g in specialists(kind, p)], axis=0) if version == '1' else np.stack([got(g) for g in gs])
        return x

    def side(self, kind, version, key, metric='rmse_pct', true=False, near=True):
        """{dataset: [fold, run, cube]}, the mean over the settings of `key`. near=False: flowers without the five classes."""
        at = kind, version, key, metric, true
        if at not in self.sides:
            one = lambda s, f: np.mean([self.runs(kind, version, s, q, f, metric, true) for q in KEYS[key]], axis=0)
            self.sides[at] = {d: np.stack([one(d if d in 'FV' else f'O{f}', f) for f in D6.FOLDS]) for d in ROWS}
        x = self.sides[at]; return x if near else dict(x, F=x['F'][..., self.near])

    def compare(self, parts, key, metric='rmse_pct', true=False, near=True):
        sides = [(sign, v, self.side(k, v, key, metric, true, near), self.side(k, 'S', key, metric, true, near) if v == 'P' else None) for sign, k, v in parts]
        return contrast(sides, self.clusters if near else dict(self.clusters, F=self.clusters['F'][self.near]))


def collect(records, manifest=None, lists=None):
    """Scores of [(file name without .json, record)]. A ValueError for a record that is missing, unknown or there twice, for cubes, noise levels, versions of the
    code or lists of frozen networks that do not agree, for a network of another run than the group's or not the frozen one, for a pick that is not the
    dataset with the highest evidence, and for a score that is not one finite positive number per cube. manifest: (content, sha256) of the frozen networks;
    lists: {set: (relative paths, clusters)} that the records must hold."""
    want, seen, bad = expected(), {}, []; pick_names = {P6.picks_name(s, q): (s, q) for s in D6.SETS for q in D6.SETTINGS}
    for file, r in records:
        bad += [f'{file}: a second record, or a renamed copy, of {r["name"]}'] if r['name'] in seen or r['name'] != file else []; seen[r['name']] = r
    missing = [n for n in (*pick_names, *want) if n not in seen]
    if bad or missing:
        raise ValueError(f'{len(bad) + len(missing)} records do not fit: ' + '; '.join(sorted(bad + [f'{n}: missing' for n in missing])[:8]))
    same, files, clusters, picks = collections.defaultdict(dict), {}, {}, {}

    def agree(name, value, *what):
        """Every record that shares `what` must hold the same value."""
        same[what].setdefault(json.dumps(value, sort_keys=True), name)

    def common(name, r, s):
        p = r['provenance']; agree(name, p['git_head'], 'commit'); agree(name, p['networks_sha256'], 'list of frozen networks')
        agree(name, p['cubes'], 'kind of cubes (test or monitoring)'); agree(name, p['readings_sha256'], 'readings of', r['setting']['name'], p['files_sha256'])
        agree(name, [r['setting'][k] for k in ('sigma', 'R_sha256', 'snr_db', 'mode', 'sensor_device')], 'noise level and response', r['setting']['name'])      # over sets and worlds: one sensor
        for path, sha in p['code_sha256'].items():
            agree(name, sha, 'version of', path)
        if r['set'] != s or not r['n'] == len(r['files']) == len(r['clusters']) or p['files_sha256'] != E.list_sha(r['files']):
            raise ValueError(f"{name}: of set {r['set']}, n {r['n']}, {len(r['files'])} files, {len(r['clusters'])} clusters, or a wrong sha256 of the files")
    for name, (s, q) in pick_names.items():
        r = seen[name]; common(name, r, s); agree(name, [r['files'], r['clusters']], 'cubes', s); files[s], clusters[s] = r['files'], r['clusters']; n = r['n']
        if n == 0 or len(set(r['files'])) != n or set(r['pick']) != set(map(str, P6.folds_of(s))) or set(r['evidence']) != set(r['pick']) or r['setting']['name'] != q:
            raise ValueError(f'{name}: no cubes, a cube twice, another setting, or not the folds {P6.folds_of(s)}')
        for f in P6.folds_of(s):
            ev, pick = np.asarray(r['evidence'][str(f)], np.float64), r['pick'][str(f)]
            if ev.shape != (n, 3) or not np.all(np.isfinite(ev)) or [D6.members(f)[j] for j in ev.argmax(1)] != list(pick):
                raise ValueError(f'{name}: fold {f}: the pick is not the dataset with the highest evidence')
            picks[s, q, f] = np.array(pick)
    extra = needed(picks); missing = [f'{n}: missing (a wrong pick)' for n in extra if n not in seen] + [f'{n}: not part of Phase 6' for n in seen if n not in {*pick_names, *want, *extra}]
    if missing:
        raise ValueError(f'{len(missing)} records do not fit: ' + '; '.join(sorted(missing)[:8]))
    v, picked, owner = {}, {}, collections.defaultdict(set)
    for name, (s, q, w, g, *cubes) in {**want, **extra}.items():
        r = seen[name]; p, st = r['provenance'], r['setting']; label = g if g == 'classical' else D6.name_of(g); common(name, r, s); at = cubes[0] if cubes else range(len(files[s])); n = len(at)
        if [r['world'], r['group'], st['name'], r['K'], r['steps']] != [w, label, q, E.K, E.STEPS]:
            raise ValueError(f"{name}: holds {[r['world'], r['group'], st['name']]}, K {r['K']}, {r['steps']} steps")
        if r['files'] != [files[s][i] for i in at] or r['clusters'] != [clusters[s][i] for i in at]:
            raise ValueError(f'{name}: other cubes, or other clusters, than ' + ('the wrong picks' if cubes else f'the other records of {s}'))
        agree(name, [p[k] for k in ('spatial_prior_sha256', 'sensor_config_sha')], 'prior and config', w)
        if g == 'classical':
            methods = dict.fromkeys(classical_methods(s, w), METRICS + SPREAD)
        else:
            methods = {g.kind: METRICS + (SPREAD if g.kind == 'B' else ())}; ck, part = p['checkpoint'], p['cube_mean']; agree(name, p['factor_files_sha256'], 'factor cubes', w)
            owner['checkpoint', ck['sha256']].add(label); owner['cube-mean part', part['sha256']].add((g.kind, w, D6.part_seed(g, w)))
            agree(name, [ck['epoch'], ck['sha256']], 'network', label); agree(name, part['sha256'], 'cube-mean part', g.kind, w, D6.part_seed(g, w))
            if ck['run'] != D6.run_name(g):
                raise ValueError(f"{name}: the network is of the run {ck['run']}, not {D6.run_name(g)}")
            if manifest is not None:
                fixed = manifest[0]['groups'][label]; have = [ck['run'], ck['epoch'], ck['sha256'], part['sha256']]
                fixed = [fixed['checkpoint'][k] for k in ('run', 'epoch', 'sha256')] + [fixed['parts'][w]['sha256']]
                if have != fixed:
                    raise ValueError(f'{name}: {have} is not what was frozen: {fixed}')
        if set(r['per_cube']) != set(methods):
            raise ValueError(f"{name}: methods {sorted(r['per_cube'])}, expected {sorted(methods)}")
        for m, metrics in methods.items():
            for k in metrics:
                x = np.asarray(r['per_cube'][m].get(k, []), np.float64)
                if x.shape != (n,) or not np.all(np.isfinite(x)) or (np.any(x < 0) or np.any(x > 1) if k.startswith('cov') else np.any(x <= 0)):
                    raise ValueError(f'{name}: {m} {k} is not one finite positive number per cube')
                if cubes:
                    picked[s, q, w, g, k] = dict(zip(at, x))
                else:
                    v[s, q, w, m if g == 'classical' else g, k] = x
    split = [f'{what}: {list(x.values())[:2]}' for what, x in same.items() if len(x) > 1]
    if split:
        raise ValueError('records that must agree do not: ' + '; '.join(split[:6]))
    several = [f'{what}: {sorted(g)}' for (what, _), g in owner.items() if len(g) > 1]
    if several:
        raise ValueError(f'one file stands for several runs: {several[:3]}')
    if manifest is not None and [*same['list of frozen networks',], *same['kind of cubes (test or monitoring)',]] != [json.dumps(manifest[1]), json.dumps('test')]:
        raise ValueError('the records were made with another list of frozen networks than the one on disk, or on monitoring cubes')
    oral = [set(clusters[f'O{f}']) for f in D6.FOLDS]
    if len(set().union(*oral)) != sum(map(len, oral)) and '"clean"' not in same['kind of cubes (test or monitoring)',]:       # monitoring persons do return (test of the chain)
        raise ValueError('a person is a test person in two folds: the oral clusters would not be independent')
    if len({len(files[f'O{f}']) for f in D6.FOLDS}) != 1:
        raise ValueError('the oral folds hold different numbers of patches: the variance of their runs (s^2 / 6) asks for equal ones')
    for s, (f, c) in (lists or {}).items():
        if files[s] != list(f) or clusters[s] != list(c) or len(f) != N_CUBES[s]:
            raise ValueError(f'{s}: the records do not hold the {N_CUBES[s]} listed cubes and their clusters')
    return Scores(v, picked, picks, files, clusters)


# ----------------------------------------------------------------------------- the main statements
def within(e):
    return BAND[0] < e['ratio_lo'] and e['ratio_hi'] < BAND[1]


def outcome(rows, sure, small):
    """What the table of section 6 says: 'depends', 'below', 'above', 'small' or 'open'. sure: the mean differs from 1 by the test that applies; small: the sentence
    "less than 3 %" may be written (Q1 of version S: with version P it would speak of the datasets alone)."""
    signs = {rows[d]['verdict'] for d in ROWS}; e = rows['mean']; way = 'below' if e['log'] < 0 else 'above'
    if {'below', 'above'} <= signs:
        return 'depends'
    if sure and not signs & ({'below', 'above'} - {way}):
        return way
    return 'small' if small and within(e) else 'open'


def by(e):
    """How much lower the RMSE of the winner is, in %."""
    return 100.0 * (1.0 - np.exp(-abs(e['log'])))


def sentence(q, how, rows, costs=False):
    """The fixed sentence of a main statement. costs: the interval of the loser's own loss by joint training lies above 1."""
    e, who = rows['mean'], {'below': ('diffusion model', 'regressor'), 'above': ('regressor', 'diffusion model')}.get(how); each = '; '.join(f'{SAID[d]} {show(rows[d])}' for d in ROWS)
    small = f'having several datasets changes the balance between the methods by less than 3 % {ON_MEAN}'
    if how == 'depends':
        return f'depends on the dataset: {each}'
    if how == 'small':
        return f'{small}: {show(e)}'
    if how == 'open':
        against = [SAID[d] for d in ROWS if rows[d]['verdict'] not in ('open', 'below' if e['log'] < 0 else 'above')]
        return f'not established {ON_MEAN}: {show(e)}' + (f"; the interval of {' and '.join(against)} lies on the other side of 1" if against else '')
    text = (f'the single {who[0]} is the more accurate one' if q == 'Q2' else f'having several datasets favours the {who[0]}') + f' {ON_MEAN}, by {by(e):.1f} %'
    text += (', and on each of them alone' if all(rows[d]['verdict'] == how for d in ROWS) else '') + (f'; it costs the {who[1]} more' if costs else '')
    return text + f': {show(e)}' + (f'; {small}' if q == 'Q1' and within(e) else '')


def judge(c, version='S'):
    """{'Q1', 'Q2': dict(outcome, p, p_holm, sentence)} of the comparisons c of one version. S: Holm over the two; P: each by its own 95 % interval."""
    rows = {q: c[f'{q}-{version}'] for q in ('Q1', 'Q2')}; p = {q: r['mean']['p'] for q, r in rows.items()}; adj = holm(p) if version == 'S' else p; out = {}
    for q, r in rows.items():
        how = outcome(r, adj[q] < LEVEL, q == 'Q1' and version == 'S'); loser = dict(below='D', above='B').get(how)
        costs = q == 'Q1' and loser is not None and c[f'{loser}_{version} / switch']['mean']['verdict'] == 'above'
        out[q] = dict(outcome=how, p=p[q], **(dict(p_holm=adj[q]) if version == 'S' else {}), costs_the_loser_more=costs, sentence=sentence(q, how, r, costs))
    return out


def together(j, c):
    """The sentence for 'Q2 holds and Q1 does not'. It speaks of the lead with separate models only as far as B_1 / D_1 shows one."""
    how, lead = j['Q2']['outcome'], c['B_1 / D_1']['mean']
    if how not in ('below', 'above') or j['Q1']['outcome'] not in ('open', 'small'):
        return None
    who, other = ('diffusion model', 'regressor')[::1 if how == 'below' else -1]
    then = {how: ', by about the lead it also has with separate models', 'open': '; whether it also has this lead with separate models, or owes it to the joint training, is not established'}.get(
        lead['verdict'], f'; with separate models it is the {other}')
    return f'the single {who} is the more accurate one {ON_MEAN}{then} (B_1 / D_1: {show(lead)}); no effect of the number of datasets was established {ON_MEAN}'


def version_p(p, s, c):
    """The fixed sentences of version P: p, s = judge() of the two versions, c the comparisons."""
    out = []
    for q in ('Q1', 'Q2'):
        how, e = p[q]['outcome'], c[f'{q}-P']['mean']; who = f"with one network and one set of statistics {KIND['B' if how == 'below' else 'D']}"
        said = p[q]['sentence'] if how not in ('below', 'above') else f'{who} loses less {ON_MEAN}; this is the cost of both together: {show(e)}' if q == 'Q1' else (
            f"{who} is more accurate {ON_MEAN}, by {by(e):.1f} %: {show(e)}; with separate models B_1 / D_1 is {show(c['B_1 / D_1']['mean'])}")
        out.append(f'{q}-P: {said}')
    if p['Q1']['outcome'] in ('below', 'above') and s['Q1']['outcome'] != p['Q1']['outcome']:
        out.append('nobody has to accept the handicap of version P, because the reading tells the dataset; without it '
                   + (f'no difference was established {ON_MEAN}' if s['Q1']['outcome'] in ('open', 'small') else f"(version S): {s['Q1']['sentence']}"))
    return out


def q3(e):
    """J / 1 of one method, version and dataset."""
    kept, worse = e['ratio_hi'] < MARGIN, e['verdict'] == 'above'
    if e['ratio_lo'] > MARGIN:
        return 'worse than the switch, by more than 5 %'
    text = 'at most 5 % worse than the switch' if kept else 'not established that it is at most 5 % worse than the switch'
    return ('worse, but ' if kept else 'worse; ') + text if worse else text + (' (its interval lies below 1)' if e['verdict'] == 'below' else '')


# ----------------------------------------------------------------------------- the other parts of the report
def comparisons(S, key, near=True):
    """{comparison: {row: interval}}; next to a verdict that would differ: on the 31 bands always, with the true dataset where a wrong pick changes the row."""
    out = {}
    for name, parts in CONTRASTS.items():
        a, b = (S.compare(parts, key, m, near=near) for m in METRICS); t = S.compare(parts, key, true=True, near=near) if S.mispicked(key) else None
        slim = lambda e: {k: e[k] for k in ('ratio', 'ratio_lo', 'ratio_hi', 'p', 'verdict')}; says = lambda e: q3(e) if '/ switch' in name else e['verdict']
        for r, e in a.items():
            e.update(on_31_bands=slim(b[r]), differs_on_31_bands=says(b[r]) != says(e), **(dict(true_dataset=slim(t[r])) if t and t[r]['log'] != e['log'] else {}))
        out[name] = a
    return out


def main_statements(S, c):
    """The two judged statements, what the 31 bands and the true dataset would make of them, and the sentences that go with them."""
    j = judge(c); other = dict(on_31_bands=judge({n: S.compare(q, MEAN, METRICS[1]) for n, q in CONTRASTS.items()}))
    if S.mispicked(MEAN):
        other['with_the_true_dataset'] = judge({n: S.compare(q, MEAN, true=True) for n, q in CONTRASTS.items()})
    for q in j:
        for k, o in other.items():
            j[q][k] = dict(differs=o[q]['outcome'] != j[q]['outcome'], **o[q])
    p = judge(c, 'P')
    return dict(S=j, Q2_without_Q1=together(j, c), P=p, P_sentences=version_p(p, j, c), Q3={n: {r: q3(e) for r, e in c[n].items()} for n in c if n.endswith('/ switch')})


def picks(S, probe=()):
    """{dataset: {setting: right picks, cubes}}; flowers and HSI-Drive per fold, oral patches each under its own fold; probe: the two persons on whose patches
    the rule was found (spec, section 8), left out in 'O without the persons of the probe'."""
    count = lambda ok: dict(right=int(np.sum(ok)), n=int(len(ok)), share=float(np.mean(ok))); out = {d: {} for d in ROWS}; far = ~np.isin(S.clusters['O'], list(probe)); rest = {}
    for q in D6.SETTINGS:
        for d in 'FV':
            out[d][q] = {f'fold {f}': count(S.picks[d, q, f] == d) for f in D6.FOLDS}
        ok = np.concatenate([S.picks[f'O{f}', q, f] == f'O{f}' for f in D6.FOLDS]); out['O'][q] = count(ok); rest[q] = count(ok[far])
    return dict(out, **{'O without the persons of the probe': rest})


def table(S, cost):
    """{setting or mean: {dataset: {method: geometric means of the RMSEs and the CRPS, mean coverage, calls and seconds per cube}}}"""
    mean = lambda k, x: np.mean(x) if k.startswith('cov') else np.exp(np.mean(np.log(x))); out = {}
    for key, settings in KEYS.items():
        for d in ROWS:
            sets = [d] if d in 'FV' else [f'O{f}' for f in D6.FOLDS]; rows = out.setdefault(key, {}).setdefault(d, {}); put = lambda who, k, x: rows.setdefault(who, {}).update({k: float(x)})
            for m in ('W', 'W_P', 'W_mix', 'W_mix3'):
                for k in METRICS + SPREAD:
                    put(m, k, mean(k, [x for (s, q, w, n, j), x in S.v.items() if s in sets and q in settings and j == k and isinstance(n, str) and classical_row(s, w, n) == m]))
            nets = [(f'{k}_1 (switch)', k, '1', False) for k in 'BD'] + [(f'{k}_{v}', k, v, False) for v in 'SP' for k in 'BD']
            if S.mispicked(key, sets):
                nets[2:2] = [(f'{k}_1 (true specialist)', k, '1', True) for k in 'BD']
            for who, k, version, true in nets:
                for q in METRICS + (SPREAD if k == 'B' else ()):
                    x = S.side(k, version, key, q, true)[d].mean(); put(who, q, x if q.startswith('cov') else np.exp(x))
            for k in 'BD' if d in 'FV' else '':
                g = D6.Group(k, 'L', d, 42)
                for q in METRICS + (SPREAD if k == 'B' else ()):
                    put(f'{k}_L (300 epochs)', q, mean(q, [S.v[d, s, d, g, q] for s in settings]))
            for who in rows:
                calls, sec = zip(*[cost[s, q, who.split()[0]] for s in sets for q in settings]); rows[who].update(network_calls=max(calls), seconds_per_cube=float(np.mean(sec)))
    return out


def costs(records):
    """{(set, setting, row of the table): (network calls, seconds) per cube}, the mean over the runs; the records of the wrong picks and of the addition aside."""
    want, x = expected(), collections.defaultdict(list)
    for name, r in records:
        s, q, w, g = want.get(name, (None,) * 4)
        for m in r['per_cube'] if g and (g == 'classical' or s in D6.sets_of(g)) else ():
            x[s, q, classical_row(s, w, m) if g == 'classical' else f'{g.kind}_{g.version}'].append((r['network_calls'][m], r['seconds_per_cube'][m]))
    return {k: (max(a for a, _ in v), float(np.mean([b for _, b in v]))) for k, v in x.items()}


def interval_rows(d, runs, clusters):
    """interval() of one dataset: d [n] per cube; runs: [(variance of the mean, df)]."""
    return interval(float(d.mean()), [cube_term(d, clusters)], runs)


def control(S):
    """The specialists with 300 epochs over those with 100 (seed 42 of both; no pick is involved), and the ratio of the two ratios. Both sides are one run,
    each with the variance between the five specialists: 2 s^2, 4 df (compare_spatial_baseline.contrast's rule for a single run)."""
    out, d, runs = {}, {}, {}
    log = lambda s, g: np.mean([np.log(S.v[s, q, s, g, 'rmse_pct']) for q in D6.JUDGED], axis=0)
    for s in 'FV':
        for k in 'BD':
            v, df = across([log(s, g).mean() for g in specialists(k, s)]); d[s, k] = log(s, D6.Group(k, 'L', s, 42)) - log(s, D6.Group(k, '1', s, 42)); runs[s, k] = [(2.0 * v, df)]
            out[f'{k}_L / {k}_1 {s}'] = interval_rows(d[s, k], runs[s, k], S.clusters[s])
        d[s, 'Q'], runs[s, 'Q'] = d[s, 'B'] - d[s, 'D'], runs[s, 'B'] + runs[s, 'D']; out[f'(B_L / B_1) / (D_L / D_1) {s}'] = interval_rows(d[s, 'Q'], runs[s, 'Q'], S.clusters[s])
    half = lambda t: [(v / 4.0, df) for v, df in t]
    for k, name in (('B', 'B_L / B_1'), ('D', 'D_L / D_1'), ('Q', '(B_L / B_1) / (D_L / D_1)')):
        out[f'{name} mean of F and V'] = interval(float((d['F', k].mean() + d['V', k].mean()) / 2.0), half([cube_term(d[s, k], S.clusters[s]) for s in 'FV']), half(runs['F', k] + runs['V', k]))
    return out


def addition(S):
    """Networks of one dataset on another, 30 dB, with their own statistics: {'a on b': {'B / right': ..., 'D / right': ..., 'B / D': ...}}. The runs of a flower or
    HSI-Drive specialist are 3, those of the oral ones 6 (two per fold), all on the same cubes; the right specialists as in run_terms."""
    out = {}
    for a, b in [(a, b) for a in ROWS for b in ROWS if a != b]:
        sets = [b] if b in 'FV' else [f'O{f}' for f in D6.FOLDS]; x, term, right = {}, {}, {}
        for k in 'BD':
            gs = [g for g in dict.fromkeys(g for g, _ in crossed()) if g.kind == k and g.where[0] == a]
            x[k] = np.stack([np.concatenate([np.log(S.v[s, D6.CROSS, g.where, g, 'rmse_pct']) for s in sets]) for g in gs]); v, df = across(x[k].mean(1)); term[k] = [(v / len(gs), df)]
            right[k] = S.side(k, '1', D6.CROSS, true=True)
        cube = {k: right[k][b].mean(1).mean(0) if b in 'FV' else right[k][b].mean(1).ravel() for k in 'BD'}
        out[f'{a} on {b}'] = {**{f'{k} / right': interval_rows(x[k].mean(0) - cube[k], term[k] + run_terms('1', right[k])[b], S.clusters[b]) for k in 'BD'},
                              'B / D': interval_rows(x['B'].mean(0) - x['D'].mean(0), term['B'] + term['D'], S.clusters[b])}
    return out


def storage(records):
    """{row of the table: weights of its networks}, counted from the files that the records name: the image network, and a cube-mean part per world."""
    full = lambda p: os.path.join(RESULTS_ROOT, p); by_name = dict(records); q = D6.SETTINGS[0]

    def image(g, s, w):
        ck = torch.load(full(by_name[P6.record_name(s, q, w, D6.name_of(g))]['provenance']['checkpoint']['path']), map_location='cpu', weights_only=False, mmap=True)['meta']
        with torch.device('meta'):
            return sum(p.numel() for p in build_residual_model(ck['mode'], int(ck['base_channels'])).parameters())

    def part(g, s, w):
        nets = torch.load(full(by_name[P6.record_name(s, q, w, D6.name_of(g))]['provenance']['cube_mean']['path']), map_location='cpu', weights_only=False)['nets']
        return sum(t.numel() for n in nets for t in n.values())
    out, sets = {}, D6.members(0)
    for k in 'BD':
        one, s, p = [specialists(k, d)[0] for d in sets], joint(k, 'S', 0)[0], joint(k, 'P', 0)[0]
        for who, nets, parts in ((f'{k}_1 (switch)', [(g, d, d) for g, d in zip(one, sets)], [(g, d, d) for g, d in zip(one, sets)]),
                                 (f'{k}_S', [(s, 'F', 'F')], [(s, d, d) for d in sets]), (f'{k}_P', [(p, 'F', 'P0')], [(p, 'F', 'P0')])):
            a, b = sum(image(*x) for x in nets), sum(part(*x) for x in parts); out[who] = dict(image_networks=a, cube_mean_parts=b, total=a + b)
    return out


# ----------------------------------------------------------------------------- the predictions of section 7
def predictions(c, st, pick, ctrl, add):
    """[(number, prediction, holds, the numbers it rests on)]. A prediction holds only if every number lies in its range."""
    inside = lambda e, lo, hi: lo <= e['ratio'] <= hi; out = []; put = lambda text, ok, numbers: out.append(dict(number=len(out) + 1, prediction=text, holds=bool(ok), numbers=numbers))
    shares = {f'{d} {q}': min(x['share'] for x in (e.values() if d in 'FV' else [e])) for d in ROWS for q, e in pick[d].items()}
    put('the reading chooses the right dataset for at least 99 % of the test cubes, per dataset and setting', min(shares.values()) >= 0.99,
        dict(lowest_share=min(shares.values()), **{'oral without the persons of the probe, lowest': min(e['share'] for e in pick['O without the persons of the probe'].values())}))
    q = {f'{k} {d}': c[f'{k}_S / switch'][d] for k in 'DB' for d in ROWS}
    put('D_S / D_1 and B_S / B_1 between 0.98 and 1.04 on flowers and HSI-Drive, between 0.95 and 1.03 on oral patches',
        all(inside(e, *((0.98, 1.04) if n[-1] in 'FV' else (0.95, 1.03))) for n, e in q.items()), {n: show(e) for n, e in q.items()})
    e, how = c['Q1-S']['mean'], st['S']['Q1']['outcome']; mean = lambda q, v: 'depends on the dataset' if st[v][q]['outcome'] == 'depends' else show(c[f'{q}-{v}']['mean'])
    put('Q1 not established or "less than 3 %", estimate between 0.985 and 1.015', how in ('open', 'small') and inside(e, 0.985, 1.015), dict(Q1=mean('Q1', 'S'), outcome=how, users_expectation_met=how == 'below'))
    r = c['Q2-S']
    put('Q2: estimate between 0.97 and 1.00; below 1 on flowers (0.95-0.99), not established on HSI-Drive',
        inside(r['mean'], 0.97, 1.0) and r['F']['verdict'] == 'below' and inside(r['F'], 0.95, 0.99) and r['V']['verdict'] == 'open', {SAID['mean']: mean('Q2', 'S'), **{SAID[d]: show(r[d]) for d in 'FV'}})
    q = {f'{k} {d}': c[f'{k}_P / {k}_S'][d] for k in 'BD' for d in ROWS}
    put('version P is worse than version S for both methods on every dataset (interval above 1), on oral patches by at least 5 %',
        all(e['verdict'] == 'above' and (n[-1] != 'O' or e['ratio'] >= 1.05) for n, e in q.items()), {n: show(e) for n, e in q.items()})
    e = c['Q1-P']['mean']; put('Q1-P: interval below 1, estimate between 0.90 and 0.99', e['verdict'] == 'below' and inside(e, 0.90, 0.99), {'Q1-P': mean('Q1', 'P')})
    q = {f'{k} {d}': ctrl[f'{k}_L / {k}_1 {d}']['ratio'] for k in 'BD' for d in 'FV'}
    put('the 300-epoch control improves both methods by less than 2 %, B_W by more than D_WA, on flowers and on HSI-Drive',
        all(0.98 < x < 1.0 for x in q.values()) and all(q[f'B {d}'] < q[f'D {d}'] for d in 'FV'), q)
    q = {f'{k} {n}': e[f'{k} / right']['ratio'] for n, e in add.items() for k in 'BD'}
    put('networks of another dataset are at least 2 times worse than the right specialist, both methods', min(q.values()) >= 2.0, q)
    return out


# ----------------------------------------------------------------------------- the report
def report(S, records, probe=()):
    """Everything but the provenance and the storage."""
    c = {key: comparisons(S, key) for key in KEYS}; st = main_statements(S, c[MEAN]); ctrl, add, pick = control(S), addition(S), picks(S, probe)
    name = '(B_L / B_1) / (D_L / D_1)'
    st['control'] = None if st['S']['Q1']['outcome'] not in ('below', 'above') else (
        'longer training alone (300 epochs over 100, one dataset, one run each) gives ' + '; '.join(f'{SAID[d]} {show(ctrl[f"{name} {d}"])}, where Q1 is {show(c[MEAN]["Q1-S"][d])}' for d in 'FV'))
    near = {n: {r: e[r] for r in ('F', 'mean')} for n, e in comparisons(S, MEAN, near=False).items()}
    return dict(statements=st, comparisons=c, flowers_without_the_five_classes=dict(classes=NEAR, cubes=int(S.near.sum()), comparisons=near), picks=pick,
                wrong_picks=sum(int(np.sum(p != s)) for (s, _, _), p in S.picks.items()), control=ctrl, other_datasets=add, table=table(S, costs(records)),
                predictions=predictions(c[MEAN], st, pick, ctrl, add), cubes={d: dict(cubes=len(S.clusters[d]), clusters=len(set(S.clusters[d]))) for d in ROWS})


def text(res):
    """The report as lines."""
    st, c = res['statements'], res['comparisons']; out = []; add = out.append; depends = {f'{q}-{v}' for v in 'SP' for q in ('Q1', 'Q2') if st[v][q]['outcome'] == 'depends'}

    folds = lambda e: f" [{e['folds']['ratio_lo']:.3f}, {e['folds']['ratio_hi']:.3f}]" if 'folds' in e else ''
    rows = lambda n, q, more=lambda e: '': ' | '.join(f'{SAID[r]} {show(e)}{folds(e)}{more(e)}' for r, e in q.items() if not (n in depends and r == 'mean'))

    def marks(e):
        return (f"; on the 31 bands {show(e['on_31_bands'])}, another verdict" if e['differs_on_31_bands'] else '') + (f"; with the true dataset {show(e['true_dataset'])}" if 'true_dataset' in e else '')
    add('In brackets 95 % intervals; a second pair of brackets, behind oral and mean, holds that of the three folds alone.')
    add('MAIN STATEMENTS: version S, mean over the three datasets, device 1, mean of four SNRs (Holm over the two); below each its rows, every dataset by its own 95 % interval')
    for q, what in (('Q2', 'B_S / D_S'), ('Q1', '(B_S / B_1) / (D_S / D_1)')):
        j = st['S'][q]; add(f"  {q}, {what}: {j['sentence']}" + ('' if j['outcome'] == 'depends' else f" (p {j['p']:.2g}, Holm {j['p_holm']:.2g})")); add(f"      {rows(f'{q}-S', c[MEAN][f'{q}-S'])}")
        for k, said in (('on_31_bands', 'on the 31 bands'), ('with_the_true_dataset', 'with the true dataset instead of the pick')):
            if k in j and (j[k]['differs'] or k != 'on_31_bands'):
                add(f"      {said}: {j[k]['sentence']}" + (' (another verdict)' if j[k]['differs'] else ''))
    out.extend(f'  {t}' for t in (st['Q2_without_Q1'], st['control']) if t)
    add('VERSION P (reported, 95 % intervals)'); out.extend(f'  {t}' for t in st['P_sentences']); out.extend(f"      {q}-P: {rows(f'{q}-P', c[MEAN][f'{q}-P'])}" for q in ('Q1', 'Q2'))
    add('Q3, one model against the switch (reported, 95 % intervals)'); out.extend(f'  {n}, {SAID[r]}: {t}: {show(c[MEAN][n][r])}{folds(c[MEAN][n][r])}{marks(c[MEAN][n][r])}' for n, q in st['Q3'].items() for r, t in q.items())
    for key, every in c.items():
        add(f'RATIOS, {key}'); out.extend(f'  {n:16s}{rows(n, q, marks)}' for n, q in every.items())
    add(f"WITHOUT THE FIVE CLASSES recorded near a training class ({res['flowers_without_the_five_classes']['cubes']} flower cubes), mean of four SNRs")
    out.extend(f'  {n:16s}{rows(n, q)}' for n, q in res['flowers_without_the_five_classes']['comparisons'].items())
    add('CONTROL: 300 epochs over 100'); out.extend(f'  {n}: {show(e)}' for n, e in res['control'].items())
    add('NETWORKS OF ANOTHER DATASET, 30 dB'); out.extend(f'  {n}: ' + ', '.join(f'{k} {show(e)}' for k, e in q.items()) for n, q in res['other_datasets'].items())
    add('RIGHT PICKS'); out.extend(f'  {d}: ' + ', '.join(f"{q} " + ' '.join(f"{e['right']}/{e['n']}" for e in (x.values() if d in ('F', 'V') else [x])) for q, x in y.items()) for d, y in res['picks'].items())
    add('ACCURACY: RMSE in % on the 64 bands (mean of the four SNRs, of 40 / 30 / 20 dB, 60, 40, 30, 20 dB, device 2 at 30 dB); then for the mean of the four: 31 bands, CRPS, coverage of the 90 % intervals; '
        'network calls and seconds per cube')
    t = res['table']
    for d in ROWS:
        for who, e in t[MEAN][d].items():
            add(f'  {SAID[d]:10s}{who:24s}' + ' '.join(f"{t[k][d][who]['rmse_pct']:6.3f}" if who in t[k][d] else '     -' for k in KEYS)
                + f" | {e['rmse31_pct']:6.3f} " + (f"{e['crps']:6.3f} {e['cov90']:5.3f}" if 'crps' in e else '     -     -') + f" | {e['network_calls']:4d} {e['seconds_per_cube']:8.4f}")
    if res.get('storage'):
        m = lambda n: f'{n / 1e6:.1f} M'
        add('STORAGE, weights'); out.extend(f"  {who}: {m(e['total'])} ({m(e['image_networks'])} image networks, {m(e['cube_mean_parts'])} cube-mean parts)" for who, e in res['storage'].items())
    numbers = lambda p: ', '.join(f'{k} {v:.3f}' if isinstance(v, float) else f'{k} {v}' for k, v in p['numbers'].items())
    add('PREDICTIONS'); out.extend(f"  {p['number']}. {'holds' if p['holds'] else 'fails'}: {p['prediction']}. {numbers(p)}" for p in res['predictions'])
    add('HOW THIS IS READ'); out.extend(f'  {t}' for t in READINGS)
    return out


def leaks(written, S):
    """Whatever of the oral files or person labels stands in the text of the report."""
    names = {os.path.splitext(os.path.basename(f))[0] for f in sum((S.files[f'O{f}'] for f in D6.FOLDS), [])}; names |= {n.rsplit('-p', 1)[0] for n in names} | set(S.clusters['O'].tolist())
    return sorted(n for n in names if n in written and re.search(rf'(?<![0-9A-Za-z]){re.escape(n)}(?![0-9A-Za-z])', written))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--out', default=OUT); ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--clean', default=None, metavar='DIR', help='records of monitoring cubes (p6_eval.py --clean): the test of the chain; no manifest, no lists, needs --out')
    a = ap.parse_args(argv)
    if a.clean and os.path.dirname(os.path.realpath(a.out)) == os.path.realpath(SENSOR_DIR):
        raise ValueError('a report on monitoring cubes needs an --out outside the results')
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')
    manifest = lists = None
    if a.clean:
        where = {a.clean: D6.SETS}
    else:
        from scripts.sensor.p6_make_test_cubes import test_files
        E.check_tree(); where = {os.path.join(SENSOR_DIR, 'eval'): ('F', 'V'), os.path.join(D6.ROOT6, 'eval'): ('O0', 'O1', 'O2')}
        manifest, lists = P6.frozen(), {}
        for s in D6.SETS:
            files, clusters = test_files(s, a.data_root); lists[s] = [os.path.relpath(f, a.data_root) for f in files], list(clusters)
    records = []
    for folder, sets in where.items():
        for path in sorted(glob.glob(os.path.join(folder, 'p6_*.json'))):
            with open(path) as f:
                records.append((os.path.basename(path)[:-len('.json')], json.load(f)))
            if records[-1][1]['set'] not in sets:
                raise ValueError(f'{path}: a record of set {records[-1][1]["set"]} does not belong into this folder (oral records stay outside git)')
    if a.clean and any(r['provenance']['cubes'] != 'clean' for _, r in records):
        raise ValueError('--clean is for monitoring cubes; the scores of test cubes are read with the manifest of the frozen networks')
    S = collect(records, manifest, lists); prov = [r['provenance'] for _, r in records]; head, code = prov[0]['git_head'], {k: v for p in prov for k, v in p['code_sha256'].items()}
    if not a.clean:
        check_code(head, code)
    probe = {D6.person(f) for f in D6.clean_files('O0', a.data_root)}                     # the probe of section 2 read monitoring patches of fold 0
    res = report(S, records, probe); res['storage'] = storage(records)
    res.update(monitoring_cubes_only=bool(a.clean), readings=READINGS, K=E.K, steps=E.STEPS, n_records=len(records), spec=SPEC, record_git_head=head,
               record_code_sha256=code, networks_sha256=None if manifest is None else manifest[1],
               files_sha256={s: E.list_sha(f) for s, f in S.files.items()}, gpus=sorted({p['gpu'] for p in prov if p.get('gpu')}), git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    lines = text(res); written = json.dumps(dict(res, text=lines), indent=1, allow_nan=False); found = leaks(written, S)
    if found:
        raise ValueError(f'{len(found)} oral file names or person labels would stand in the report; nothing is written')
    with open(a.out, 'x') as f:
        f.write(written)
    print('\n'.join(lines) + f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
