"""The report of Phase 6, on synthetic records whose truth is known. The names of the oral files and persons are invented."""
import copy
import functools
import hashlib
import itertools
import json
import re

import numpy as np
import pytest
import torch
from scipy import stats

from model.residual_wrapper import build_residual_model
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import p6_domains as D6
from scripts.sensor import p6_eval as P6
from scripts.sensor import p6_report as R

CLASSES, PERSONS = [f'P{i:03d}' for i in range(25, 101)], [['Q01', 'Q02', 'Q03', 'Q04', 'Q05'], ['Q06', 'Q07', 'Q08', 'Q09'], ['Q10', 'Q11', 'Q12', 'Q13']]
FILES = dict(F=[f'MatFlower60/Train/{c}/{i}_{j}.mat' for j, c in enumerate(CLASSES) for i in (1, 2)], V=[f'../HSI-Drive/patches31/S{i % 12:02d}/S{i % 12:02d}_x{i}-p{i}.mat' for i in range(100)],
             **{f'O{f}': [f'../ORAL/{p[i % len(p)]}/{p[i % len(p)]}_img{f}{i}-p{i:03d}.mat' for i in range(50)] for f, p in enumerate(PERSONS)})
CLUSTERS = {s: [f.split('/')[-2] for f in q] for s, q in FILES.items()}
sha = lambda *a: hashlib.sha256(json.dumps(a).encode()).hexdigest()
CODE, TRUTH = {'a.py': sha('a')}, dict(B1=0.0, D1=0.03, BS=0.01, DS=0.07, BP=0.08, DP=0.16, BL=-0.005, DL=0.028)


def log_effect(kind, version, dataset):
    """True log scores: B_S / B_1 = 1 %, D_S / D_1 = 4 %, ... on every dataset (dataset: F, V, O)."""
    return TRUTH[kind + version]


@functools.lru_cache(maxsize=None)
def shared(seed, s, what, sd):
    """[n]: a cluster effect and a cube effect that all runs of one method share."""
    rng = np.random.default_rng([seed, *map(ord, s + what)]); at = np.unique(CLUSTERS[s], return_inverse=True)[1]
    return sd * rng.standard_normal(at.max() + 1)[at] + sd * rng.standard_normal(len(at))


def frozen_files(g, w):
    """(checkpoint, cube-mean part) of a network in a world, as p6_eval states them."""
    name = D6.name_of(g); part = g.kind, w, D6.part_seed(g, w)
    return dict(run=D6.run_name(g), epoch=90, path=f'runs/{name}.pth', sha256=sha('ck', name)), dict(path=f"cube_mean/{'_'.join(map(str, part))}.pt", sha256=sha('cm', *part))


def frozen():
    g = {D6.name_of(g): dict(checkpoint=frozen_files(g, D6.worlds_of(g)[0])[0], parts={w: frozen_files(g, w)[1] for w in D6.worlds_of(g)}) for g in D6.groups()}
    return dict(groups=g), sha('manifest')


def world(effect=log_effect, seed=0, wrong=(), scatter=0.004, run_sd=0.002, bad=1.4, effect31=lambda *a: 0.0, lost=2.3):
    """[(file name, record)] of a complete evaluation, as p6_eval writes it. wrong: {(set, setting, fold): {cube: the dataset its reading picks}}, a wrong pick costs exp(bad);
    a network of another dataset is lost^-1 as accurate."""
    wrong, out, base = dict(wrong), [], {s: np.random.default_rng([seed, i]).normal(0.5, 0.4, len(FILES[s])) for i, s in enumerate(D6.SETS)}

    def record(name, s, q, at=None, **more):
        files = FILES[s] if at is None else [FILES[s][i] for i in at]
        prov = dict(git_head='abc', networks_sha256=sha('manifest'), code_sha256=CODE, cubes='test', files_sha256=E.list_sha(files), readings_sha256=sha('y', s, q, files), gpu='X', **more.pop('provenance', {}))
        out.append((name, dict(name=name, phase='p6', set=s, setting=dict(name=q, sigma=len(q) / 100, R_sha256=q, snr_db=30.0, mode='sequential', sensor_device=q.split('_')[0]), n=len(files), files=files,
                               clusters=CLUSTERS[s] if at is None else [CLUSTERS[s][i] for i in at], provenance=prov, **more)))

    def metrics(x, s, who, q, at, crps, e31=0.0):
        noise = np.random.default_rng([seed, *map(ord, s + who + q)]).normal(0, scatter, len(x)); y = np.exp(x + noise) if at is None else np.exp(x + noise)[at]
        return dict(rmse_pct=y.tolist(), rmse31_pct=(0.9 * y * np.exp(e31)).tolist(), energy=dict(a=[1.0]), **(dict(crps=(0.5 * y).tolist(), cov90=[0.9] * len(y)) if crps else {}))
    for s, q in itertools.product(D6.SETS, D6.SETTINGS):
        ev, pick = {}, {}
        for f in P6.folds_of(s):
            m = D6.members(f); pick[str(f)] = [wrong.get((s, q, f), {}).get(i, s) for i in range(len(FILES[s]))]; ev[str(f)] = [[0.0 if d == p else -50.0 for d in m] for p in pick[str(f)]]
        record(P6.picks_name(s, q), s, q, evidence=ev, pick=pick)
    todo = [(n, *k, None) for n, k in R.expected().items()] + [(n, *k) for n, k in R.needed({(s, q, f): np.array([wrong.get((s, q, f), {}).get(i, s) for i in range(len(FILES[s]))])
                                                                                          for s in D6.SETS for q in D6.SETTINGS for f in P6.folds_of(s)}).items()]
    for name, s, q, w, g, at in todo:
        common = dict(spatial_prior_sha256=sha(w), sensor_config_sha=sha('c', w), factor_files_sha256=sha('f', w)); d = s[0]
        if g == 'classical':
            per = {m: metrics(base[s] + 0.2 + shared(seed, s, m, scatter) + (0.1 if w != s else 0.0), s, m, q, at, True) for m in R.classical_methods(s, w)}
            record(name, s, q, at, world=w, group=g, K=E.K, steps=E.STEPS, per_cube=per, network_calls=dict.fromkeys(per, 0), seconds_per_cube=dict.fromkeys(per, 0.01), provenance=common)
            continue
        label = D6.name_of(g); other = w[0] != 'P' and w != s; run = np.random.default_rng([seed, *map(ord, label)]).normal(0, run_sd)
        x = base[s] + shared(seed, s, g.kind + g.version, scatter) + run + effect(g.kind, g.version, d) + (0.0 if not other else bad if at is not None else lost)
        ck, part = frozen_files(g, w); calls = 1568 if g.kind == 'B' else 2 + 6 * (w == 'F')
        record(name, s, q, at, world=w, group=label, K=E.K, steps=E.STEPS, per_cube={g.kind: metrics(x, s, label + w * other, q, at, g.kind == 'B', effect31(g.kind, g.version, d))}, network_calls={g.kind: calls},
               seconds_per_cube={g.kind: 0.5}, provenance=dict(common, checkpoint=ck, cube_mean=part))
    return out


@pytest.fixture(scope='module')
def plain():
    return world()


@pytest.fixture(scope='module')
def full(plain):
    S = R.collect(plain, frozen(), {s: (FILES[s], CLUSTERS[s]) for s in D6.SETS}); return S, R.report(S, plain, {'Q01', 'Q06'})


# ------------------------------------------------------------------------------------------------ the records
def test_the_expected_records_are_the_ones_that_the_scoring_writes():
    want = R.expected(); assert set(want) == {P6.record_name(s, q, w, g) for s in D6.SETS for w in D6.WORLDS for q in D6.SETTINGS for g in P6.wanted(s, q, w)}
    # own worlds: 5 sets of classical, 20 + 12 specialists on one set, 12 joint ones on three, 6 pooled on three, 4 controls; W in the pooled worlds; the addition
    assert len(want) == 5 * (5 + 32 + 36 + 18 + 4 + 9) + 2 * (3 * 4 + 3 * 4 + 6 * 2)
    picks = {('F', 'device1_30', 0): {3: 'V', 7: 'O0'}, ('F', 'device1_30', 1): {3: 'V', 9: 'V'}, ('O2', 'device2_30', 2): {0: 'F'}}
    full = {(s, q, f): np.array([picks.get((s, q, f), {}).get(i, s) for i in range(len(FILES[s]))]) for s in D6.SETS for q in D6.SETTINGS for f in P6.folds_of(s)}; got = R.needed(full)
    theirs = {P6.record_name(s, q, w, g, True): i for s in D6.SETS for q in D6.SETTINGS for w, x in P6.concerned(s, q, {str(f): full[s, q, f].tolist() for f in P6.folds_of(s)}).items() for g, i in x.items()}
    assert {n: k[4] for n, k in got.items()} == theirs and got['p6_F_device1_30_V_B_1_V_s42_picked'][4] == [3, 9] and got['p6_F_device1_30_V_D_S_f0_s42_picked'][4] == [3]
    assert 'p6_F_device1_30_V_D_S_f2_s44_picked' not in got and got['p6_O2_device2_30_F_B_S_f2_s47_picked'][4] == [0]


def change(records, name, **new):
    """The records with one of them changed; keys like 'provenance.checkpoint.run'."""
    out = []
    for n, r in records:
        if n == name:
            r = copy.deepcopy(r)
            for k, v in new.items():
                *at, last = k.split('__'); functools.reduce(lambda a, b: a[b], at, r)[last] = v
        out.append((n, r))
    return out


ONE, PICKS = 'p6_V_device1_40_V_B_S_f1_s43', 'p6_picks_V_device1_40'
BAD = {
    'missing': (lambda r: [x for x in r if x[0] != ONE], 'missing'), 'missing picks': (lambda r: [x for x in r if x[0] != PICKS], 'missing'),
    'twice': (lambda r: r + [(ONE + ' (1)', dict(r)[ONE])], 'renamed copy'), 'renamed': (lambda r: [(n + 'x' * (n == ONE), x) for n, x in r], 'renamed copy|missing'),
    'unknown': (lambda r: r + [('p6_F_device1_30_V_B_S_f0_s42_picked', dict(dict(r)[ONE], name='p6_F_device1_30_V_B_S_f0_s42_picked'))], 'not part of Phase 6'),
    'other cubes': (lambda r: change(r, ONE, files=FILES['V'][::-1], provenance__files_sha256=E.list_sha(FILES['V'][::-1])), 'other cubes'),
    'other clusters': (lambda r: change(r, ONE, clusters=CLUSTERS['V'][::-1]), 'other clusters'), 'files sha': (lambda r: change(r, ONE, provenance__files_sha256='x'), 'sha256 of the files'),
    'noise level': (lambda r: change(r, ONE, setting__sigma=9.0), 'noise level'), 'reading': (lambda r: change(r, ONE, provenance__readings_sha256='x'), 'readings of'),
    'commit': (lambda r: change(r, ONE, provenance__git_head='def'), 'commit'), 'code': (lambda r: change(r, ONE, provenance__code_sha256={'a.py': 'x'}), 'version of'),
    'manifest': (lambda r: change(r, ONE, provenance__networks_sha256='x'), 'list of frozen networks'), 'monitoring cubes': (lambda r: change(r, ONE, provenance__cubes='clean'), 'kind of cubes'),
    'another run': (lambda r: change(r, ONE, provenance__checkpoint__run=D6.run_name(D6.parse('B_S_f1_s46'))), 'of the run'), 'not the frozen epoch': (lambda r: change(r, ONE, provenance__checkpoint__epoch=5), 'not what was frozen'),
    'another part': (lambda r: change(r, ONE, provenance__cube_mean__sha256='x'), 'not what was frozen'), 'factor cubes': (lambda r: change(r, ONE, provenance__factor_files_sha256='x'), 'factor cubes'),
    'prior': (lambda r: change(r, ONE, provenance__spatial_prior_sha256='x'), 'prior and config'), 'draws': (lambda r: change(r, ONE, K=8), 'K 8'), 'steps': (lambda r: change(r, ONE, steps=20), '20 steps'), 'world': (lambda r: change(r, ONE, world='F'), 'holds'),
    'nan': (lambda r: change(r, ONE, per_cube__B__rmse31_pct=[float('nan')] + [1.0] * 99), 'finite'), 'zero': (lambda r: change(r, ONE, per_cube__B__rmse_pct=[0.0] + [1.0] * 99), 'finite'),
    'short': (lambda r: change(r, ONE, per_cube__B__crps=[1.0] * 99), 'finite'), 'method': (lambda r: change(r, ONE, per_cube={'D': dict(dict(r)[ONE]['per_cube']['B'])}), 'methods'),
    'pick': (lambda r: change(r, PICKS, pick__1=['F'] + ['V'] * 99), 'highest evidence'), 'folds': (lambda r: change(r, PICKS, pick={'0': ['V'] * 100}), 'folds')}


@pytest.mark.parametrize('case', BAD)
def test_records_that_do_not_fit_are_refused(plain, case):
    make, says = BAD[case]
    with pytest.raises(ValueError, match=says):
        R.collect(make(plain), frozen())


def test_what_only_the_whole_set_shows_is_refused(plain):
    with pytest.raises(ValueError, match='on the one on disk|than the one on disk'):
        R.collect(plain, (frozen()[0], 'another'))
    clean = [(n, dict(r, provenance=dict(r['provenance'], cubes='clean', networks_sha256=None))) for n, r in plain]; assert R.collect(clean).files['F'] == FILES['F']
    with pytest.raises(ValueError, match='on disk'):
        R.collect(clean, frozen())
    with pytest.raises(ValueError, match='listed cubes'):
        R.collect(plain, frozen(), dict(F=(FILES['F'][::-1], CLUSTERS['F'])))
    # one checkpoint for two seeds; a person who is tested in two folds
    a, b = (D6.name_of(D6.Group('B', 'S', 'f1', s)) for s in (43, 46)); two = [(n, dict(r, provenance=dict(r['provenance'], checkpoint=dict(r['provenance']['checkpoint'], sha256=sha('ck', a))))) if r.get('group') == b else (n, r) for n, r in plain]
    with pytest.raises(ValueError, match='several runs'):
        R.collect(two)
    twice = lambda records: [(n, dict(r, clusters=[c.replace('Q06', 'Q01') for c in r['clusters']])) for n, r in records]
    with pytest.raises(ValueError, match='two folds'):
        R.collect(twice(plain))
    R.collect(twice(clean))                      # monitoring persons: the test of the chain may meet one again


# ------------------------------------------------------------------------------------------------ the statistics
def test_the_variances_are_the_ones_of_the_spec():
    """Each term against a formula written out by hand, on arrays without any structure."""
    rng = np.random.default_rng(0); x = {v: dict(F=rng.normal(size=(3, r, 8)), V=rng.normal(size=(3, r, 6)), O=rng.normal(size=(3, k, 5))) for v, r, k in (('S', 2, 2), ('P', 1, 1), ('1', 5, 2))}
    x['1'].update({d: np.broadcast_to(x['1'][d][:1], x['1'][d].shape) for d in 'FV'}); m = {v: {d: a.mean(2) for d, a in q.items()} for v, q in x.items()}; var = lambda a: np.var(np.ravel(a), ddof=1)
    one, s, p = (R.run_terms(v, x[v], x['S']) for v in '1SP'); near = lambda got, *want: [(pytest.approx(a), b) for a, b in want] == got
    inside = lambda a: sum((q[0] - q[1]) ** 2 / 2 for q in a) / 3                         # two runs per fold, 3 df
    assert near(one['F'], (var(m['1']['F'][0]) / 5, 4)) and near(one['V'], (var(m['1']['V'][0]) / 5, 4)) and near(one['O'], (inside(m['1']['O']) / 6, 3))
    assert near(one['mean'], *[(one[d][0][0] / 9, one[d][0][1]) for d in 'FVO'])
    assert near(s['F'], (var(m['S']['F']) / 6, 5)) and near(s['O'], (inside(m['S']['O']) / 6, 3)) and near(s['mean'], (inside((m['S']['F'] + m['S']['V'] + m['S']['O']) / 3) / 6, 3))
    # "its mean deviation from the runs that score the same cubes, centred inside the fold" is the same number
    z = ((m['S']['F'] - m['S']['F'].mean()) + (m['S']['V'] - m['S']['V'].mean()) + (m['S']['O'] - m['S']['O'].mean(1, keepdims=True))) / 3; assert near(s['mean'], (((z - z.mean(1, keepdims=True)) ** 2).sum() / 3 / 6, 3))
    two = var((m['P']['F'] + m['P']['V']) / 2); assert near(p['V'], (var(m['P']['V']) / 3, 2)) and near(p['mean'], (two / 3, 2)) and near(p['O'], max((two / 3, 2), (inside(m['S']['O']) / 3, 3)))
    # the estimate, the cube term with the stated clusters, and the df of the sum
    cl = dict(F=np.repeat(range(4), 2), V=np.arange(6) % 3, O=np.arange(15) // 3); c = R.contrast([(1, 'S', x['S'], None), (-1, '1', x['1'], None)], cl)
    d = {q: (x['S'][q].mean(1) - x['1'][q].mean(1)) for q in 'FVO'}; d = dict(F=d['F'].mean(0), V=d['V'].mean(0), O=d['O'].ravel())
    cr1 = {q: (lambda e, k, G: G / (G - 1) * sum(e[k == i].sum() ** 2 for i in range(G)) / len(e) ** 2)(d[q] - d[q].mean(), cl[q], g) for q, g in (('F', 4), ('V', 3), ('O', 5))}
    terms = [(cr1[q] / 9, g - 1) for q, g in (('F', 4), ('V', 3), ('O', 5))] + s['mean'] + one['mean']; v = sum(t[0] for t in terms); df = v ** 2 / sum(t[0] ** 2 / t[1] for t in terms); e = c['mean']; est = np.mean([d[q].mean() for q in 'FVO'])
    assert e['log'] == pytest.approx(est) and e['se'] == pytest.approx(v ** 0.5) and e['df'] == pytest.approx(df) and e['hi'] == pytest.approx(est + stats.t.ppf(0.975, df) * v ** 0.5)
    assert e['p'] == pytest.approx(2 * stats.t.sf(abs(est) / v ** 0.5, df)) and (e['p'] < 0.05) == (e['verdict'] != 'open') and e['se_cube'] ** 2 == pytest.approx(sum(cr1.values()) / 9)
    folds = [np.mean([(x['S'][q][f].mean() - x['1'][q][f].mean()) for q in 'FVO']) for f in range(3)]; h = stats.t.ppf(0.975, 2) * np.std(folds, ddof=1) / 3 ** 0.5
    assert e['folds']['ratio_hi'] == pytest.approx(np.exp(np.mean(folds) + h)) and 'folds' in c['O'] and 'folds' not in c['F'] and np.allclose(e['folds']['ratios'], np.exp(folds))
    with pytest.raises(ValueError, match='one cluster'):
        R.contrast([(1, 'S', x['S'], None)], dict(cl, V=np.zeros(6)))


@pytest.mark.parametrize('joint_sd, rho', [(0.004, 0.0), (0.012, 0.95)])
def test_the_intervals_cover_the_truth(joint_sd, rho):
    """No true difference: the 95 % interval holds 1 in about 95 % of the experiments, also when a joint run errs alike on all datasets and three times as much as a specialist. (READINGS: what 20,000
    experiments per case gave.)"""
    rng = np.random.default_rng(5); n, hit, naive = 1000, dict.fromkeys(itertools.product(('Q1-S', 'Q2-S', 'Q1-P'), (*'FVO', 'mean')), 0), 0
    cl = dict(F=np.repeat(range(76), 2), V=np.array(CLUSTERS['V']), O=np.concatenate([CLUSTERS[f'O{f}'] for f in range(3)])); size = dict(F=152, V=100, O=50); at = {d: np.unique(c, return_inverse=True)[1] for d, c in cl.items()}
    for _ in range(n):
        x = {}; cube = {d: (0.02 if d == 'V' else 0.03) * rng.standard_normal(k.max() + 1)[k] + 0.04 * rng.standard_normal(len(k)) for d, k in at.items()}; cube['O'] = cube['O'].reshape(3, 50)
        for kind in 'BD':
            for v, r in (('S', 2), ('P', 1)):
                u = joint_sd * (rho ** 0.5 * rng.standard_normal((3, r, 1)) + (1 - rho) ** 0.5 * rng.standard_normal((3, r, 3)))
                x[kind, v] = {d: np.repeat(u[:, :, j, None], size[d], 2) + (kind == 'B') * (cube[d][:, None] if d == 'O' else cube[d]) for j, d in enumerate('FVO')}
            x[kind, '1'] = {d: np.repeat(0.004 * (rng.standard_normal((3, 2, 1)) if d == 'O' else np.repeat(rng.standard_normal((1, 5, 1)), 3, 0)), size[d], 2) for d in 'FVO'}
        for name in ('Q1-S', 'Q2-S', 'Q1-P'):
            c = R.contrast([(s, v, x[k, v], x[k, 'S'] if v == 'P' else None) for s, k, v in R.CONTRASTS[name]], cl)
            for q in (*'FVO', 'mean'):
                hit[name, q] += c[q]['verdict'] == 'open'
            if name == 'Q1-S':                   # the three datasets' variances of the joint runs added as if they were independent
                wrong = sum(R.run_terms('S', x[k, 'S'])[d][0][0] / 9 for k in 'BD' for d in 'FVO') + c['mean']['se'] ** 2 - sum(R.run_terms('S', x[k, 'S'])['mean'][0][0] for k in 'BD'); naive += abs(c['mean']['log']) < 1.98 * wrong ** 0.5
    rate = {k: v / n for k, v in hit.items()}; assert all(0.925 < r < 0.985 for r in rate.values()), rate
    assert rho == 0 or naive / n < 0.90, naive / n


def test_planted_effects_are_found(full):
    S, res = full; c = res['comparisons']
    want = {'Q1-S': -0.03, 'Q2-S': -0.06, 'Q1-P': -0.05, 'Q2-P': -0.08, 'B_S / switch': 0.01, 'D_S / switch': 0.04, 'B_P / switch': 0.08, 'D_P / switch': 0.13, 'B_1 / D_1': -0.03, 'B_P / B_S': 0.07, 'D_P / D_S': 0.09}
    assert set(want) == set(R.CONTRASTS) == set(c[R.MEAN])
    for key, (n, w), r in itertools.product(R.KEYS, want.items(), (*R.ROWS, 'mean')):
        e = c[key][n][r]; assert abs(e['log'] - w) < 5 * e['se'] and e['se'] < 0.006 and e['ratio'] == pytest.approx(np.exp(e['log'])) and 'true_dataset' not in e, (key, n, r, e)
    assert res['cubes'] == dict(F=dict(cubes=152, clusters=76), V=dict(cubes=100, clusters=12), O=dict(cubes=150, clusters=13)) and res['wrong_picks'] == 0
    near = res['flowers_without_the_five_classes']; assert near['cubes'] == 142 and near['comparisons']['Q1-S']['F']['log'] == pytest.approx(R.Scores.compare(S, R.CONTRASTS['Q1-S'], R.MEAN, near=False)['F']['log'])
    st = res['statements']['S']; assert st['Q1']['outcome'] == st['Q2']['outcome'] == 'below' and re.match(r'the single diffusion model is the more accurate one on the mean over the three datasets, by [56]\.\d %, and on each of them alone: 0\.9', st['Q2']['sentence'])
    assert re.match(r'having several datasets favours the diffusion model on the mean over the three datasets, by [23]\.\d %, and on each of them alone; it costs the regressor more: 0\.9', st['Q1']['sentence'])
    assert res['statements']['Q2_without_Q1'] is None and res['statements']['control'].startswith('longer training alone')
    assert res['statements']['P_sentences'][0].startswith('Q1-P: with one network and one set of statistics the diffusion model loses less on the mean over the three datasets; this is the cost of both together') and len(res['statements']['P_sentences']) == 2
    assert res['statements']['Q3']['B_S / switch']['F'] == 'worse, but at most 5 % worse than the switch' and res['statements']['Q3']['D_P / switch']['V'] == 'worse than the switch, by more than 5 %'
    ctrl = res['control']; assert all(abs(ctrl[n]['log'] - w) < 5 * ctrl[n]['se'] for n, w in (('B_L / B_1 F', -0.005), ('D_L / D_1 V', -0.002), ('(B_L / B_1) / (D_L / D_1) mean of F and V', -0.003)))
    add = res['other_datasets']; assert len(add) == 6 and all(abs(e['B / right']['log'] - 2.3) < 0.05 and abs(e['B / D']['log'] + 0.03) < 0.02 for e in add.values())
    rows = res['table'][R.MEAN]['O']; both = lambda a, b, k='rmse_pct': np.log(rows[a][k] / rows[b][k])
    assert set(rows) == {'W', 'W_P', 'W_mix', 'W_mix3', 'B_1 (switch)', 'D_1 (switch)', 'B_S', 'D_S', 'B_P', 'D_P'} and abs(both('D_S', 'B_S') - 0.06) < 0.01 and abs(both('W_P', 'W') - 0.1) < 0.01
    assert both('B_S', 'B_1 (switch)') == pytest.approx(c[R.MEAN]['B_S / switch']['O']['log']) and rows['B_S']['cov90'] == pytest.approx(0.9) and 'crps' not in rows['D_S'] and rows['B_P']['network_calls'] == 1568
    assert 'B_L (300 epochs)' in res['table'][R.MEAN]['F'] and res['table'][R.MEAN]['F']['D_S']['network_calls'] == 8 and res['table'][R.MEAN]['F']['D_P']['network_calls'] == 2


def test_the_predictions_are_graded(full):
    S, res = full; p = {q['number']: q for q in res['predictions']}; assert list(p) == list(range(1, 9))
    # 3 %, 4 % and 6 %: Q1 is established (3 fails), Q2 is out of its range (4), P loses 7 and 9 % (5), Q1-P 0.951 (6), the control gains 0.5 and 0.2 % (7), 10 times (8)
    assert [p[i]['holds'] for i in (1, 3, 4, 5, 6, 8)] == [True, False, False, True, True, True] and p[3]['numbers']['users_expectation_met'] is True
    assert p[7]['holds'] == (all(0.98 < v < 1 for v in p[7]['numbers'].values()) and all(p[7]['numbers'][f'B {d}'] < p[7]['numbers'][f'D {d}'] for d in 'FV'))
    pick, st = R.picks(S), res['statements']; again = lambda c, pick=pick, st=st, ctrl=res['control'], add=res['other_datasets']: {q['number']: q['holds'] for q in R.predictions(c, st, pick, ctrl, add)}
    c = copy.deepcopy(res['comparisons'][R.MEAN]); quiet = dict(st, S=dict(st['S'], Q1=dict(st['S']['Q1'], outcome='small'))); c['Q1-S']['mean']['ratio'] = 0.99; assert again(c, st=quiet)[3] and not again(c)[3]
    c['Q1-S']['mean']['ratio'] = 0.98; assert not again(c, st=quiet)[3]
    c['Q2-S']['mean']['ratio'], c['Q2-S']['F'], c['Q2-S']['V'] = 0.98, dict(c['Q2-S']['F'], ratio=0.97, verdict='below'), dict(c['Q2-S']['V'], ratio=1.0, verdict='open'); assert again(c)[4]
    c['Q2-S']['V']['verdict'] = 'above'; assert not again(c)[4]
    c['B_P / B_S']['O']['ratio'] = 1.04; assert not again(c)[5]
    low = copy.deepcopy(pick); low['V']['device1_20']['fold 1']['share'] = 0.98; assert not again(c, pick=low)[1]
    few = copy.deepcopy(res['other_datasets']); few['O on F']['D / right']['ratio'] = 1.9; assert not again(c, add=few)[8]
    for n, e in c.items():
        if n in ('B_S / switch', 'D_S / switch'):
            e['F']['ratio'], e['V']['ratio'], e['O']['ratio'] = 0.99, 1.03, 0.96
    assert again(c)[2]; c['D_S / switch']['O']['ratio'] = 1.035; assert not again(c)[2]
    ctrl = copy.deepcopy(res['control'])
    for n, r in (('B_L / B_1 F', 0.985), ('B_L / B_1 V', 0.99), ('D_L / D_1 F', 0.995), ('D_L / D_1 V', 0.992)):
        ctrl[n]['ratio'] = r
    assert again(c, ctrl=ctrl)[7]; ctrl['D_L / D_1 V']['ratio'] = 1.001; assert not again(c, ctrl=ctrl)[7]


# ------------------------------------------------------------------------------------------------ wrong picks
def test_a_wrong_pick_is_paid_by_the_switch_and_by_version_S():
    """One oral cube whose reading picks flowers at one SNR, one flower cube that is taken for HSI-Drive in one fold of three."""
    wrong = {('O1', 'device1_20', 1): {4: 'F'}, ('F', 'device1_20', 2): {10: 'V'}}; recs = world(wrong=wrong); S = R.collect(recs, frozen()); by_name = dict(recs)
    get = lambda s, q, w, g, i, picked=False: np.log(by_name[P6.record_name(s, q, w, D6.name_of(g), picked)]['per_cube'][g.kind]['rmse_pct'][i]); q = 'device1_20'
    a, b = (S.side('B', '1', q, true=t) for t in (False, True)); change = a['O'] - b['O']; assert np.count_nonzero(np.abs(change) > 1e-12) == 2 and not np.any(a['V'] - b['V'])
    flower = np.mean([get('O1', q, 'F', g, 0, True) for g in R.specialists('B', 'F')])             # the mean over the five flower specialists
    assert np.allclose(a['O'][1, :, 4], flower) and np.allclose(b['O'][1, :, 4], [get('O1', q, 'O1', g, 4) for g in R.specialists('B', 'O1')])
    s = S.side('B', 'S', q); assert np.allclose(s['O'][1, :, 4], [get('O1', q, 'F', g, 0, True) for g in R.joint('B', 'S', 1)]) and np.allclose(s['F'][2, :, 10], [get('F', q, 'V', g, 0, True) for g in R.joint('B', 'S', 2)])
    assert not np.any((a['F'] - b['F'])[:2]) and np.count_nonzero(a['F'] - b['F']) == 5 and np.any(S.side('B', 'P', q)['O'][1, :, 4] != s['O'][1, :, 4])
    # in the mean over the SNRs the pick counts a quarter, and in the report the results with the true dataset stand next to it
    mean = S.side('B', '1', R.MEAN)['O'] - S.side('B', '1', R.MEAN, true=True)['O']; assert np.allclose(mean, change / 4)
    res = R.report(S, recs, {'Q01'}); e = res['comparisons'][R.MEAN]['B_P / switch']['O']; assert e['true_dataset']['ratio'] > e['ratio'] and res['wrong_picks'] == 2
    assert np.log(e['ratio'] / e['true_dataset']['ratio']) == pytest.approx(-change[1, :, 4].mean() / 4 / 150) and 'true_dataset' not in res['comparisons']['device1_60']['Q1-S']['F']
    assert res['picks']['O'][q] == dict(right=149, n=150, share=149 / 150) and res['picks']['F'][q]['fold 2']['right'] == 151 and res['picks']['O without the persons of the probe'][q]['n'] == 140
    assert {'B_1 (switch)', 'B_1 (true specialist)'} <= set(res['table'][R.MEAN]['O']) and res['predictions'][0]['holds'] and 'with_the_true_dataset' in res['statements']['S']['Q1']
    assert any('with the true dataset instead of the pick' in t for t in R.text(res))
    # the record of the wrong pick is needed, for S of that fold and for the specialists of the picked dataset
    for n in ('p6_O1_device1_20_F_B_S_f1_s43_picked', 'p6_O1_device1_20_F_D_1_F_s44_picked'):
        with pytest.raises(ValueError, match='missing .a wrong pick'):
            R.collect([x for x in recs if x[0] != n], frozen())
    with pytest.raises(ValueError, match='wrong picks'):
        n = 'p6_O1_device1_20_F_B_S_f1_s43_picked'; R.collect(change_cube(recs, n), frozen())


def change_cube(recs, name):
    f = [FILES['O1'][5]]; return change(recs, name, files=f, clusters=[CLUSTERS['O1'][5]], provenance__files_sha256=E.list_sha(f))


# ------------------------------------------------------------------------------------------------ the sentences
def row(ratio, half=0.01, p=None):
    lo, hi = np.log(ratio) - half, np.log(ratio) + half
    return dict(ratio=ratio, log=np.log(ratio), lo=lo, hi=hi, ratio_lo=np.exp(lo), ratio_hi=np.exp(hi), p=(0.001 if abs(np.log(ratio)) > half else 0.5) if p is None else p, verdict='below' if hi < 0 else 'above' if lo > 0 else 'open')


def rows(mean, F=1.0, V=1.0, O=1.0):
    return dict(mean=mean if isinstance(mean, dict) else row(mean), F=row(F), V=row(V), O=row(O))


def judged(q1, q2, loss_b=1.0, loss_d=1.0, version='S', lead=0.98):
    c = {f'Q1-{version}': q1, f'Q2-{version}': q2, f'B_{version} / switch': rows(loss_b), f'D_{version} / switch': rows(loss_d), 'B_1 / D_1': rows(lead)}; return R.judge(c, version), c


def test_every_sentence_of_the_main_table():
    say = lambda q, *a, **k: judged(*a, **k)[0][q]; M = 'on the mean over the three datasets'
    j = say('Q2', rows(1.0), rows(0.97, F=0.97)); assert j['outcome'] == 'below' and j['sentence'] == f'the single diffusion model is the more accurate one {M}, by 3.0 %: 0.970 [0.960, 0.980]'
    j = say('Q2', rows(1.0), rows(1.05, *[1.05] * 3)); assert j['sentence'].startswith(f'the single regressor is the more accurate one {M}, by 4.8 %, and on each of them alone: 1.050')
    j = say('Q1', rows(0.96, F=0.96), rows(1.0)); assert j['sentence'] == f'having several datasets favours the diffusion model {M}, by 4.0 %: 0.960 [0.950, 0.970]' and not j['costs_the_loser_more']
    j = say('Q1', rows(0.96), rows(1.0), loss_d=1.04); assert '; it costs the regressor more: ' in j['sentence'] and '; it costs' not in say('Q1', rows(0.96), rows(1.0), loss_b=1.04)['sentence']
    j = say('Q1', rows(1.05), rows(1.0), loss_b=1.04); assert j['sentence'].startswith(f'having several datasets favours the regressor {M}, by 4.8 %; it costs the diffusion model more: ')
    j = say('Q1', rows(0.96, F=0.9, V=1.1), rows(1.0)); assert j['outcome'] == 'depends' and j['sentence'].startswith('depends on the dataset: flowers 0.900') and '0.960' not in j['sentence']
    j = say('Q2', rows(1.0), rows(1.0, F=0.9, O=1.1)); assert j['outcome'] == 'depends'                 # also when the mean says nothing
    j = say('Q1', rows(0.96, V=1.1), rows(1.0)); assert j['outcome'] == 'open' and j['sentence'].startswith(f'not established {M}: 0.960') and j['sentence'].endswith('; the interval of HSI-Drive lies on the other side of 1')
    j = say('Q1', rows(1.005), rows(1.0)); assert j['outcome'] == 'small' and j['sentence'].startswith(f'having several datasets changes the balance between the methods by less than 3 % {M}: 1.005')
    j = say('Q1', rows(0.985), rows(1.0)); assert j['outcome'] == 'below' and j['sentence'].endswith(f'; having several datasets changes the balance between the methods by less than 3 % {M}')
    j = say('Q1', rows(row(1.0, 0.04)), rows(1.0)); assert j['outcome'] == 'open' and j['sentence'].startswith(f'not established {M}: 1.000') and say('Q2', rows(1.0), rows(1.0))['outcome'] == 'open'
    # Holm: the smaller p below 0.025, then the other below 0.05
    out = lambda p1, p2: [judged(rows(row(0.95, 0.06, p1)), rows(row(0.95, 0.06, p2)))[0][q]['outcome'] for q in ('Q1', 'Q2')]
    assert out(0.024, 0.049) == ['below', 'below'] and out(0.026, 0.049) == ['open', 'open'] and out(0.051, 0.001) == ['open', 'below'] and out(0.04, 0.6) == ['open', 'open']
    assert not any(w in s for s in (say('Q1', rows(1.0), rows(1.0))['sentence'], say('Q2', rows(1.0), rows(1.0))['sentence']) for w in ('equal', 'same', 'tie'))


def test_the_sentence_when_only_the_lead_is_found():
    both = lambda *a, **k: R.together(*judged(*a, **k)); M = 'on the mean over the three datasets'; end = f'; no effect of the number of datasets was established {M}'; b, d = (f'the single {w} is the more accurate one {M}' for w in ('diffusion model', 'regressor'))
    also, open_, not_it = ', by about the lead it also has with separate models', '; whether it also has this lead with separate models, or owes it to the joint training, is not established', '; with separate models it is the '
    assert both(rows(1.0), rows(0.97)) == both(rows(row(1.0, 0.05)), rows(0.97)) == f'{b}{also} (B_1 / D_1: 0.980 [0.970, 0.990]){end}' and both(rows(1.0), rows(1.03), lead=1.03) == f'{d}{also} (B_1 / D_1: 1.030 [1.020, 1.040]){end}'
    for q2, who, other, against in ((0.97, b, 'regressor', 1.02), (1.03, d, 'diffusion model', 0.98)):       # both methods alike
        assert both(rows(1.0), rows(q2), lead=1.0) == f'{who}{open_} (B_1 / D_1: 1.000 [0.990, 1.010]){end}' and both(rows(1.0), rows(q2), lead=against).startswith(f'{who}{not_it}{other} (B_1 / D_1: {against:.3f} ')
    assert both(rows(0.96), rows(0.97)) is None and both(rows(1.0), rows(1.0)) is None and both(rows(1.0, F=0.9, V=1.1), rows(0.97)) is None and both(rows(1.05), rows(0.97)) is None


def test_the_sentences_of_version_P():
    p = lambda q1, q2, s1=1.0: (lambda j, c, s: R.version_p(j, s, c))(*judged(q1, q2, version='P'), judged(s1 if isinstance(s1, dict) else rows(s1), rows(1.0))[0])
    got = p(rows(0.95), rows(0.96)); M = 'on the mean over the three datasets'; head = 'with one network and one set of statistics the diffusion model '; lead = '; with separate models B_1 / D_1 is 0.980 [0.970, 0.990]'
    assert got[:2] == [f'Q1-P: {head}loses less {M}; this is the cost of both together: 0.950 [0.941, 0.960]', f'Q2-P: {head}is more accurate {M}, by 4.0 %: 0.960 [0.950, 0.970]{lead}']
    rest = f'nobody has to accept the handicap of version P, because the reading tells the dataset; without it no difference was established {M}'
    assert got[2] == p(rows(1.05), rows(1.0))[2] == rest and len(p(rows(0.95), rows(1.0), 0.95)) == len(p(rows(1.05), rows(1.0), 1.05)) == 2
    got = p(rows(0.95), rows(1.0), 1.05); assert got[1].startswith('Q2-P: not established') and 'no difference' not in got[2] and got[2].endswith('(version S): ' + judged(rows(1.05), rows(1.0))[0]['Q1']['sentence'])
    got = p(rows(1.05), rows(0.96, F=0.9, V=1.1)); assert got[0].startswith('Q1-P: with one network and one set of statistics the regressor loses less') and got[1].startswith('Q2-P: depends on the dataset') and got[2:] == [rest]
    assert p(rows(1.05), rows(1.04))[1] == f'Q2-P: with one network and one set of statistics the regressor is more accurate {M}, by 3.8 %: 1.040 [1.030, 1.050]{lead}'
    assert p(rows(1.005), rows(1.0))[0] == f'Q1-P: not established {M}: 1.005 [0.995, 1.015]'     # the 3 % sentence speaks of the datasets alone, which version P cannot
    # each by its own 95 % interval, without Holm
    assert judged(rows(row(0.95, 0.05, 0.04)), rows(row(0.95, 0.05, 0.04)), version='P')[0]['Q1']['outcome'] == 'below'


def test_the_sentences_of_Q3():
    assert R.q3(row(1.0)) == 'at most 5 % worse than the switch' and R.q3(row(1.02)) == 'worse, but at most 5 % worse than the switch' and R.q3(row(0.9)) == 'at most 5 % worse than the switch (its interval lies below 1)'
    assert R.q3(row(1.07)) == 'worse than the switch, by more than 5 %' and R.q3(row(1.055)) == 'worse; not established that it is at most 5 % worse than the switch' and R.q3(row(1.03, 0.04)) == 'not established that it is at most 5 % worse than the switch'


def test_datasets_that_disagree_and_a_verdict_of_the_31_bands():
    """D_S / D_1 is 6 % on flowers and - 5 % on HSI-Drive: whatever the mean says, only the rows per dataset are written. On the 31 bands B_S is as good as D_S."""
    effect = lambda k, v, d: log_effect(k, v, d) + (dict(F=0.03, V=-0.08, O=0.0)[d] if k + v == 'DS' else 0.0)
    recs = world(effect, seed=3, effect31=lambda k, v, d: 0.05 if k + v == 'BS' and d == 'O' else 0.0); S = R.collect(recs, frozen()); res = R.report(S, recs); st = res['statements']['S']; lines = R.text(res)
    assert st['Q1']['outcome'] == 'depends' and any(t.strip().startswith('Q1, ') and 'depends on the dataset: flowers 0.9' in t and '(p ' not in t for t in lines)
    at = lines.index(next(t for t in lines if t == f'RATIOS, {R.MEAN}')); ratios = {n: next(t for t in lines[at:] if t.strip().startswith(n)) for n in ('Q1-S', 'B_S / switch')}
    end = lines.index('CONTROL: 300 epochs over 100'); every = [t for t in lines[at:end] if t.strip().startswith('Q1-S')]; assert len(every) == len(R.KEYS) + 1 and not any('mean of the three' in t for t in every)
    main = lines.index(next(t for t in lines if t.strip().startswith('Q1, '))); assert lines[main + 1].strip().startswith('flowers 0.9') and 'mean of the three' not in lines[main + 1] and lines[main + 1].count(' [') == 4
    third = next(t for t in lines if t.strip().startswith('3. ')); assert 'Q1 depends on the dataset' in third and '4. ' in lines[lines.index(third) + 1] and 'mean of the three depends on the dataset' in lines[lines.index(third) + 1]
    assert 'mean of the three' not in ratios['Q1-S'] and 'mean of the three' in ratios['B_S / switch'] and res['statements']['control'] is None
    c = res['comparisons'][R.MEAN]; assert c['Q1-S']['O']['verdict'] == 'below' and c['Q1-S']['O']['on_31_bands']['verdict'] == 'above' and c['Q1-S']['O']['differs_on_31_bands'] and not c['Q1-S']['F']['differs_on_31_bands']
    assert 'on the 31 bands 1.0' in ratios['Q1-S'] and 'another verdict' in ratios['Q1-S']
    assert c['B_S / switch']['O']['differs_on_31_bands'] == (R.q3(c['B_S / switch']['O']) != R.q3(c['B_S / switch']['O']['on_31_bands'])) is True


# ------------------------------------------------------------------------------------------------ the whole report
def test_storage_counts_the_weights_of_the_files(plain, tmp_path, monkeypatch):
    monkeypatch.setattr(R, 'RESULTS_ROOT', str(tmp_path)); (tmp_path / 'runs').mkdir(); (tmp_path / 'cube_mean').mkdir(); size = {}
    for _, r in plain:
        if r.get('group') not in (None, 'classical'):
            p, kind = r['provenance'], r['group'][0]; mode = dict(B='uncond_w3', D='regress_fam')[kind]; w = r['world']
            if not (tmp_path / p['checkpoint']['path']).exists():
                torch.save(dict(meta=dict(mode=mode, base_channels=8)), tmp_path / p['checkpoint']['path'])
            size[kind, w] = 10 * (1 + 'FVOP'.index(w[0])); torch.save(dict(nets=[dict(a=torch.zeros(2, size[kind, w]))] * 4), tmp_path / p['cube_mean']['path'])
    got = R.storage(plain); one = {k: sum(p.numel() for p in build_residual_model(m, 8).parameters()) for k, m in (('B', 'uncond_w3'), ('D', 'regress_fam'))}
    assert got['B_1 (switch)'] == dict(image_networks=3 * one['B'], cube_mean_parts=8 * 60, total=3 * one['B'] + 480) and got['D_S'] == dict(image_networks=one['D'], cube_mean_parts=480, total=one['D'] + 480)
    assert got['B_P'] == dict(image_networks=one['B'], cube_mean_parts=320, total=one['B'] + 320) and len(got) == 6


def write(records, folder_of):
    for n, r in records:
        folder_of(r).mkdir(parents=True, exist_ok=True); (folder_of(r) / f'{n}.json').write_text(json.dumps(r))


def test_the_report_is_written_once_from_the_two_folders(plain, tmp_path, monkeypatch, capsys):
    from scripts.sensor import p6_make_test_cubes as T
    sensor, root, out = tmp_path / 'sensor', tmp_path / 'p6', tmp_path / 'report.json'; write(plain, lambda r: (root if r['set'][0] == 'O' else sensor) / 'eval'); checked = []
    monkeypatch.setattr(R, 'SENSOR_DIR', str(sensor)); monkeypatch.setattr(D6, 'ROOT6', str(root)); monkeypatch.setattr(E, 'check_tree', lambda: checked.append('tree')); monkeypatch.setattr(R, 'check_code', lambda *a: checked.append(a))
    monkeypatch.setattr(T, 'test_files', lambda s, d: ([f'/data/x/{f}' for f in FILES[s]], CLUSTERS[s])); monkeypatch.setattr(D6, 'clean_files', lambda s, d: ['a/Q01/x.mat', 'a/Q06/y.mat'] if s == 'O0' else 1 / 0)
    monkeypatch.setattr(P6, 'frozen', lambda: (frozen()[0], 'another')); monkeypatch.setattr(R, 'storage', lambda r: {'B_S': dict(image_networks=59000000, cube_mean_parts=9000000, total=68000000)}); args = ['--out', str(out), '--data_root', '/data/x']
    with pytest.raises(ValueError, match='on disk'):
        R.main(args)
    monkeypatch.setattr(P6, 'frozen', frozen); R.main(args); res = json.loads(out.read_text()); said = capsys.readouterr().out
    assert checked == ['tree', 'tree', ('abc', CODE)] and res['n_records'] == len(plain) and res['record_git_head'] == 'abc' and res['networks_sha256'] == sha('manifest') and res['monitoring_cubes_only'] is False
    assert not re.search(r'Q\d\d|img\d|ORAL', out.read_text()) and res['picks']['O without the persons of the probe']['device2_30']['n'] == 150 - sum(c in ('Q01', 'Q06') for f in range(3) for c in CLUSTERS[f'O{f}'])
    assert all(t in said for t in ('MAIN STATEMENTS', 'the single diffusion model is the more accurate one on the mean over the three datasets, by', 'VERSION P', 'HOW THIS IS READ', 'the three folds alone then hold the truth', 'RIGHT PICKS', '68.0 M', '8. holds: networks of another dataset')) and res['text'] == said.splitlines()[:-1]
    with pytest.raises(FileExistsError):
        R.main(args)
    # an oral record beside the ones that git tracks, and a label in the text of the report
    monkeypatch.setattr(R, 'NEAR', ('Q01',)); again = ['--out', str(tmp_path / 'b.json'), '--data_root', '/data/x']
    with pytest.raises(ValueError, match='person labels'):
        R.main(again)
    write([x for x in plain if x[1]['set'] == 'O1'][:1], lambda r: sensor / 'eval')
    with pytest.raises(ValueError, match='outside git'):
        R.main(again)
    assert not (tmp_path / 'b.json').exists()


def test_the_chain_on_monitoring_cubes(plain, tmp_path, monkeypatch):
    """--clean: a folder of its own, no manifest, never beside the results."""
    clean = [(n, dict(r, provenance=dict(r['provenance'], cubes='clean', networks_sha256=None))) for n, r in plain]; write(clean, lambda r: tmp_path / 'clean')
    monkeypatch.setattr(D6, 'clean_files', lambda s, d: ['a/Q01/x.mat']); monkeypatch.setattr(R, 'storage', lambda r: {}); monkeypatch.setattr(P6, 'frozen', lambda: 1 / 0)
    with pytest.raises(ValueError, match='needs an --out'):
        R.main(['--clean', str(tmp_path / 'clean')])
    R.main(['--clean', str(tmp_path / 'clean'), '--out', str(tmp_path / 'r.json')]); assert json.loads((tmp_path / 'r.json').read_text())['monitoring_cubes_only'] is True
    write(plain, lambda r: tmp_path / 'test')
    with pytest.raises(ValueError, match='monitoring cubes; the scores'):
        R.main(['--clean', str(tmp_path / 'test'), '--out', str(tmp_path / 's.json')])
