"""The report of section 4 of the Wiener-centred diffusion spec, on synthetic records whose truth is known."""
import copy
import hashlib
import itertools
import json
import re
import subprocess

import numpy as np
import pytest

from scripts.paired_stats import source_image
from scripts.sensor import compare_wiener_diffusion as C
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import spatial_records as N
from scripts.sensor.compare_spatial_baseline import MEAN

CLASSES = [f'P{i:03d}' for i in range(25, 101)]
RUNS_V = [f'S{i:02d}' for i in range(12)]
FILES = {('fresh', 'F'): [f'MatFlower60/Train/{c}/1_{i}.mat' for i, c in enumerate(CLASSES)],
         ('old', 'F'): [f'MatFlower60/Train/P0{i % 24 + 1:02d}/{i // 24}_{i}.mat' for i in range(50)],
         **{(c, 'V'): [f'../HSI-Drive/patches31/{RUNS_V[i % 12]}/{RUNS_V[i % 12]}_{c}{i}-p{i}.mat' for i in range(n)] for c,
            n in (('fresh', 100), ('old', 50))}}
METHODS = {d: C.CLASSICAL + ('B_W',) + C.REGRESSORS[d] for d in N.DOMS}


@pytest.fixture(autouse=True, scope='module')
def three_runs():
    """The cases below are written for three runs per method; the spec's number (ruling 13) is checked in test_queue_wiener_diffusion.py."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(E, 'SEEDS', dict.fromkeys('FV', (42, 43, 44))); yield


def noise(rng, files, dom, method, settings, run_sd, cluster_sd, cube_sd=0.05):
    """{setting: {seed: [n]}} log scores of one method around 0: a cluster effect and a cube effect that its runs share, a run effect, and noise per
    cube, run and setting."""
    keys = [source_image(f) for f in files]; pos = {k: i for i, k in enumerate(sorted(set(keys)))}; at = np.array([pos[k] for k in keys])
    shared = cluster_sd * rng.standard_normal(len(pos))[at] + cube_sd * rng.standard_normal(len(files))
    seeds = (0,) if method in C.CLASSICAL else E.SEEDS[dom]
    run = {s: run_sd * rng.standard_normal() if len(seeds) > 1 else 0.0 for s in seeds}
    return {q: {s: shared + run[s] + 0.01 * rng.standard_normal(len(files)) for s in seeds} for q in settings}


def scores(rng, effect, run_sd=0.02, cubes=('fresh',), doms=('F', 'V'), methods=None, settings=None, metric='rmse_pct', cluster_sd=0.05):
    """Scores with log score = cube difficulty + effect(dom, setting, method) + noise."""
    v = {}
    for c, d in itertools.product(cubes, doms):
        files = FILES[c, d]; base = rng.normal(0.5, 0.5, len(files))
        for m in methods or METHODS[d]:
            for s, runs in noise(rng, files, d, m, settings or E.PRIMARY[d], run_sd, cluster_sd).items():
                v[c, d, s, m, metric] = {k: np.exp(base + effect(d, s, m) + x) for k, x in runs.items()}
    return C.Scores(v, {k: FILES[k] for k in itertools.product(cubes, doms)})


def shift(S, by):
    """Multiplies the scores in S by exp(by(dom, setting, method, metric, j)), j = -1, 0, 1 for the three runs of a network."""
    for (_, d, s, m, q), runs in S.v.items():
        for j, x in enumerate(runs.values()):
            x *= np.exp(by(d, s, m, q, j - 1 if len(runs) > 1 else 0))
    return S


def world(effect=lambda d, s, m: 0.0, seed=0, run_sd=0.01, doms=tuple(N.DOMS)):
    """The complete set of records of section 4 as (file name, record). effect(dom, setting, method): the log score; the CRPS of a Gaussian field around
    an estimate goes by the method's name + ' field'."""
    rng, out = np.random.default_rng(seed), []
    for name, (c, d, s, g) in C.expected_names(doms=doms).items():
        files = FILES[c, d]; kind = 'classical' if g == 'classical' else E.parse_group(g)[0]
        run = (0, 'classical') if g == 'classical' else E.parse_group(g)[::-1]
        ms = (('W', 'W_mix') if s in E.PRIMARY[d] else ('W',)) if g == 'classical' else (kind,) if kind == 'B_W' else (kind, kind + '+cm'); per = {}
        for m in ms:
            r = np.random.default_rng([seed, 'FV'.index(d), run[0], *map(ord, m)]); shift = 0.0 if g == 'classical' else run_sd * r.standard_normal()
            per[m] = {}
            for q in C.expected_metrics(s, m):
                e = effect(d, s, m + ' field' if '_field' in q else m)
                b = np.random.default_rng([seed, len(files), *map(ord, q.replace('_field', '').replace('_moved', ''))]).normal(0.5, 0.4, len(files))
                per[m][q] = [0.9] * len(files) if q.startswith('cov') else np.exp(b + e + shift + 0.03 * rng.standard_normal(len(files))).tolist()
        h = lambda *a: json.dumps(a)
        st = dict(name=s, sigma=len(s) / 100, R_sha256=s, snr_db=30.0, mode='x', sensor_device='device1', scenario_sha=None)
        prov = dict(spatial_prior_sha256=d, sensor_config_sha=d, rho_files_sha256=d, k_rho=8, epoch_rule='select_epoch_clean', git_head='abc',
                    code_sha256={'a.py': 'x'}, networks_sha256=h('frozen', d))
        if g == 'classical':
            prov.update(mixture=dict(path='m.npz', sha256=h(d)))
        else:                                                                              # D_W and D_WA share the parts that are made for device 1
            ck = lambda e: dict(run=E.run_name(d, kind, run[0]), path=f'{e}.pth', epoch=e, sha256=h(d, g, e)); part = kind if kind != 'D_WA' else 'D_W'
            prov.update(checkpoint=ck(50), cube_mean=dict(path='c.pt', sha256=h('cm', d, part, run[0]), options={}))
            prov.update({} if kind == 'B_W' else dict(checkpoint_cm=ck(50 + run[0] % 2)))
        out.append((name, dict(name=name, cubes=c, dom=d, group=g, setting=st, n=len(files), files=files, K=E.K, steps=E.STEPS, per_cube=per,
                               network_calls={m: 1568 if m == 'B_W' else int('D' in m) for m in ms},
                               seconds_per_cube={m: 1.0 for m in ms}, provenance=prov)))
    return out


# ------------------------------------------------------------------------------------------------ the statistics
def test_the_expected_records_are_the_specs():
    names = C.expected_names(); n = {(c, d): sum(k[:2] == (c, d) for k in names.values()) for c in E.TEST_CUBES for d in N.DOMS}
    f, v = (len(E.SEEDS[d]) for d in N.DOMS)
    assert n == {(c, d): dict(F=19 * (1 + 3 * f + f) + 10 * (1 + f), V=5 * (1 + 2 * v + v))[d] for c in E.TEST_CUBES for d in N.DOMS}
    assert C.expected_names(doms=('V',)) == {k: x for k, x in names.items() if x[1] == 'V'}
    assert C.REGRESSORS == dict(F=('D_W', 'D_W+cm', 'D_WA', 'D_WA+cm', 'D_WR', 'D_WR+cm'), V=('D_W', 'D_W+cm', 'D_WA', 'D_WA+cm'))
    assert len(C.MEANS[C.CHANGED]) == 15 and set(C.MEANS[C.CHANGED]) | set(C.MEANS[MEAN]) == set(E.PRIMARY['F'])


def test_planted_effects_are_found():
    """B_W 10 % better than everything on the changed sensors, 4 % worse than D_WA+cm and 8 % better than the rest on device 1."""
    def effect(d, s, m):
        if m == 'B_W':
            return 0.0
        return np.log(1.1 if s in C.MEANS[C.CHANGED] else 0.96 if m == 'D_WA+cm' else 1.08)
    S = scores(np.random.default_rng(1), effect, run_sd=0.004, cluster_sd=0.01); a = lambda d, k, o: S.against('fresh', d, k, o)
    for d in N.DOMS:
        for o in METHODS[d]:
            if o != 'B_W':
                e = a(d, MEAN, o); want = 1 / 0.96 if o == 'D_WA+cm' else 1 / 1.08
                assert e['ratio_lo'] < want < e['ratio_hi'] and e['verdict'] == ('worse' if o == 'D_WA+cm' else 'better'), (d, o, e)
    e = a('F', C.CHANGED, 'D_WR')
    assert e['verdict'] == 'better' and abs(e['ratio'] - 1 / 1.1) < 0.03 and e['df'] < 74 and e['n_clusters'] == 76 and e['p_better'] < 0.05
    assert a('V', MEAN, 'W')['n_clusters'] == 12


@pytest.fixture
def five(monkeypatch):
    """Five runs per method on flowers, three on HSI-Drive."""
    monkeypatch.setattr(E, 'SEEDS', dict(F=(42, 43, 44, 45, 46), V=(42, 43, 44)))


@pytest.mark.parametrize('runs', [3, 5])
def test_no_effect_gives_five_per_cent_false_positives(runs, monkeypatch):
    """Clustered cubes and a seed variance as large as the cubes' own error: neither may be ignored. A one-run opponent, one with a pooled seed variance,
    one that flowers alone have. runs: per method on flowers. The same for the intervals with the dataset's own runs."""
    monkeypatch.setattr(E, 'SEEDS', dict(F=tuple(range(42, 42 + runs)), V=(42, 43, 44)))
    rng, n = np.random.default_rng(2), 1500; hit = {k: 0 for k in ('F W', 'V W', 'F D_W', 'V D_W', 'F D_WR')}; own, naive, better = dict(hit), 0, 0
    for _ in range(n):
        S = scores(rng, lambda d, s, m: 0.0, methods=('W', 'D_W', 'B_W', 'D_WR'), settings=('device1_30',), run_sd=0.015)
        del S.v['fresh', 'V', 'device1_30', 'D_WR', 'rmse_pct']
        for k in hit:
            e = S.against('fresh', k[0], 'device1_30', k[2:]); hit[k] += e['verdict'] != 'undecided'; better += k == 'F D_W' and e['p_better'] < 0.05
            own[k] += e['own_seeds']['verdict'] != 'undecided'
        naive += abs(e['log']) > 1.96 * e['se_cube']
    rate, own = ({k: v / n for k, v in x.items()} for x in (hit, own))
    assert all(0.025 < r < 0.075 for r in rate.values()) and all(0.02 < r < 0.08 for r in own.values()), (rate, own)
    # without the seed variance: far too many; p_better is two-sided, so half the 5 % are on its side
    assert naive / n > (0.10 if runs == 3 else 0.075) and 0.01 < better / n < 0.045


def test_the_margin_of_M4_is_a_claim_that_needs_data():
    """At a true ratio of exactly 1.05 the upper bound is below 1.05 in 2.5 % of the cases; at 1.0 with this much noise mostly."""
    rng = np.random.default_rng(3)
    for truth, lo, hi in ((1.05, 0.005, 0.05), (1.0, 0.8, 1.0)):
        r = np.mean([scores(rng, lambda d, s, m: np.log(truth) if m == 'B_W' else 0.0, methods=('B_W', 'D_W'), settings=('device1_30',),
                            run_sd=0.004).against('fresh', 'F', 'device1_30', 'D_W')['ratio_hi'] < C.MARGIN
                     for _ in range(600)])
        assert lo <= r <= hi, (truth, r)


@pytest.mark.parametrize('runs', [3, 5])
def test_seed_variance_is_pooled_where_both_datasets_have_the_runs(runs, monkeypatch):
    monkeypatch.setattr(E, 'SEEDS', dict(F=tuple(range(42, 42 + runs)), V=(42, 43, 44))); f = runs - 1
    S = scores(np.random.default_rng(4), lambda d, s, m: 0.0)
    assert [S.spread('fresh', k, m, 'rmse_pct')[1] for k,
            m in ((MEAN, 'B_W'), ('device2_30', 'D_WA+cm'), (MEAN, 'D_WR'), (C.CHANGED, 'B_W'), ('shift_1', 'D_W'))] == [f + 2, f + 2, f, f, f]
    assert S.spread('fresh', MEAN, 'W', 'rmse_pct') is None
    v = {d: [np.mean([np.log(S.v['fresh', d, s, 'B_W', 'rmse_pct'][q]).mean() for s in C.MEANS[MEAN]]) for q in E.SEEDS[d]] for d in 'FV'}
    s2 = {d: np.var(x, ddof=1) for d, x in v.items()}
    assert S.spread('fresh', MEAN, 'B_W', 'rmse_pct')[0] == pytest.approx((f * s2['F'] + 2 * s2['V']) / (f + 2))
    assert S.run_sd('fresh', 'V', MEAN)['B_W'] == pytest.approx(100 * np.sqrt(s2['V'])) and set(S.run_sd('fresh', 'F', C.CHANGED)) == {'B_W', *C.REGRESSORS['F']}
    # next to a pooled interval: the one that the dataset gives on its own; with one dataset there is only that one
    for d in 'FV':
        one = C.Scores({k: x for k, x in S.v.items() if k[1] == d}, {('fresh', d): FILES['fresh', d]}); assert one.doms == (d,)
        for o in ('W', 'D_WA+cm') + (('D_WR',) if d == 'F' else ()):
            e, alone = S.against('fresh', d, MEAN, o), one.against('fresh', d, MEAN, o); assert 'own_seeds' not in alone
            assert all(e['own_seeds'][k] == pytest.approx(alone[k]) for k in ('ratio_lo', 'ratio_hi', 'df', 'p_better')) and e['ratio'] == alone['ratio']
            assert e['df'] != e['own_seeds']['df'] and e['depends_on_seed_variance'] == (e['verdict'] != alone['verdict'])
    assert 'own_seeds' not in S.against('fresh', 'F', C.CHANGED, 'D_W') and 'own_seeds' not in S.against('fresh', 'F', 'shift_1', 'W')


def test_scores_of_one_run_are_compared_inside_the_run():
    """M5 (a): draws and Gaussian of the same B_W run share its run effect, which must cancel."""
    rng = np.random.default_rng(5); S = scores(rng, lambda d, s, m: 0.0, run_sd=0.5, methods=('B_W',), settings=E.SCALED, metric='crps_moved')
    for (c, d, s, m, _), runs in list(S.v.items()):
        S.v[c, d, s, m, 'crps_field'] = {k: x * 1.02 * np.exp(0.002 * rng.standard_normal(len(x))) for k, x in runs.items()}
    e = S.against('fresh', 'V', MEAN, 'own_field', 'crps_moved', 'crps_field')
    assert e['verdict'] == 'better' and e['ratio'] == pytest.approx(1 / 1.02, abs=1e-3)


def test_holm():
    a = lambda **p: C.holm(p)
    assert a(M6=0.03, M7=0.001) == dict(M7=0.002, M6=0.03) and a(M6=0.03, M7=0.04) == dict(M6=0.06, M7=0.06)
    assert a(M6=0.7, M7=1.0) == dict(M6=1.0, M7=1.0)


# ------------------------------------------------------------------------------------------------ the statements and their text
def test_statements_on_complete_records():
    best = C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else 0.08)); st = C.statements(best, 'fresh')
    assert all(s['holds'] for s in st.values()) and C.written(st)['headline'].startswith(C.BEST + '.')
    assert {k: len(s['comparisons']) for k, s in st.items() if k != 'fixed'} == {
        'M1': 2, 'M2': 2, 'M3a': 2, 'M3b': 6, 'M4 F': 6, 'M4 V': 4, 'M5a F': 1, 'M5a V': 1, 'M5b F': 6, 'M5b V': 4, 'M6': 2 * (8 + 6), 'M7': 16}
    assert list(st) == [*C.ROWS, 'fixed'] and all(re.search(r' is (at least )?\d+\.\d+ % lower', r) for r in C.written(st)['rows'].values())

    def tie_on_device1(d, s, m):                                                           # 2 % worse than one regressor on the training sensor
        return 0.0 if m == 'B_W' else -0.02 if m == 'D_WA+cm' and s.startswith('device1') else 0.08
    st = C.statements(C.collect(world(tie_on_device1, run_sd=0.002)), 'fresh'); t = C.written(st)
    assert st['M4 V']['holds'] and not st['fixed']['holds'] and st['M3b']['holds'] and t['headline'].startswith(C.SENSOR_CHANGE)
    cm = 'D_WA with the additions B_W has'
    assert re.search(rf'RMSE is at most [12]\.\d % higher \(largest loss against {cm}\)\. B_W is less accurate than {cm} \(1\.0', t['rows']['M4 V'])
    assert re.search(rf'Training sensor, regressors: on flowers 1\.0\d\d \[[^;]*\] \(own runs \[[^;]*\]\) against {cm}; on HSI-Drive 1\.0\d\d', t['headline'])
    st = C.statements(C.collect(world(lambda d, s, m: 0.0 if m in ('B_W', 'D_WR+cm') else 0.08)), 'fresh')
    assert not st['M3b']['holds'] and st['M3a']['holds'] and C.written(st)['headline'] is None and 'not established' in C.written(st)['rows']['M3b']
    # M7 needs each setting and opponent, M6 stays
    one = C.statements(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' or (m == 'D_W' and s == 'states_5_20') else 0.08)), 'fresh')
    assert not one['M7']['holds'] and one['M6']['holds'] and one['M7']['p_holm'] > 0.05
    # one dataset may fail alone
    half = C.statements(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else -0.09 if d == 'V' and m == 'D_W' else 0.08, run_sd=0.002)), 'fresh')
    assert half['M4 F']['holds'] and not half['M4 V']['holds'] and half['M5b F']['holds'] and C.written(half)['headline'] is None
    row = C.written(half)['rows']['M4 V']; assert 'B_W is less accurate than D_W (1.09' in row and 'on average' not in row


def test_a_ratio_below_the_margin_is_not_enough_for_M4():
    """B_W 2 % worse than one regressor whose runs scatter: the ratio lies below 1.05, its upper bound above. Everything else holds."""
    S = shift(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else 0.08, run_sd=0.0)),
              lambda d, s, m, q, j: -0.10 + 0.03 * j if (m, q) == ('D_WA', 'rmse_pct') and s.startswith('device1') else 0.0)
    st = C.statements(S, 'fresh'); t = C.written(st)
    for d in 'FV':
        e = st[f'M4 {d}']['comparisons']['D_WA']; assert e['ratio'] < 1.03 and e['ratio_hi'] > 1.06 and e['verdict'] == 'undecided'
        assert not st[f'M4 {d}']['holds'] and 'not established that B_W is at most 5 %' in t['rows'][f'M4 {d}'] and 'on average' not in t['rows'][f'M4 {d}']
    assert all(st[k]['holds'] for k in ('M1', 'M2', 'M3a', 'M3b')) and not st['fixed']['holds'] and t['headline'] is None


def test_the_size_is_that_of_the_smallest_gain():
    """B_W is 8 % better than one regressor whose runs scatter (the highest upper bound) and 6 % better than another that does not (the smallest gain)."""
    S = shift(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else 0.12, run_sd=0.0)),
              lambda d, s, m, q, j: {'D_WA+cm': -0.04 + 0.02 * j, 'D_W': -0.06}.get(m, 0.0))
    st = C.statements(S, 'fresh'); t = C.written(st); assert all(s['holds'] for s in st.values())
    for k in ('M3b', 'M4 F', 'M4 V', 'M5b F', 'M5b V'):
        q = st[k]['comparisons']; lo, hi = q['D_W'], q['D_WA+cm']; assert lo['ratio'] > hi['ratio'] + 0.01
        assert lo['ratio_hi'] < hi['ratio_hi'] == max(e['ratio_hi'] for e in q.values())
        assert f"at least {100 * (1 - lo['ratio']):.1f} % lower (smallest gain against D_W)" in t['rows'][k]
        assert k[:2] == 'M5' or f'{C.both(hi)} against D_WA with the additions B_W has, largest ratio {C.both(lo)} against D_W' in t['headline']
    assert t['headline'].count('largest ratio ') == 3 + sum(max(q, key=lambda o: q[o]['ratio']) != max(q, key=lambda o: q[o]['ratio_hi'])
                                                            for q in (st[k]['comparisons'] for k in ('M1', 'M2', 'M3a')))
    # M4 may hold without a win: then the size may not sound like one
    S = shift(S, lambda d, s, m, q, j: -0.055 + 0.01 * j if m == 'D_W' and s.startswith('device1') else 0.0); st = C.statements(S, 'fresh')
    assert st['M4 F']['holds'] and not st['fixed']['holds'] and st['M4 F']['comparisons']['D_W']['ratio'] < 1
    row, e = C.written(st)['rows']['M4 F'], st['M4 F']['comparisons']['D_W']; assert e['verdict'] == 'undecided' and '% lower' not in row and 'smallest gain' not in row
    assert f"; the largest estimated ratio is {e['ratio']:.3f}, against D_W, where it is undecided which of the two is more accurate." in row
    assert f'Undecided, because the interval holds 1, against: D_W ({C.show(e)}).' in row and 'Undecided' not in C.written(st)['rows']['M3b']
    # the largest ratio may be a win while the runs of another opponent scatter too much for one
    S = shift(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else 0.12, run_sd=0.0)), lambda d, s, m, q, j: {'D_WA+cm': -0.07 + 0.06 * j, 'D_W': -0.08}.get(m, 0.0))
    st = C.statements(S, 'fresh'); q = st['M4 F']['comparisons']; assert q['D_W']['verdict'] == 'better' and q['D_WA+cm']['verdict'] == 'undecided'
    assert C.size('M4 F', q, 'D_W').endswith('(smallest gain against D_W), but not every interval lies below 1')


def test_a_lower_crps_is_not_called_a_better_description():
    """Only M5 (a) compares two descriptions of one error. In M5 (b) and M6 the RMSE ratio of the same pair, not its CRPS ratio, stands next to the CRPS."""
    gain = lambda d, s, m: 0.0 if m == 'B_W' else 0.10 if 'field' in m or m in C.CLASSICAL else 0.03 if d == 'F' else 0.05
    for effect, holds in ((gain, True), (lambda d, s, m: 0.0, False)):
        S = C.collect(world(effect, run_sd=0.002)); st = C.statements(S, 'fresh'); rows = C.written(st)['rows']
        assert [k for k, r in rows.items() if 'describe' in r] == ['M5a F', 'M5a V'] and all(st[k]['holds'] == holds for k in ('M5b F', 'M5b V', 'M6'))
        for k in ('M5b F', 'M5b V', 'M6'):
            assert 'the draws of B_W have a lower CRPS than ' in rows[k] and re.search(r'; this includes the difference in accuracy \(RMSE ratio ', rows[k])
            for o, e in st[k]['comparisons'].items():
                d, name = o[0] if k == 'M6' else k[-1], o.split()[-1]
                rmse = S.against('fresh', d, MEAN, name, f'rmse_{o.split()[1]}' if k == 'M6' else 'rmse_pct')['ratio']
                assert e['rmse_ratio'] == rmse and f'{C.said(name)}: {C.both(e)}, RMSE ratio {rmse:.3f}' in rows[k]
        assert not any('rmse_ratio' in e for k in ('M1', 'M4 F', 'M5a F', 'M7') for e in st[k]['comparisons'].values()) and 'accuracy (' not in rows['M5a F']
    st = C.statements(C.collect(world(gain, run_sd=0.002)), 'fresh'); q = st['M5b V']['comparisons']; o = max(q, key=lambda x: q[x]['ratio'])
    assert abs(q[o]['ratio'] - np.exp(-0.10)) < 0.01 and abs(q[o]['rmse_ratio'] - np.exp(-0.05)) < 0.01
    assert f"accuracy (RMSE ratio {q[o]['rmse_ratio']:.3f} against {C.said(o)})" in C.written(st)['rows']['M5b V']
    q = st['M6']['comparisons']; o = max(q, key=lambda x: q[x]['ratio'])
    assert f"accuracy (RMSE ratio of the block means {q[o]['rmse_ratio']:.3f} against {C.said(o)})" in C.written(st)['rows']['M6']


def test_the_sensors_on_which_B_W_loses_are_named():
    """B_W wins by far on 5 of the 15 changed sensors and loses a little on the other 10: the mean holds, and the row and the headline name the 10."""
    far = ('device2_30', 'states_5_40', 'states_5_20', 'states_10_40', 'states_10_20')
    st = C.statements(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else 0.15 if s in far else -0.05 if s in C.MEANS[C.CHANGED] else 0.1 * (m in C.CLASSICAL), run_sd=0.002)), 'fresh'); t = C.written(st)
    assert st['M3b']['holds'] and t['headline'].startswith('On flowers, one diffusion prior is on average over 15 changed sensors the better choice')
    for x in (t['headline'], t['rows']['M3a'], t['rows']['M3b']):
        assert 'more accurate than every one of these opponents on 5, less accurate than at least one on 10 (blend with 25 % of device 2, ' in x and 'shift by 4 bands' in x and '15 states at 20 dB' in x
        assert 'single 95 % intervals, not corrected for their number' in x and '5 states at 20 dB' not in x.split('at least one on 10 (')[1].split(')')[0].replace('15 states at 20 dB', '')
    assert set(C.SENSOR) == set(C.MEANS[C.CHANGED]) and 'taken singly' not in t['rows']['M4 F']


def test_the_field_around_its_own_estimate_decides_M5a_alone():
    """M6 and its p value come from the registered opponents; the comparison that ruling 6 does not ask for is only reported."""
    st = {x: C.statements(C.collect(world(lambda d, s, m, x=x: 0.0 if m == 'B_W' else x if m == 'B_W field' else 0.08)), 'fresh') for x in (0.0, 0.08)}
    a, b = st[0.0], st[0.08]; assert not a['M5a F']['holds'] and not a['M5a V']['holds'] and a['M5b F']['holds'] and a['M5b V']['holds'] and b['M5a F']['holds']
    assert a['M6']['holds'] and a['M6']['p_holm'] == b['M6']['p_holm'] and a['M6']['comparisons'] == b['M6']['comparisons']
    assert set(a['M6']['not_judged']) == {f'{d} {n}x{n} own_field' for d in 'FV' for n in (8, 16)} and not any('own_field' in k for k in a['M6']['comparisons'])
    assert {e['verdict'] for e in b['M6']['not_judged'].values()} == {'better'} != {e['verdict'] for e in a['M6']['not_judged'].values()}
    assert re.search(r"Holm p \S+; not judged: \(flowers, 8 x 8 blocks\) a Gaussian field around B_W's own estimate: [01]\.\d\d\d \[", C.written(a)['rows']['M6'])


def test_a_verdict_that_depends_on_the_seed_variance_is_marked():
    """The runs of flowers agree, those of HSI-Drive scatter by 2 %. Pooled, a gain of 2 % on flowers is lost that the runs of flowers alone show, and one
    of 4 % on HSI-Drive is found that its own runs do not show."""
    st = {}
    for gain in (0.019, 0.04):
        S = C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else gain, run_sd=0.0))
        st[gain] = C.statements(shift(S, lambda d, s, m, q, j: (0.0004 if d == 'F' else 0.02) * j), 'fresh')
    a, b = st.values(); t, u = C.written(a), C.written(b); own = "With the seed variance of the dataset's own runs: "
    e = a['M4 F']['comparisons']['D_W']; assert e['verdict'] == 'undecided' and e['own_seeds']['verdict'] == 'better'    # not what M4 asks for
    assert a['M4 F']['holds'] and not a['M4 F']['depends_on_seed_variance'] and not e['depends_on_seed_variance'] and own not in t['rows']['M4 F']
    assert not a['M1']['holds'] and a['M1']['depends_on_seed_variance'] and own + 'this would hold; against W: better' in t['rows']['M1']
    assert b['M2']['holds'] and b['M2']['depends_on_seed_variance'] and own + 'this would not hold; against W: undecided' in u['rows']['M2']
    assert b['M6']['holds'] and b['M6']['p_holm'] < 0.05 < b['M6']['p_holm_own_seeds'] and own + 'this would not hold (Holm p 0.' in u['rows']['M6']
    assert b['fixed']['depends_on_seed_variance'] and u['headline'].startswith(C.BEST) and re.search(
        r'own runs no headline would be written: on HSI-Drive against W: undecided; .*; on HSI-Drive against D_WA: undecided; [^;]*\.$', u['headline'])
    assert not any(s['depends_on_seed_variance'] for s in (b['M1'], b['M3a'], b['M3b'])) and own not in u['rows']['M1'] + u['rows']['M3b']
    # the interval with the dataset's own runs stands next to every pooled one, whether or not a verdict depends on it
    for x, y in ((a, t), (b, u)):
        for k, o in ((k, o) for k in C.ROWS for o in x[k]['comparisons']):
            e = x[k]['comparisons'][o]; two = 'own_seeds' in e; assert two == (k not in ('M3a', 'M3b', 'M7'))
            text = f"{C.said(o.split()[-1])}: {C.show(e)}" + (f" (own runs [{e['own_seeds']['ratio_lo']:.3f}, {e['own_seeds']['ratio_hi']:.3f}])" if two else '')
            assert text in y['rows'][k] and (C.OWN_RUNS in y['rows'][k]) == two


def test_the_mark_of_M4_is_about_its_margin():
    """B_W is 1 % worse than a regressor on HSI-Drive, whose runs scatter: pooled, the upper bound is below 1.05, with its own runs above."""
    S = shift(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' else 0.12, run_sd=0.0)),
              lambda d, s, m, q, j: (-0.13 + 0.02 * j if d == 'V' else 0.0004 * j) if m == 'D_WA' and s.startswith('device1') else 0.0)
    st = C.statements(S, 'fresh'); t = C.written(st); e = st['M4 V']['comparisons']['D_WA']; row = t['rows']['M4 V']
    assert e['verdict'] == e['own_seeds']['verdict'] == 'undecided' and e['ratio_hi'] < C.MARGIN < e['own_seeds']['ratio_hi'] and e['depends_on_seed_variance']
    assert st['M4 V']['holds'] and st['M4 V']['depends_on_seed_variance'] and not st['M4 F']['depends_on_seed_variance']
    assert row.endswith("With the seed variance of the dataset's own runs: this would not hold; against D_WA: upper bound not below 1.05.") and C.both(e) in row
    assert t['headline'].startswith(C.SENSOR_CHANGE) and t['headline'].endswith('no headline would be written: on HSI-Drive against D_WA: upper bound not below 1.05.')
    # the comparisons outside the statements keep the mark of their own verdict
    assert not S.against('fresh', 'V', MEAN, 'D_WA')['depends_on_seed_variance']


def test_the_text_says_what_the_seed_variance_would_turn_over():
    h = {k: True for k in (*C.ROWS, 'fixed')}; own = "With the seed variance of the dataset's own runs"
    t = C.text(h, None, {'M1'}); assert t['rows']['M1'].endswith(f'{own}: this would not hold.') and own not in t['rows']['M2']
    assert t['headline'].endswith("own runs no headline would be written.") and C.text(dict(h, M2=False), None, {'M2'})['headline'] is None
    assert C.text(dict(h, M2=False), None, {'M2'})['rows']['M2'].endswith(f'{own}: this would hold.')
    for fixed in (True, False):
        t = C.text(dict(h, fixed=fixed), None, {'fixed'})['headline']; assert t.startswith(C.BEST if fixed else C.SENSOR_CHANGE) and 'the other headline' in t
    assert 'own runs' not in C.text(h, None, {'M6', 'M5a F'})['headline']


def test_no_effect_is_never_called_a_tie():
    t = C.written(C.statements(C.collect(world()), 'fresh')); assert t['headline'] is None
    assert sum('not established that' in r for r in t['rows'].values()) >= 7


FORBIDDEN = re.compile(r'as good|as well|equal|equivalen|same accuracy|comparable|no difference|on par|tie\b|match|\bor better|behind|regressor is within', re.I)
CODE_NAME = re.compile(r'\b(?!B_W\b|W_mix\b|D_WA?R?\b)\w+_\w+|\+cm|\d+x\d+')            # own_field, states_5_40, 8x8


def test_the_text_for_every_combination():
    keys = (*C.ROWS, 'fixed'); say = {k: dict(size=f'; size {k}', numbers=f'numbers {k}', hardest=f'hardest {k}') for k in C.ROWS}; crps = ('M5b F', 'M5b V', 'M6')
    say['M4 F']['worse'] = 'X (1.02 [1.01, 1.03])'
    assert keys == ('M1', 'M2', 'M3a', 'M3b', 'M4 F', 'M4 V', 'M5a F', 'M5b F', 'M5a V', 'M5b V', 'M6', 'M7', 'fixed')
    for bits in itertools.product((False, True), repeat=len(keys)):
        h = dict(zip(keys, bits))
        if h['fixed'] and not (h['M4 F'] and h['M4 V']):
            with pytest.raises(ValueError):
                C.text(h)
            continue
        t = C.text(h, say); main = all(h[k] for k in C.HEAD); head = t['headline']; whole = json.dumps(t)
        assert (head is None) == (not main) and not FORBIDDEN.search(whole) and not CODE_NAME.search(whole)
        assert (C.BEST in whole) == (main and h['fixed']) and (C.SENSOR_CHANGE in whole) == (main and not h['fixed'])
        if main:
            assert [k for k in C.ROWS if f'hardest {k}' in head] == list(C.HEAD if h['fixed'] else C.HEAD[2:])
            assert 'on flowers only: classical methods, hardest M3a; regressors (among them D_WR, trained for many sensors), hardest M3b.' in head
            assert 'regressors: on flowers hardest M4 F; on HSI-Drive hardest M4 V.' in head
            assert h['fixed'] or head.startswith('On flowers, ') and 'at most 5 % less accurate than every regressor, on both datasets' in head
        assert set(t['rows']) == set(C.ROWS) and all(('not established that' in r) == (not h[k]) for k, r in t['rows'].items())
        assert all((f'size {k}' in r) == h[k] and f' numbers {k}.' in r and ('B_W is less accurate than X' in r) == (k == 'M4 F') for k, r in t['rows'].items())
        assert all(('includes the difference in accuracy' in r) == ('a lower CRPS' in r) == (k in crps) for k, r in t['rows'].items())
        assert all(t['rows'][k].startswith('Flowers, ') for k in ('M1', 'M3a', 'M3b', 'M4 F', 'M5a F', 'M5b F')) and 'flowers' in t['rows']['M7']
        assert all(t['rows'][k].startswith('HSI-Drive, ') for k in ('M2', 'M4 V', 'M5a V', 'M5b V')) and 'both datasets' in t['rows']['M6']
        assert all('Secondary' in t['rows'][k] for k in ('M6', 'M7')) and 'D_WR' in t['rows']['M3b']


@pytest.mark.parametrize('effect', [lambda d, s, m: 0.0 if m == 'B_W' else 0.08, lambda d, s, m: 0.0, lambda d, s, m: 0.0 if m == 'B_W' else -0.08,
                                    lambda d, s, m: 0.0 if m == 'B_W' else 0.02 if s.startswith('device1') and m[0] == 'D' else 0.08])
def test_no_code_name_and_no_tie_in_any_sentence(effect):
    st = C.statements(C.collect(world(effect, run_sd=0.02)), 'fresh'); t = C.written(st); whole = json.dumps(t)
    assert not CODE_NAME.search(whole) and not FORBIDDEN.search(whole) and 'cube-mean' not in whole and whole.count('with the additions B_W has') > 20
    for k, s in st.items():                                                                  # every opponent stays in its row, with ratio and interval
        assert all(f'{C.said(o.split()[-1])}: {C.show(e)}' in t['rows'][k] for o, e in {**s.get('comparisons', {}), **s.get('not_judged', {})}.items())


# ------------------------------------------------------------------------------------------------ one dataset, another number of runs
@pytest.mark.parametrize('dom,rows', [('F', ('M1', 'M3a', 'M3b', 'M4 F', 'M5a F', 'M5b F', 'M7')), ('V', ('M2', 'M4 V', 'M5a V', 'M5b V'))])
def test_a_report_of_one_dataset(dom, rows):
    recs = world(lambda d, s, m: 0.0 if m == 'B_W' else 0.08, doms=(dom,)); S = C.collect(recs, {k: f for k, f in FILES.items() if k[1] == dom}, (dom,))
    res = C.report(S, [r for _, r in recs]); t = res['text']; json.dumps(res); other = dict(F='HSI-Drive', V='lowers')[dom]
    assert t['headline'] is None and tuple(t['rows']) == rows and set(res['statements']) == {*rows, 'fixed'} and res['datasets'] == (dom,)
    assert all(res['statements'][k]['holds'] and not re.search(f'not established|{other}|both datasets', t['rows'][k]) for k in rows)
    assert not any(s['depends_on_seed_variance'] for s in res['statements'].values()) and 'own_seeds' not in json.dumps(res)
    assert ('without_the_five_classes' in res) == (dom == 'F') and all(k.split()[1] == dom for q in ('comparisons', 'table', 'uncertainty', 'run_sd') for k in res[q])
    assert f'{len(E.SEEDS[dom]) - 1} df' in C.readings((dom,))[0] and 'no headline' in C.readings((dom,))[0]
    what = [r for r in C.readings((dom,)) if '"with the additions B_W has"' in r]; calls = dict(F='8 on flowers)', V='2 on HSI-Drive; D_W, trained without turns, is not averaged on HSI-Drive')[dom]
    assert len(what) == 1 and f'(network calls: {calls}' in what[0]
    if dom == 'F':                                                                         # the family of ruling 6 stays two
        s = res['statements']['M7']; assert s['p_holm'] == pytest.approx(min(1.0, 2 * max(e['p_better'] for e in s['comparisons'].values())))
    with pytest.raises(ValueError, match='missing'):
        C.collect(recs)
    with pytest.raises(ValueError, match='not part of section 4'):
        C.collect(world(), None, (dom,))


def test_five_runs_on_flowers(five):
    recs = world(lambda d, s, m: 0.0 if m == 'B_W' else 0.08); S = C.collect(recs, FILES); st = C.statements(S, 'fresh')
    assert len(recs) == len(C.expected_names()) == 2 * (19 * 21 + 10 * 6 + 5 * 10) and all(s['holds'] for s in st.values())
    q = {k: st[k]['comparisons'] for k in ('M3b', 'M4 F', 'M4 V')}
    assert [q['M3b']['D_WR']['runs'], q['M4 F']['D_W']['runs'], q['M4 V']['D_W']['runs']] == [[5, 5], [5, 5], [3, 3]]
    assert '5 on flowers, 3 on HSI-Drive' in C.readings(S.doms)[0] and '(6 df)' in C.readings(S.doms)[0] and '(4 and 2 df)' in C.readings(S.doms)[0]
    assert C.table(S, [r for _, r in recs])['fresh F shift_1']['D_WR']['runs'] == 5
    with pytest.raises(ValueError, match='missing'):                                         # three runs do for HSI-Drive only
        C.collect([(n, r) for n, r in recs if not r['group'].endswith(('_s45', '_s46'))])


def test_the_five_classes_are_left_out_of_M1_and_M3():
    def effect(d, s, m):
        return 0.0 if m == 'B_W' else 0.08
    recs = world(effect); near = np.array([any(f'/{c}/' in f for c in C.NEAR) for f in FILES['fresh', 'F']]); assert near.sum() == 5
    for _, r in recs:                                                                       # B_W is ten times worse on the five classes
        if r['cubes'] == 'fresh' and r['dom'] == 'F' and r['group'].startswith('B_W'):
            r['per_cube']['B_W']['rmse_pct'] = np.where(near, 10.0, 1.0) * r['per_cube']['B_W']['rmse_pct']
            r['per_cube']['B_W']['rmse_pct'] = r['per_cube']['B_W']['rmse_pct'].tolist()
    res = C.report(C.collect(recs), [r for _, r in recs]); w = res['without_the_five_classes']
    assert w['n'] == 71 and set(w['statements']) == {'M1', 'M3a', 'M3b'} and all(s['holds'] for s in w['statements'].values())
    assert not res['statements']['M1']['holds'] and len(res['text']['beside']) == 2 and 'M1 holds, hardest opponent W' in res['text']['beside'][1]
    assert 'There the outcome of ' in res['text']['beside'][0] and '; M3a holds, ' in res['text']['beside'][0] and 'M2' not in res['text']['beside'][0]
    assert w['statements']['M1']['comparisons']['W']['n'] == 71 and res['statements_old_cubes']['M1']['holds']


# ------------------------------------------------------------------------------------------------ the records
@pytest.fixture(scope='module')
def complete():
    return world()


def pick(recs, **want):
    return next(i for i, (_, r) in enumerate(recs) if all((r['setting']['name'] if k == 'setting' else r[k]) == v for k, v in want.items()))


def every(recs, which, change):
    """Changes the provenance of all flower records of a group, or of all records of a dataset."""
    for _, r in recs:
        if which in (r['dom'], r['group'] if r['dom'] == 'F' else None):
            change(r['provenance'])


@pytest.mark.parametrize('damage,message', [
    (lambda R, i: R.pop(i), 'missing'),
    (lambda R, i: R.append((R[i][0], copy.deepcopy(R[i][1]))), 'second record'),
    (lambda R, i: R.append((R[i][0] + '_copy', copy.deepcopy(R[i][1]))), 'second record'),
    (lambda R, i: R.append(('p5_fresh_F_poisson_30_classical',
                            dict(copy.deepcopy(R[i][1]), name='p5_fresh_F_poisson_30_classical', group='classical',
                                 setting=dict(R[i][1]['setting'], name='poisson_30')))), 'not part'),
    (lambda R, i: R.append(('p5_fresh_F_device1_60_B_W_s99',
                            dict(copy.deepcopy(R[i][1]), name='p5_fresh_F_device1_60_B_W_s99', group='B_W_s99',
                                 setting=dict(R[i][1]['setting'], name='device1_60')))), 'not part'),
    (lambda R, i: R[i][1]['setting'].update(sigma=0.5), 'noise level'),
    (lambda R, i: R[i][1]['setting'].update(R_sha256='other'), 'noise level'),
    (lambda R, i: R[i][1].update(files=R[i][1]['files'][::-1]), 'files'),
    (lambda R, i: R[i][1].update(files=R[i][1]['files'][:-1] + ['MatFlower60/Train/P099/7_7.mat']), 'files'),
    (lambda R, i: R[i][1].update(K=8), 'K = 32'),
    (lambda R, i: R[i][1]['provenance'].update(epoch_rule='given'), 'epoch rule'),
    (lambda R, i: R[i][1]['provenance']['checkpoint'].update(sha256='another epoch'), 'networks'),
    (lambda R, i: R[i][1]['per_cube']['B_W']['rmse_pct'].__setitem__(3, float('nan')), 'positive finite'),
    (lambda R, i: R[i][1]['per_cube']['B_W'].pop('crps_moved'), 'crps_moved'),
    (lambda R, i: R[i][1]['per_cube'].update(B_W2={}), 'methods'),
    (lambda R, i: R[i][1]['provenance'].update(code_sha256={'a.py': 'y'}), 'version of'),
    (lambda R, i: every(R, 'V', lambda p: p.update(git_head='abd')), 'commit'),
    (lambda R, i: R[i][1]['provenance'].update(networks_sha256='another list'), 'list of frozen networks'),
    (lambda R, i: every(R, 'B_W_s43', lambda p: p['checkpoint'].update(run='uncond_w_flower_s43_b64')), 'checkpoint is of another run'),
    (lambda R, i: every(R, 'D_WR_s43', lambda p: p['checkpoint'].update(run=E.run_name('F', 'D_W', 43))), 'checkpoint is of another run'),
    (lambda R, i: every(R, 'D_WA_s43', lambda p: p['checkpoint_cm'].update(run=E.run_name('F', 'D_WA', 42))), 'checkpoint_cm is of another run'),
    (lambda R, i: every(R, 'D_W_s43', lambda p: p.pop('checkpoint_cm')), 'checkpoint_cm'),
    (lambda R, i: [every(R, g, lambda p: p['checkpoint'].update(sha256='one file')) for g in ('B_W_s42', 'B_W_s43')], 'several runs'),
    (lambda R, i: [every(R, g, lambda p: p['checkpoint_cm'].update(sha256='one file')) for g in ('D_W_s42', 'D_W_s43')], 'several runs'),
    (lambda R, i: [every(R, g, lambda p: p['cube_mean'].update(sha256='one file')) for g in ('B_W_s42', 'B_W_s44')], 'several runs'),
    (lambda R, i: [every(R, g, lambda p: p['cube_mean'].update(sha256='one file')) for g in ('D_WR_s42', 'D_WR_s43')], 'several runs')])
def test_bad_records_are_refused(complete, damage, message):
    R = copy.deepcopy(complete); damage(R, pick(R, cubes='fresh', dom='F', setting='device1_40', group='B_W_s43'))
    with pytest.raises((ValueError, KeyError), match=message):
        C.collect(R, FILES)


def test_other_cubes_than_the_lists_are_refused(complete):
    R = copy.deepcopy(complete); R[5][1]['provenance']['code_sha256']['imported_later.py'] = 'z'; C.collect(R, FILES)
    with pytest.raises(ValueError, match='listed cubes'):
        C.collect(complete, {**FILES, ('fresh', 'V'): FILES['fresh', 'V'][::-1]})


def test_the_code_of_the_records_is_that_of_their_commit():
    git = lambda *a: subprocess.run(['git', '-C', C.REPO, *a], capture_output=True).stdout; path = 'scripts/sensor/compare_wiener_diffusion.py'
    new, old = (git('log', '--format=%H', '-2', '--', path).decode().split() + [None, None])[:2]
    if old is None:
        pytest.skip('needs the history of the repository')
    sha = {c: {f: hashlib.sha256(git('show', f'{c}:{f}')).hexdigest() for f in (path, 'scripts/paired_stats.py')} for c in (new, old)}
    for c in (new, old, new[:10]):                                                          # whatever the files on disk are now
        C.check_code(c, sha[old if c == old else new])
    for code in (sha[old], dict(sha[new], **{path: 'x'}), {path[1:]: sha[new][path]}):       # another version, a changed file, one the commit lacks
        with pytest.raises(ValueError, match='other code than that of the commit .*compare_wiener_diffusion'):
            C.check_code(new, code)
    for c in (None, '', 'HEAD', '0' * 40, git('rev-parse', f'{new}:{path}').decode().strip()):                                   # the last: a file, no commit
        with pytest.raises(ValueError, match='does not know'):
            C.check_code(c, sha[new])


def test_the_report_is_written_once_and_holds_every_setting(complete, tmp_path, monkeypatch, capsys):
    ev = tmp_path / 'eval'; ev.mkdir()
    for name, r in complete:
        (ev / f'{name}.json').write_text(json.dumps(r))
    (ev / 'w_F_on_F_device1_60.json').write_text('not a record of section 4')
    monkeypatch.setattr(E, 'test_files', lambda c, d, root: [f'{root}/{f}' for f in FILES[c, d]])
    monkeypatch.setattr(C, 'frozen_networks', lambda d: ({}, 'another')); monkeypatch.setattr(E, 'check_tree', lambda: checked.append('tree'))
    out, pilot, checked = str(tmp_path / 'report.json'), tmp_path / 'pilot.json', []
    args = ['--eval_dir', str(ev), '--out', out, '--data_root', '/data/root', '--pilot', str(pilot)]
    for gate, message in (([], 'opened on no dataset'), (['V'], 'not part of section 4'), (['F', 'V'], 'the commit abc, which'), (['F', 'V'], 'than the one on disk')):
        pilot.write_text(json.dumps(dict(gate=gate)))
        if 'disk' in message:
            monkeypatch.setattr(C, 'check_code', lambda *a: checked.append(a))
        with pytest.raises(ValueError, match=message):
            C.main(args)
    monkeypatch.setattr(C, 'frozen_networks', lambda d: ({}, json.dumps(['frozen', d]))); C.main(args); res = json.load(open(out))
    assert [c for c in checked if c != 'tree'] == [('abc', {'a.py': 'x'})] * 2 and checked.count('tree') == 5
    with pytest.raises(FileExistsError):
        C.main(args)
    for c in E.TEST_CUBES:
        for d in N.DOMS:
            for s in E.PRIMARY[d]:
                q = res['comparisons'][f'{c} {d} {s}']
                assert set(q) == set(C.CLASSICAL + C.REGRESSORS[d]) and sum(map(len, res['wins_and_losses'][f'{c} {d} {s}'].values())) == len(q)
                row = res['table'][f'{c} {d} {s}']['B_W']; assert row['network_calls'] == 1568 and row['seconds_per_cube'] == 1.0
                assert row['runs'] == len(E.SEEDS[d]) and set(res['run_sd'][f'{c} {d} {s}']) == {'B_W', *C.REGRESSORS[d]}
    assert res['n_records'] == len(complete) and res['readings'] == list(C.readings(('F', 'V'))) and re.search('M7: .*\nThe old cubes, .* the same.\nWithout the five classes ', capsys.readouterr().out)
    assert res['record_code_sha256'] == {'a.py': 'x'} and set(res['networks_sha256']) == set(res['datasets']) == {'F', 'V'} and len(res['limits']) == 6 and res['gpus'] == []
    assert res['runs']['F D_W_s43']['checkpoint_cm']['epoch'] == 51 and 'checkpoint_cm' not in res['runs']['F B_W_s43']
