"""The report of section 4 of the Wiener-centred diffusion spec, on synthetic records whose truth is known."""
import copy
import itertools
import json
import re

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


def noise(rng, files, method, settings, run_sd, cluster_sd, cube_sd=0.05):
    """{setting: {seed: [n]}} log scores of one method around 0: a cluster effect and a cube effect that its runs share, a run effect, and noise per
    cube, run and setting."""
    keys = [source_image(f) for f in files]; pos = {k: i for i, k in enumerate(sorted(set(keys)))}; at = np.array([pos[k] for k in keys])
    shared = cluster_sd * rng.standard_normal(len(pos))[at] + cube_sd * rng.standard_normal(len(files))
    seeds = (0,) if method in C.CLASSICAL else E.SEEDS
    run = {s: run_sd * rng.standard_normal() if len(seeds) > 1 else 0.0 for s in seeds}
    return {q: {s: shared + run[s] + 0.01 * rng.standard_normal(len(files)) for s in seeds} for q in settings}


def scores(rng, effect, run_sd=0.02, cubes=('fresh',), doms=('F', 'V'), methods=None, settings=None, metric='rmse_pct', cluster_sd=0.05):
    """Scores with log score = cube difficulty + effect(dom, setting, method) + noise."""
    v = {}
    for c, d in itertools.product(cubes, doms):
        files = FILES[c, d]; base = rng.normal(0.5, 0.5, len(files))
        for m in methods or METHODS[d]:
            for s, runs in noise(rng, files, m, settings or E.PRIMARY[d], run_sd, cluster_sd).items():
                v[c, d, s, m, metric] = {k: np.exp(base + effect(d, s, m) + x) for k, x in runs.items()}
    return C.Scores(v, {k: FILES[k] for k in itertools.product(cubes, doms)})


def world(effect=lambda d, s, m: 0.0, seed=0, run_sd=0.01):
    """The complete set of records of section 4 as (file name, record). effect(dom, setting, method): the log score; the CRPS of a Gaussian field around
    an estimate goes by the method's name + ' field'."""
    rng, out = np.random.default_rng(seed), []
    for name, (c, d, s, g) in C.expected_names().items():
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
                    code_sha256={})
        prov.update(dict(mixture=dict(sha256=h(d))) if g == 'classical' else dict(checkpoint=dict(sha256=h(d, g), epoch=50),
                                                                                  cube_mean=dict(sha256=h('cm', d, g))))
        out.append((name, dict(name=name, cubes=c, dom=d, group=g, setting=st, n=len(files), files=files, K=E.K, steps=E.STEPS, per_cube=per,
                               network_calls={m: 1568 if m == 'B_W' else int('D' in m) for m in ms},
                               seconds_per_cube={m: 1.0 for m in ms}, provenance=prov)))
    return out


# ------------------------------------------------------------------------------------------------ the statistics
def test_the_expected_records_are_the_specs():
    names = C.expected_names(); n = {(c, d): sum(k[:2] == (c, d) for k in names.values()) for c in E.TEST_CUBES for d in N.DOMS}
    assert n == {(c, d): dict(F=19 * (1 + 9 + 3) + 10 * 4, V=5 * (1 + 6 + 3))[d] for c in E.TEST_CUBES for d in N.DOMS}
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


def test_no_effect_gives_five_per_cent_false_positives():
    """Clustered cubes and a seed variance as large as the cubes' own error: neither may be ignored. A one-run opponent, one with 4 df, one that
    flowers alone have (2 df)."""
    rng, n = np.random.default_rng(2), 1500; hit = {k: 0 for k in ('F W', 'V W', 'F D_W', 'V D_W', 'F D_WR')}; naive, better = 0, 0
    for _ in range(n):
        S = scores(rng, lambda d, s, m: 0.0, methods=('W', 'D_W', 'B_W', 'D_WR'), settings=('device1_30',), run_sd=0.015)
        del S.v['fresh', 'V', 'device1_30', 'D_WR', 'rmse_pct']
        for k in hit:
            e = S.against('fresh', k[0], 'device1_30', k[2:]); hit[k] += e['verdict'] != 'undecided'; better += k == 'F D_W' and e['p_better'] < 0.05
        naive += abs(e['log']) > 1.96 * e['se_cube']
    rate = {k: v / n for k, v in hit.items()}; assert all(0.025 < r < 0.075 for r in rate.values()), rate
    # without the seed variance: twice too many; p_better is two-sided, so half the 5 % are on its side
    assert naive / n > 0.10 and 0.01 < better / n < 0.045


def test_the_margin_of_M4_is_a_claim_that_needs_data():
    """At a true ratio of exactly 1.05 the upper bound is below 1.05 in 2.5 % of the cases; at 1.0 with this much noise mostly."""
    rng = np.random.default_rng(3)
    for truth, lo, hi in ((1.05, 0.005, 0.05), (1.0, 0.8, 1.0)):
        r = np.mean([scores(rng, lambda d, s, m: np.log(truth) if m == 'B_W' else 0.0, methods=('B_W', 'D_W'), settings=('device1_30',),
                            run_sd=0.004).against('fresh', 'F', 'device1_30', 'D_W')['ratio_hi'] < C.MARGIN
                     for _ in range(600)])
        assert lo <= r <= hi, (truth, r)


def test_seed_variance_is_pooled_where_both_datasets_have_the_runs():
    S = scores(np.random.default_rng(4), lambda d, s, m: 0.0)
    assert [S.spread('fresh', k, m, 'rmse_pct')[1] for k,
            m in ((MEAN, 'B_W'), ('device2_30', 'D_WA+cm'), (MEAN, 'D_WR'), (C.CHANGED, 'B_W'), ('shift_1', 'D_W'))] == [4, 4, 2, 2, 2]
    assert S.spread('fresh', MEAN, 'W', 'rmse_pct') is None
    v = [np.mean([np.mean([np.log(S.v['fresh', d, s, 'B_W', 'rmse_pct'][k]) for s in C.MEANS[MEAN]],
                          0).mean() for k in [q]]) for d in 'FV' for q in E.SEEDS]
    assert S.spread('fresh', MEAN, 'B_W', 'rmse_pct')[0] == pytest.approx((np.var(v[:3], ddof=1) + np.var(v[3:], ddof=1)) / 2)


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
    assert all(s['holds'] for s in st.values()) and C.written(st)['headline'].startswith(C.BEST)
    assert {k: len(s['comparisons']) for k, s in st.items() if k != 'fixed'} == dict(M1=2, M2=2, M3a=2, M3b=6, M4=10, M5=12, M6=2 * (9 + 7), M7=16)

    def tie_on_device1(d, s, m):                                                           # 2 % worse than one regressor on the training sensor
        return 0.0 if m == 'B_W' else -0.02 if m == 'D_WA+cm' and s.startswith('device1') else 0.08
    st = C.statements(C.collect(world(tie_on_device1, run_sd=0.002)), 'fresh'); t = C.written(st)
    assert st['M4']['holds'] and not st['fixed']['holds'] and st['M3b']['holds'] and t['headline'].startswith(C.SENSOR_CHANGE)
    assert re.search(r'B_W is worse than .*V D_WA\+cm \(1\.02', t['rows']['M4'])
    st = C.statements(C.collect(world(lambda d, s, m: 0.0 if m in ('B_W', 'D_WR+cm') else 0.08)), 'fresh')
    assert not st['M3b']['holds'] and st['M3a']['holds'] and C.written(st)['headline'] is None and 'not established' in C.written(st)['rows']['M3b']
    # M7 needs each setting and opponent, M6 stays
    one = C.statements(C.collect(world(lambda d, s, m: 0.0 if m == 'B_W' or (m == 'D_W' and s == 'states_5_20') else 0.08)), 'fresh')
    assert not one['M7']['holds'] and one['M6']['holds'] and one['M7']['p_holm'] > 0.05
    field = C.statements(C.collect(world(lambda d, s, m: 0.0 if m in ('B_W', 'B_W field') else 0.08)), 'fresh')
    assert not field['M5']['holds'] and not field['M6']['holds'] and field['M1']['holds']


def test_no_effect_is_never_called_a_tie():
    t = C.written(C.statements(C.collect(world()), 'fresh')); assert t['headline'] is None
    assert sum('not established that' in r for r in t['rows'].values()) >= 7


FORBIDDEN = re.compile(r'as good|as well|equal|equivalen|same accuracy|comparable|no difference|on par|tie\b|match', re.I)


def test_the_text_for_every_combination():
    keys = ('M1', 'M2', 'M3a', 'M3b', 'M4', 'M5', 'M6', 'M7', 'fixed')
    for bits in itertools.product((False, True), repeat=len(keys)):
        h = dict(zip(keys, bits))
        if h['fixed'] and not h['M4']:
            with pytest.raises(ValueError):
                C.text(h)
            continue
        t = C.text(h, {'M4': ['X (1.02 [1.01, 1.03])']}, {'M1': 'n1'}); main = all(h[k] for k in ('M1', 'M2', 'M3a', 'M3b', 'M4'))
        whole = json.dumps(t)
        assert (t['headline'] is None) == (not main)
        assert (C.BEST in whole) == (main and h['fixed']) and (C.SENSOR_CHANGE in whole) == (main and not h['fixed'])
        assert set(t['rows']) == set(keys) - {'fixed'} and all(('not established' in t['rows'][k]) == (not h[k]) for k in t['rows'])
        assert not FORBIDDEN.search(whole.replace('within 5 % or better', '')) and 'B_W is worse than X' in t['rows']['M4'] and '(n1)' in t['rows']['M1']
        assert all(t['rows'][k].startswith('Flowers') for k in ('M1', 'M3a', 'M3b')) and t['rows']['M2'].startswith('HSI-Drive')
        assert all('Secondary' in t['rows'][k] for k in ('M6', 'M7'))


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
    assert not res['statements']['M1']['holds']
    assert w['statements']['M1']['comparisons']['F W']['n'] == 71 and res['statements_old_cubes']['M1']['holds']


# ------------------------------------------------------------------------------------------------ the records
@pytest.fixture(scope='module')
def complete():
    return world()


def pick(recs, **want):
    return next(i for i, (_, r) in enumerate(recs) if all((r['setting']['name'] if k == 'setting' else r[k]) == v for k, v in want.items()))


@pytest.mark.parametrize('damage,message', [
    (lambda R, i: R.pop(i), 'missing'),
    (lambda R, i: R.append((R[i][0], copy.deepcopy(R[i][1]))), 'second record'),
    (lambda R, i: R.append((R[i][0] + '_copy', copy.deepcopy(R[i][1]))), 'second record'),
    (lambda R, i: R.append(('p5_fresh_F_poisson_30_classical',
                            dict(copy.deepcopy(R[i][1]), name='p5_fresh_F_poisson_30_classical', group='classical',
                                 setting=dict(R[i][1]['setting'], name='poisson_30')))), 'not part'),
    (lambda R, i: R.append(('p5_fresh_F_device1_60_B_W_s45',
                            dict(copy.deepcopy(R[i][1]), name='p5_fresh_F_device1_60_B_W_s45', group='B_W_s45',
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
    (lambda R, i: [r['provenance']['checkpoint'].update(sha256='one file') for _, r in R if r['group'] in ('B_W_s42', 'B_W_s43')], 'several runs')])
def test_bad_records_are_refused(complete, damage, message):
    R = copy.deepcopy(complete); damage(R, pick(R, cubes='fresh', dom='F', setting='device1_40', group='B_W_s43'))
    with pytest.raises(ValueError, match=message):
        C.collect(R, FILES)


def test_other_cubes_than_the_lists_are_refused(complete):
    C.collect(complete, FILES)
    with pytest.raises(ValueError, match='listed cubes'):
        C.collect(complete, {**FILES, ('fresh', 'V'): FILES['fresh', 'V'][::-1]})


def test_the_report_is_written_once_and_holds_every_setting(complete, tmp_path, monkeypatch, capsys):
    ev = tmp_path / 'eval'; ev.mkdir()
    for name, r in complete:
        (ev / f'{name}.json').write_text(json.dumps(r))
    (ev / 'w_F_on_F_device1_60.json').write_text('not a record of section 4')
    monkeypatch.setattr(E, 'test_files', lambda c, d, root: [f'{root}/{f}' for f in FILES[c, d]])
    out = str(tmp_path / 'report.json'); args = ['--eval_dir', str(ev), '--out', out, '--data_root', '/data/root']; C.main(args)
    res = json.load(open(out))
    with pytest.raises(FileExistsError):
        C.main(args)
    for c in E.TEST_CUBES:
        for d in N.DOMS:
            for s in E.PRIMARY[d]:
                q = res['comparisons'][f'{c} {d} {s}']
                assert set(q) == set(C.CLASSICAL + C.REGRESSORS[d]) and sum(map(len, res['wins_and_losses'][f'{c} {d} {s}'].values())) == len(q)
                row = res['table'][f'{c} {d} {s}']['B_W']; assert row['network_calls'] == 1568 and row['seconds_per_cube'] == 1.0 and row['runs'] == 3
    assert res['n_records'] == len(complete) and len(res['readings']) == len(C.READINGS) and 'M7:' in capsys.readouterr().out
