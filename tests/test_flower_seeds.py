"""Four seeds of the flower-side regressors (spec 2026-12-19 flower-seeds): the seed-and-cube interval, the verdicts F1-F4 in the
primary and the sensitivity set, the integrity checks, the written-once report and the evaluation queue."""
import json
import zlib

import numpy as np
import pytest
from scipy import stats

from scripts.paired_stats import cluster_se
from scripts.sensor import compare_flower_seeds as CF
from scripts.sensor import compare_two_domains as C2
from scripts.sensor import queue_flower_seeds as QF

FILES = {d: [f'{d}/S{i // 4:02d}/S{i // 4:02d}_{i}.mat' for i in range(48)] for d in 'FV'}
BASE = dict(F=1.0, PF=1.1, M=1.21, X=1.1)                 # D's RMSE factor of each network over D_F


def _names(seeds=CF.SEEDS):
    n = {}
    for net, doms in CF.NETS.items():
        for dom in doms:
            for dev, snr in C2.SETTINGS:
                for s in seeds:
                    for f42 in ('rerun', 'original'):
                        key = 'F42o' if (net, s, f42) == ('F', 42, 'original') else ('F42r' if (net, s) == ('F', 42) else f'{net}{s}')
                        n[CF.seed_name(net, dom, dev, snr, s, f42)] = ('main', net, dom, key, s)
    for dev, snr in C2.SETTINGS:
        for m in ('F', 'M'):
            n[C2.record_names(m, 'F', dev, snr)[1]] = ('Bp', m, 'F', m, 42)
    return n


def _world(seed=None, base=None, noise=0.002, bp_m=1.0, l_shift=None, same_ckpt=False, seeds=CF.SEEDS):
    """Records of every run and of B+; run `key` (e.g. 'M44', 'F42r', 'F42o') has RMSE BASE[net] * seed[key] times D_F's hard cubes."""
    seed, base, names = seed or {}, dict(BASE, **(base or {})), _names(seeds)
    rng = np.random.default_rng(0)
    hard = {d: np.exp(rng.normal(0, 0.3, 48)) for d in 'FV'}
    jitter = lambda name: np.exp(np.random.default_rng(zlib.crc32(name.encode())).normal(0, noise, 48))

    def load(name):
        kind, net, dom, key, s = names[name]
        if kind == 'Bp':
            per = dict(Bp=dict(mean_rmse_pct=(2 * hard[dom] * (bp_m if net == 'M' else 1.0)).tolist()))
        else:
            d = 2 * base[net] * seed.get(key, 1.0) * hard[dom] * jitter(name)
            L = 3 * hard[dom] * (1.3 if net in ('M', 'PF') else 1.0) + (0.01 if key == l_shift else 0.0)
            per = dict(D=dict(rmse_pct=d.tolist()), L=dict(rmse_pct=L.tolist()))
        return dict(name=name, files=FILES[dom], setting=dict(sigma=0.1), per_cube=per,
                    provenance=dict(checkpoints=dict(regress=dict(path=key, epoch=s, sha256='x' if same_ckpt else key))))
    return load


def test_interval_counts_seeds_and_cubes():
    rng = np.random.default_rng(1)
    vals = rng.normal(0.1, 0.02, (4, 48)) + np.array([0.0, 0.03, -0.02, 0.05])[:, None]
    e = CF.interval(vals, FILES['F'])
    c = vals.mean(axis=1)
    se_c, G = cluster_se(vals.mean(axis=0), FILES['F'])
    a, b = se_c ** 2, c.var(ddof=1) / 4
    df = (a + b) ** 2 / (a ** 2 / (G - 1) + b ** 2 / 3)
    assert e['log'] == pytest.approx(c.mean()) and e['se'] == pytest.approx(np.sqrt(a + b)) and e['df'] == pytest.approx(df)
    assert e['lo'] == pytest.approx(c.mean() - stats.t.ppf(0.975, df) * np.sqrt(a + b)) and e['k'] == 4 and len(e['per_seed']) == 4
    e = CF.interval(np.tile(vals[0], (4, 1)), FILES['F'])                  # identical seeds: the cube part alone
    assert e['se_seed'] == 0 and e['df'] == pytest.approx(G - 1)


def test_verdicts_on_a_clear_world():
    r = CF.compare(_world())
    for label in ('primary', 'sensitivity'):
        p = r['sets'][label]
        assert p['F1']['T']['ratio'] == pytest.approx(1.21, rel=0.01) and p['F1']['T']['established']
        assert p['F2']['Q1_answer'] == 'no' and p['F2']['QX1_answer'] == 'no'           # 1.21 and 1.10 against the 5 % tolerance
        assert p['F3']['Q2']['log'] == pytest.approx(-np.log(1.21), abs=0.01) and p['F3']['Q2']['verdict'] == 'diffusion gains'
        assert p['F3']['Q2']['seeds_needed'] == 4 and p['F3']['Q2']['sigma_B_star'] > 0.05
        assert p['F4']['S']['log'] == pytest.approx(2 * np.log(1.1) - np.log(1.21), abs=0.01)   # C = X: the split is even
        assert p['F4']['S']['verdict'] == 'both' and p['F4']['share'] == pytest.approx(0.5, abs=0.05)
    assert all(v['settled'] for v in r['settled'].values()) and r['k'] == 4 and r['seeds_needed_max'] == dict(Q2=4, QX2=4)
    assert r['df_k_minus_1']['primary']['verdicts']['Q2'] == 'diffusion gains'
    d = r['df_k_minus_1']['primary']['result']['F3']['Q2']
    assert d['df'] == 3 and d['hi'] - d['lo'] > r['sets']['primary']['F3']['Q2']['hi'] - r['sets']['primary']['F3']['Q2']['lo']
    assert r['two_seeds']['primary']['seeds'] == [42, 43] and r['sets']['primary']['seeds'] == [42, 43, 44, 45]


def test_seed_variation_widens_and_primary_differs_from_sensitivity():
    # D_M's seeds scatter: T is no longer established with four seeds; D_F's original run is much better than its rerun
    r = CF.compare(_world(base=dict(M=1.05, X=1.0), seed={'M42': 1.15, 'M43': 0.92, 'M44': 1.1, 'M45': 0.9}))
    p = r['sets']['primary']
    assert p['F1']['T']['se_seed'] > 5 * p['F1']['T']['se_cube'] and not p['F1']['T']['established']
    assert p['F3']['Q2']['verdict'] == 'no detectable change' and p['F3']['QX2']['verdict'] == 'no detectable change'
    r = CF.compare(_world(base=dict(M=1.04, X=1.04), seed={'F42o': 0.8}))
    assert r['sets']['primary']['F3']['Q2']['verdict'] == 'diffusion gains'
    assert r['settled']['Q2']['primary'] == 'diffusion gains' and r['settled']['Q2']['settled'] is False
    assert r['seed_sd']['F_on_F']['sd_all_five'] > r['seed_sd']['F_on_F']['sd']
    r = CF.compare(_world(bp_m=1.5))                                      # the joint prior much worse: regression gains
    assert r['sets']['primary']['F3']['Q2']['verdict'] == 'regression gains'


def test_split_and_seeds_needed():
    r = CF.compare(_world(base=dict(PF=1.18)))                            # most of the joint loss is the centre
    assert r['sets']['primary']['F4']['S']['verdict'] == 'centre'
    r = CF.compare(_world(base=dict(PF=1.01)))
    assert r['sets']['primary']['F4']['S']['verdict'] == 'mixing'
    e = dict(log=0.02, se_seed=0.0, se_cube=0.02, k=4, n_clusters=12)   # the cube part alone is too large
    assert CF.seeds_needed(e) == 'none'
    e = dict(log=0.02, se_seed=0.1, se_cube=0.002, k=4, n_clusters=45)   # finite, but far more than 200 seeds
    assert CF.seeds_needed(e) == '> 200'
    assert CF._need_max(4, 9) == 9 and CF._need_max('> 200', 9) == '> 200' and CF._need_max('> 200', 'none') == 'none'
    e = CF.interval(np.full((4, 48), -0.05) + np.array([0.0, 0.01, -0.01, 0.0])[:, None], FILES['F'])
    assert CF.sigma_b_star(e) == pytest.approx(np.sqrt(((0.05 / e['t']) ** 2 - e['se'] ** 2) / 2))
    assert CF.sigma_b_star(dict(e, log=0.0)) == 0.0
    # a clear centre part, but D_M's seeds scatter so much that T is not established: no 'centre'
    r = CF.compare(_world(base=dict(M=1.05, PF=1.2), seed={'M42': 1.2, 'M43': 0.9, 'M44': 1.15, 'M45': 0.85}))
    p = r['sets']['primary']
    assert not p['F1']['T']['established'] and p['F4']['S']['lo'] > 0 and p['F4']['S']['verdict'] == 'both'
    assert p['F4']['S']['verdict_S_alone'] == 'centre' and p['F4']['S']['T_established'] is False
    e = dict(log=0.06, se_seed=0.06 / 2, se_cube=0.005, k=4, n_clusters=45)
    k = CF.seeds_needed(e)
    assert k > 4 and stats.t.ppf(0.975, 200) * np.sqrt(0.005 ** 2 + 0.06 ** 2 / k) < 0.06 * 1.2


def test_records_that_do_not_belong_together_are_refused():
    with pytest.raises(ValueError, match='L differs'):
        CF.compare(_world(l_shift='X44'))
    with pytest.raises(ValueError, match='same checkpoint'):
        CF.compare(_world(same_ckpt=True))
    load = _world()

    def other(name):
        rec = load(name)
        return dict(rec, setting=dict(sigma=0.2)) if name.startswith('p3f_PF_s45') else rec
    with pytest.raises(ValueError, match='noise'):
        CF.compare(other)

    def nan(name):
        rec = load(name)
        if name == 'p3f_X_s45_on_F_device1_40_main':
            L = list(rec['per_cube']['L']['rmse_pct']); L[3] = float('nan')
            rec = dict(rec, per_cube=dict(rec['per_cube'], L=dict(rmse_pct=L)))
        return rec
    with pytest.raises(ValueError, match='L differs'):
        CF.compare(nan)

    def nan_d(name):
        rec = load(name)
        if name == 'p3f_F_s44_on_F_device1_20_main':
            D = list(rec['per_cube']['D']['rmse_pct']); D[0] = float('nan')
            rec = dict(rec, per_cube=dict(rec['per_cube'], D=dict(rmse_pct=D)))
        return rec
    with pytest.raises(ValueError, match='non-finite'):
        CF.compare(nan_d)

    def mixed(name):
        rec = load(name)
        if name == 'p3f_M_s44_on_V_device1_20_main':
            rec = dict(rec, provenance=dict(checkpoints=dict(regress=dict(path='o', epoch=1, sha256='o'))))
        return rec
    with pytest.raises(ValueError, match='different checkpoints'):
        CF.compare(mixed)


def test_predictions_are_graded():
    r = CF.compare(_world())
    p = r['predictions']
    assert set(p) == {'1', '2', '3', '4', '5', '6'} and p['1']['held'] and p['3']['held'] and p['4']['held']
    assert not p['2']['held'] and not p['5']['held']             # every Q1 cell is 'no'; X1 and Q2 settled
    r = CF.compare(_world(base=dict(M=1.07), seed={'F42r': 1.1, 'F43': 0.9, 'F44': 1.12, 'F45': 0.88, 'PF42': 1.1, 'PF43': 0.9,
                                                   'PF44': 1.1, 'PF45': 0.9}))
    assert r['predictions']['6']['held']
    q1 = r['sets']['primary']['F2']['Q1']
    assert r['predictions']['2']['held'] == (r['sets']['primary']['F2']['QX1_answer'] == 'undecided'
                                             and [k for k, v in q1.items() if v['verdict'] == 'no'] == ['device1_40'])


def test_optional_extension_to_six_seeds():
    seeds = CF.OLD_SEEDS + (44, 45, 46, 47)
    r = CF.compare(_world(seeds=seeds), new_seeds=(44, 45, 46, 47))
    assert r['k'] == 6 and r['sets']['primary']['F1']['T']['k'] == 6 and r['two_seeds']['primary']['F1']['T']['k'] == 2
    assert 'M_s47' in r['checkpoints'] and len(r['checkpoints']) == 4 * 6 + 1
    assert r['sets']['primary']['F3']['Q2']['seeds_needed'] == 6                  # the search starts at the k in use


def test_report_is_written_once(tmp_path):
    load = _world()
    for n in _names():
        (tmp_path / f'{n}.json').write_text(json.dumps(load(n)))
    out = tmp_path / 'report.json'
    CF.main(['--eval_dir', str(tmp_path), '--out', str(out)])
    assert json.loads(out.read_text())['sets']['primary']['F3']['Q2']['verdict'] == 'diffusion gains'
    with pytest.raises(FileExistsError):
        CF.main(['--eval_dir', str(tmp_path), '--out', str(out)])


def test_queue(monkeypatch):
    monkeypatch.setattr(QF.Q, 'best', lambda name: 55)
    J6 = QF.jobs((44, 45, 46, 47))
    assert len(J6) == 16 + 120 + 1 and J6[-1]['cmd'](None)[-5:] == ['--new_seeds', '44', '45', '46', '47']
    J = QF.jobs()
    assert len(J) == 8 + 60 + 1 and J[-1]['gpu'] is False and len(J[-1]['needs']) == 60 + 65 + 10
    assert J[-1]['cmd'](None) == ['scripts/sensor/compare_flower_seeds.py', '--new_seeds', '44', '45']
    checks = {j['name']: j for j in J[:8]}
    ref = dict(F='regress_fam_l1_s43_b64', PF='regress_fam_l1_flower_pooledprior_s43_b64', M='regress_fam_l1_flowerdrive_s43_b64',
               X='regress_fam_l1_flowerdrive_mixprior_s43_b64')
    prior = dict(F='linear_prior_R1.npz', PF='linear_prior_flower_drive.npz', M='linear_prior_flower_drive.npz', X='linear_prior_mix_flower_drive.npz')
    by = {j['name']: j for j in J}
    for net, run in QF.RUN.items():
        for s in (44, 45):
            r = run.format(s=s)
            c = checks[f'args_{r}']['cmd'](None)
            assert c[c.index('--ref') + 1].endswith('runs/' + ref[net]) and '--require_done' in c
            assert c[c.index('--allow') + 1:c.index('--require_done')] == ['seed', 'save_dir', 'device']
            for dom in CF.NETS[net]:
                j = by[f'p3f_{net}_s{s}_on_{dom}_device1_30_main']
                c = j['cmd'](0)
                assert c[c.index('--prior') + 1].endswith('/' + prior[net]) and c[c.index('--regress') + 1].endswith(f'{r}/checkpoint_epoch_55.pth')
                assert checks[f'args_{r}']['out'] in j['needs'] and j['needs'][0].endswith(f'{r}/DONE')
                assert (c[c.index('--subset') + 1] == 'ddpm') if dom == 'F' else c[c.index('--file_lists') + 1].endswith('lists_drive.json')
    assert not any(n.startswith('p3f_F_') and '_on_V_' in n for n in by) and not any(n.startswith('p3f_PF_') and '_on_V_' in n for n in by)
    assert any(n.endswith('p3s_Fr_on_F_device1_20_main.json') for n in J[-1]['needs'])
