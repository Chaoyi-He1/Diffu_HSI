"""Seed repeat (spec 2026-12-19 seed-repeat): seed variation, the centre control on two seeds, the earlier verdicts on two seeds, the
written-once report and the evaluation queue."""
import json
import zlib

import numpy as np
import pytest

from scripts.sensor import compare_seed_repeat as CS
from scripts.sensor import compare_two_domains as C2
from scripts.sensor import queue_seed_repeat as QS

FILES = {d: [f'{d}/S{i // 4:02d}/S{i // 4:02d}_{i}.mat' for i in range(48)] for d in 'FV'}
BASE = dict(F=1.0, V=1.0, PF=1.1, PV=1.1, M=1.21, X=1.02)        # D's RMSE factor of each network (seed 42) over the specialist


def _world(seed43=None, l_shift=0.0, noise=0.01, base=None, rerun=1.0, same_ckpt=False):
    """Records of every network (seed 42 and 43) and of B+; seed 43's RMSE is seed43[net] times seed 42's, each record with its
    own small per-cube noise."""
    seed43, base = seed43 or {}, dict(BASE, **(base or {}))
    rng = np.random.default_rng(0)
    hard = {d: np.exp(rng.normal(0, 0.3, 48)) for d in 'FV'}
    jitter = lambda name: np.exp(np.random.default_rng(zlib.crc32(name.encode())).normal(0, noise, 48))
    names = {}
    for net, doms in CS.NETS.items():
        for dom in doms:
            for dev, snr in C2.SETTINGS:
                for s in CS.SEEDS:
                    names[CS.seed_name(net, dom, dev, snr, s)] = ('main', net, dom, s)
                if net in ('F', 'V', 'M'):
                    names[C2.record_names(net, dom, dev, snr)[1]] = ('Bp', net, dom, 42)
    for dev, snr in C2.SETTINGS:
        names[CS.seed_name(CS.RERUN, 'F', dev, snr, 42)] = ('main', CS.RERUN, 'F', 42)

    def load(name):
        kind, net, dom, s = names[name]
        if kind == 'Bp':
            v = 2 * hard[dom] * (1.0 if net != 'M' else 1.02)
            per = dict(Bp=dict(mean_rmse_pct=v.tolist()))
        else:
            f = base.get(net, 1.0) * (seed43.get(net, 1.0) if s == 43 else 1.0) * (rerun if net == CS.RERUN else 1.0)
            d = 2 * f * hard[dom] * jitter(name)
            L = 3 * hard[dom] * (1.0 if net in ('F', 'V', 'X', CS.RERUN) else 1.3) + (l_shift if s == 43 else 0.0)
            per = dict(D=dict(rmse_pct=d.tolist()), L=dict(rmse_pct=L.tolist()))
        return dict(name=name, files=FILES[dom], setting=dict(sigma=0.1), per_cube=per,
                    provenance=dict(checkpoints=dict(regress=dict(path=f'{net}{s}', epoch=s, sha256='x' if same_ckpt else f'{net}{s}'))))
    return load


def test_seed_variation():
    r = CS.compare(_world(seed43=dict(M=1.01, X=0.99)))
    assert r['S1']['M_on_F']['device1_mean']['ratio'] == pytest.approx(1.01, rel=0.003)
    assert r['S1']['X_on_V']['device1_mean']['ratio'] == pytest.approx(0.99, rel=0.003)
    assert abs(r['S1']['F_on_F']['device1_mean']['log']) < 0.003 and len(r['S1']) == 8
    d = {k: r['S1'][k]['device1_mean']['log'] for k in r['S1']}
    sg = r['S1_sigma_seed']
    assert sg['pooled'] == pytest.approx(np.sqrt(np.mean(np.square(list(d.values()))) / 2)) and sg['n_values'] == 8 and sg['n_training_pairs'] == 6
    assert sg['V'] == pytest.approx(np.sqrt(np.mean([d[k] ** 2 for k in ('V_on_V', 'M_on_V', 'PV_on_V', 'X_on_V')]) / 2))
    assert sg['F_without_D_F'] == pytest.approx(np.sqrt(np.mean([d[k] ** 2 for k in ('M_on_F', 'PF_on_F', 'X_on_F')]) / 2))
    m = CS.compare(_world(rerun=1.03))['S1_D_F_machine']
    assert m['rerun_vs_other_machine']['ratio'] == pytest.approx(1.03, rel=0.005) and m['seed43_vs_rerun']['ratio'] == pytest.approx(1 / 1.03, rel=0.005)
    assert r['prediction_1']['held'] and not CS.compare(_world(seed43=dict(V=1.05)))['prediction_1']['held']
    p = CS.compare(_world(seed43=dict(F=1.05)))['prediction_1']
    assert not p['held'] and p['without_D_F']['held']
    assert r['checkpoints']['X_s43']['epoch'] == 43


def test_centre_control_on_two_seeds():
    r = CS.compare(_world())
    s = r['S2']['F']                                                     # C = log 1.1, T = log 1.21: share 1/2
    assert s['share']['share'] == pytest.approx(0.5, abs=0.03) and s['verdict'] == 'both' and s['larger_part'] == 'not settled'
    assert len(s['seed_combinations']) == 8 and s['C']['log'] + s['X']['log'] == pytest.approx(s['T']['log'])
    assert s['share']['lo'] <= s['share_bootstrap']['lo'] and s['share']['hi'] >= s['share_bootstrap']['hi'] and len(s['cells']) == 5
    r = CS.compare(_world(base=dict(PF=1.15, PV=1.15)))                  # share about 0.73 on every seed choice
    assert {d['larger_part'] for d in r['S2'].values()} == {'centre'} and all(d['settled'] for d in r['S2'].values())
    r = CS.compare(_world(base=dict(PF=1.12, PV=1.12), seed43=dict(PF=0.85, PV=0.85)))
    a = r['S2']['V']                       # the cubes alone say mixing; the large seed difference of the controls widens it to both
    assert a['verdict_bootstrap_only'] == 'mixing' and a['verdict'] == 'both' and a['larger_part'] == 'not settled'
    assert max(a['seed_combinations'].values()) > 0.5                    # the seed-42 control alone: about 0.6
    assert r['prediction_2']['held'] is False


def test_earlier_verdicts_on_two_seeds():
    r = CS.compare(_world())
    for label in ('two_seeds', 'seed_42'):
        o = r['S3'][label]
        assert o['Q1']['F_device1_30']['ratio'] == pytest.approx(1.21, rel=0.01) and o['Q1_answer'] == 'no'
        assert o['QX1']['V_device1_30']['ratio'] == pytest.approx(1.02, rel=0.01)
        assert o['Q2']['F']['verdict'] == 'diffusion gains' and o['QX2']['V']['verdict'] == 'no detectable change'
    assert r['prediction_3']['held']
    r = CS.compare(_world(seed43=dict(X=1.3)))                           # the second D_X seed is much worse
    assert r['S3']['two_seeds']['QX2']['F']['verdict'] == 'diffusion gains' and not r['prediction_3']['held']


def test_seed_noise_widens_the_interval():
    boot = dict(share=0.6, lo=0.52, hi=0.68)
    assert CS.combined_interval(boot, 0.0, 0.15) == dict(share=0.6, lo=pytest.approx(0.52), hi=pytest.approx(0.68), sd_seed=0.0, sigma_used=0.0)
    c = CS.combined_interval(boot, 0.01, 0.15)
    sd = 0.01 * np.sqrt((1 + 0.36 + 0.16) / 2) / 0.15
    assert c['sd_seed'] == pytest.approx(sd) and c['lo'] == pytest.approx(0.6 - np.hypot(0.08, 1.96 * sd)) and c['lo'] < 0.5
    r = CS.compare(_world(base=dict(PF=1.15, PV=1.15), seed43=dict(F=1.06, V=1.06)))    # seed variation: no longer settled
    assert r['S1_sigma_seed']['F'] > 0.02 and r['S2']['F']['verdict_bootstrap_only'] == 'centre'
    assert r['S2']['F']['share']['lo'] < r['S2']['F']['share_bootstrap']['lo']


def test_records_that_do_not_belong_together_are_refused():
    with pytest.raises(ValueError, match='L of the two records'):
        CS.compare(_world(l_shift=0.01))
    load = _world()

    def other(name):
        rec = load(name)
        return dict(rec, setting=dict(sigma=0.2)) if name.startswith('p3s_PV') else rec
    with pytest.raises(ValueError, match='different noise'):
        CS.compare(other)
    with pytest.raises(ValueError, match='same checkpoint'):
        CS.compare(_world(same_ckpt=True))

    def mixed(name):
        rec = load(name)
        if name == 'p3s_V_on_V_device1_20_main':
            rec = dict(rec, provenance=dict(checkpoints=dict(regress=dict(path='other', epoch=1, sha256='other'))))
        return rec
    with pytest.raises(ValueError, match='different checkpoints'):
        CS.compare(mixed)


def test_report_is_written_once(tmp_path):
    load = _world()
    names = {CS.seed_name(n, d, dev, snr, s) for n, ds in CS.NETS.items() for d in ds for dev, snr in C2.SETTINGS for s in CS.SEEDS} | \
            {C2.record_names(m, d, dev, snr)[1] for d in 'FV' for m in (d, 'M') for dev, snr in C2.SETTINGS} | \
            {CS.seed_name(CS.RERUN, 'F', dev, snr, 42) for dev, snr in C2.SETTINGS}
    for n in names:
        (tmp_path / f'{n}.json').write_text(json.dumps(load(n)))
    out = tmp_path / 'report.json'
    CS.main(['--eval_dir', str(tmp_path), '--out', str(out)])
    assert json.loads(out.read_text())['S2']['V']['verdict'] in ('centre', 'mixing', 'both')
    with pytest.raises(FileExistsError):
        CS.main(['--eval_dir', str(tmp_path), '--out', str(out)])


def test_queue_evaluates_each_seed_43_network_with_its_own_prior(monkeypatch):
    monkeypatch.setattr(QS.Q, 'best', lambda name: 55)
    J = QS.jobs()
    assert len(J) == 7 + 46 and J[-1]['gpu'] is False and len(J[-1]['needs']) == 45 + 40 + 20 + 1
    assert J[-1]['needs'][-1].endswith('report__p3e_mixture_prior.json')
    checks = {j['name']: j for j in J[:7]}
    assert all('--require_done' in j['cmd'](None) for j in checks.values())
    c = checks['args_regress_fam_l1_flower_rerun_b64']['cmd'](None)
    assert c[c.index('--ref') + 1].endswith('runs/regress_fam_b64')
    c = checks['args_regress_fam_l1_s43_b64']['cmd'](None)
    assert c[c.index('--ref') + 1].endswith('runs/regress_fam_b64') and c[c.index('--allow') + 1:c.index('--require_done')] == ['seed', 'save_dir', 'device']
    c = checks['args_regress_fam_l1_flowerdrive_mixprior_s43_b64']['cmd'](None)
    assert c[c.index('--ref') + 1].endswith('runs/regress_fam_l1_flowerdrive_mixprior_b64')
    by = {j['name']: j for j in J}
    assert checks['args_regress_fam_l1_drive_pooledprior_s43_b64']['out'] in by['p3s_PV_on_V_device1_20_main']['needs']
    want = dict(F=('config.json', 'linear_prior_R1.npz', 'regress_fam_l1_s43_b64'),
                V=('config_drive.json', 'linear_prior_drive.npz', 'regress_fam_l1_drive_s43_b64'),
                M=('config_flower_drive.json', 'linear_prior_flower_drive.npz', 'regress_fam_l1_flowerdrive_s43_b64'),
                PF=('config_flower_drive.json', 'linear_prior_flower_drive.npz', 'regress_fam_l1_flower_pooledprior_s43_b64'),
                PV=('config_flower_drive.json', 'linear_prior_flower_drive.npz', 'regress_fam_l1_drive_pooledprior_s43_b64'),
                X=('config_flower_drive_mix.json', 'linear_prior_mix_flower_drive.npz', 'regress_fam_l1_flowerdrive_mixprior_s43_b64'))
    for net, (cfg, prior, run) in want.items():
        for dom in CS.NETS[net]:
            j = by[f'p3s_{net}_on_{dom}_device1_40_main']
            c = j['cmd'](0)
            assert c[c.index('--sensor_config') + 1].endswith('/' + cfg) and c[c.index('--prior') + 1].endswith('/' + prior)
            assert c[c.index('--regress') + 1].endswith(f'{run}/checkpoint_epoch_55.pth') and j['needs'][0].endswith(f'{run}/DONE')
            assert (c[c.index('--subset') + 1] == 'ddpm') if dom == 'F' else c[c.index('--file_lists') + 1].endswith('lists_drive.json')
            assert c[c.index('--methods') + 1:][:2] == ['L', 'D']
    assert any(n.endswith('p3e_X_on_V_device2_30_main.json') for n in J[-1]['needs'])
    c = by['p3s_Fr_on_F_device1_60_main']['cmd'](0)
    assert c[c.index('--prior') + 1].endswith('/linear_prior_R1.npz') and c[c.index('--regress') + 1].endswith('regress_fam_l1_flower_rerun_b64/checkpoint_epoch_55.pth')
