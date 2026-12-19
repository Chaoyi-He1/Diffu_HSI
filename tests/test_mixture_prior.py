"""Phase 3e (spec 2026-12-19 mixture-prior regressor): the mixture prior over cubes (component likelihoods, weights, moments),
its prior file and config, the dataset and evaluation with it, the comparison report and the evaluation queue."""
import json
import os

import numpy as np
import pytest
import scipy.stats as st
import torch

from types import SimpleNamespace

from data_loader import hfd_sensor_sim as DS
from data_loader import mixture_mmse as MX
from data_loader.linear_estimate import expand_matrix, load_prior
from data_loader.mmse import mmse_maps, prior01
from data_loader.sensor_config import default_training_fields, load_config, training_sha
from data_loader.sensor_forward import measure, sigma_from_snr
from data_loader.warmstart_paths import file_sha256
from scripts.sensor import compare_mixture_prior as CM
from scripts.sensor import compare_two_domains as C2
from scripts.sensor import make_mixture_prior as MK
from scripts.sensor import queue_mixture_prior as QM
from scripts.sensor import sd_eval as SE

A = expand_matrix(np.linspace(451, 855, 31), 64)
CFG = dict(default_training_fields('prior'), P_y=1.0, e2_demosaic=[0.001] * 30, devices={}, n_files_P_y=1, created='now', prior_path='p')


def _two(synthetic_prior):
    """Two trainer-scale components: the synthetic prior and a brighter, narrower one."""
    p0 = dict(mu=synthetic_prior['mu'], C=synthetic_prior['C'])
    p1 = dict(mu=synthetic_prior['mu'] + 0.4, C=0.3 * synthetic_prior['C'] + 1e-4 * np.eye(31))
    return p0, p1


def _mix(synthetic_prior, small_R, log_pi=(np.log(0.5), np.log(0.5))):
    p0, p1 = _two(synthetic_prior)
    return dict(kind=np.array(MX.KIND), log_pi=np.array(log_pi), names=np.array(['flower', 'drive']), s=np.float64(3e-7),
                R=small_R, mu_0=p0['mu'], C_0=p0['C'], mu_1=p1['mu'], C_1=p1['C'])


def _cube(prior, H=12, seed=0):
    """A cube [H, H, 31] on the x01 scale drawn pixel-wise from a trainer-scale prior."""
    mu01, C01 = prior01(prior)
    return np.random.default_rng(seed).multivariate_normal(mu01, C01, H * H).reshape(H, H, 31)


def test_component_likelihoods_are_the_gaussian_marginals(small_R, synthetic_prior):
    p0, _ = _two(synthetic_prior)
    mu01, C01 = prior01(p0)
    rng = np.random.default_rng(0)
    y = rng.standard_normal((40, 30))
    nv = 0.01
    ref = st.multivariate_normal(mu01 @ small_R, small_R.T @ C01 @ small_R + nv * np.eye(30)).logpdf(y).sum()
    assert MX.loglik_sequential(y, small_R, mu01, C01, nv) == pytest.approx(ref, rel=1e-9)
    k = rng.integers(0, 30, 40)
    r = small_R[:, k].T
    ref = st.norm(r @ mu01, np.sqrt(np.sum((r @ C01) * r, 1) + nv)).logpdf(y[:, 0]).sum()
    assert MX.loglik_snapshot(y[:, 0], k, small_R, mu01, C01, nv) == pytest.approx(ref, rel=1e-9)


@pytest.mark.parametrize('mode', ['sequential', 'snapshot'])
def test_weights_find_the_component_that_made_the_cube(small_R, synthetic_prior, mode):
    mix = _mix(synthetic_prior, small_R)
    sigma = sigma_from_snr(30.0, 1.0)
    for k in (0, 1):
        x01 = _cube(MX.component(mix, k), seed=k)
        y, mask = measure(x01, small_R, mode, sigma, np.random.default_rng(5))
        w, ll = MX.mixture_weights(y, mask if mode == 'snapshot' else None, small_R, mix, sigma)
        assert w.sum() == pytest.approx(1.0) and w[k] > 1 - 1e-9 and np.argmax(ll) == k
    lean = _mix(synthetic_prior, small_R, log_pi=(np.log(1 - 1e-300), np.log(1e-300)))      # the prior weights enter
    y, _ = measure(_cube(MX.component(lean, 1), H=1), small_R, 'sequential', 10.0, np.random.default_rng(1))
    assert MX.mixture_weights(y, None, small_R, lean, 10.0)[0][0] > 0.99


@pytest.mark.parametrize('mode', ['sequential', 'snapshot'])
def test_a_sure_cube_gets_its_component_maps_unchanged(small_R, synthetic_prior, mode):
    mix = _mix(synthetic_prior, small_R)
    sigma = sigma_from_snr(40.0, 1.0)
    y, mask = measure(_cube(MX.component(mix, 1)), small_R, mode, sigma, np.random.default_rng(2))
    m = mask if mode == 'snapshot' else None
    x, s, w = MX.mixture_maps(y, m, small_R, mix, sigma, A)
    assert w[1] == 1.0 and w[0] < 1e-150               # the other weight may be a denormal-sized number, not 0: same maps
    x1, s1 = mmse_maps(y, m, small_R, MX.component(mix, 1), sigma, A)
    assert x.dtype == s.dtype == np.float32 and np.array_equal(x, x1) and np.array_equal(s, s1)


def test_mixture_moments():
    a, b = (np.full((1, 1, 2), 0.1), np.full((1, 1, 2), 0.2)), (np.full((1, 1, 2), -0.3), np.full((1, 1, 2), 0.05))
    x, s = MX.combine([0.25, 0.75], [a, b])
    m = 0.25 * 0.1 + 0.75 * -0.3
    v = 0.25 * (0.2 ** 2 + (0.1 - m) ** 2) + 0.75 * (0.05 ** 2 + (-0.3 - m) ** 2)
    assert x[0, 0, 0] == pytest.approx(m, abs=1e-7) and s[0, 0, 0] == pytest.approx(np.sqrt(v), abs=1e-7)
    rng = np.random.default_rng(0)                          # the same moments by sampling the two-component mixture
    z = np.where(rng.random(400000) < 0.25, rng.normal(0.1, 0.2, 400000), rng.normal(-0.3, 0.05, 400000))
    assert z.mean() == pytest.approx(m, abs=2e-3) and z.std() == pytest.approx(np.sqrt(v), abs=2e-3)
    x, s = MX.combine([0.0, 1.0], [None, b])
    assert np.array_equal(x, b[0].astype(np.float32)) and np.array_equal(s, b[1].astype(np.float32))


def test_malformed_mixtures_are_refused(small_R, synthetic_prior):
    mix = _mix(synthetic_prior, small_R)
    MX.check_mixture(mix)
    with pytest.raises(ValueError, match='normalised'):
        MX.check_mixture(dict(mix, log_pi=np.log([0.5, 0.6])))
    with pytest.raises(ValueError, match='symmetric'):
        MX.check_mixture(dict(mix, C_1=mix['C_1'] + np.triu(np.ones((31, 31)), 1)))
    assert not MX.is_mixture(dict(mu=1, C=2)) and MX.is_mixture(mix)


@pytest.fixture
def mix_path(tmp_path, small_R, synthetic_prior):
    p = tmp_path / 'mix.npz'
    np.savez(p, **_mix(synthetic_prior, small_R))
    return str(p)


def _cfg():
    return dict(default_training_fields('p' * 64), P_y=50.0)


def test_dataset_with_a_mixture_prior(fake_sensor_root, mix_path):
    ds = DS.HFDSensorSim(fake_sensor_root, 'train', _cfg(), device='device1', prior_path=mix_path)
    assert ds.mixture and 's' in ds.prior
    for i in (0, 1):
        it = ds[i]
        assert it['w_mix'].shape == (2,) and it['w_mix'].sum() == pytest.approx(1.0)
        x01 = DS.load_cube01(ds.img_list[i])
        mode, snr = ds.draw_setting(i)
        sigma = sigma_from_snr(snr, ds.P_y)
        y, mask = measure(x01, ds.R, mode, sigma, np.random.default_rng([ds.config['seed'] + 1, 0, ds.file_key(i)]))
        x, s, w = MX.mixture_maps(y, mask if mode == 'snapshot' else None, ds.R, ds.prior, sigma, ds.A)
        assert np.array_equal(it['x0_hat'], x) and np.array_equal(it['s_raw'], s) and np.array_equal(it['w_mix'], w)
        assert np.array_equal(it['s_post'], np.maximum(s, ds.s_floor_tr))
    b = DS.sensor_collate_fn([ds[0], ds[1]])
    assert b['w_mix'].shape == (2, 2) and b['w_mix'].dtype == torch.float64
    assert ds.checkpoint_extra()['prior_kind'] == MX.KIND
    with pytest.raises(ValueError, match='mixture prior'):
        DS.HFDSensorSim(fake_sensor_root, 'train', _cfg(), prior_path=mix_path, setting=dict(mode='sequential', snr_db=30.0),
                        scenario=dict(name='s', noise=dict(kind='gaussian')))


def test_single_prior_items_are_unchanged(fake_sensor_root, synthetic_prior, tmp_path):
    np.savez(tmp_path / 'one.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    ds = DS.HFDSensorSim(fake_sensor_root, 'train', _cfg(), prior_path=str(tmp_path / 'one.npz'))
    assert not ds.mixture and 'w_mix' not in ds[0] and 'prior_kind' not in ds.checkpoint_extra()
    assert 'w_mix' not in DS.sensor_collate_fn([ds[0], ds[1]])


def _single(tmp_path, name, mu, C, R, s=3e-7):
    p = tmp_path / f'{name}.npz'
    np.savez(p, mu=mu, C=C, R=R, s=np.float64(s))
    cfg = dict(default_training_fields(file_sha256(str(p))), P_y=1.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1,
               created='now', prior_path=str(p))
    c = tmp_path / f'config_{name}.json'
    c.write_text(json.dumps(cfg))
    return str(p), str(c)


def test_mixture_prior_file_and_config_are_built_once(tmp_path, small_R, synthetic_prior):
    p0, p1 = _two(synthetic_prior)
    (a, ca), (b, cb) = _single(tmp_path, 'f', p0['mu'], p0['C'], small_R), _single(tmp_path, 'd', p1['mu'], p1['C'], small_R)
    _, base = _single(tmp_path, 'pooled', p0['mu'], p0['C'], small_R)
    out, cout = tmp_path / 'mix.npz', tmp_path / 'config_mix.json'
    args = ['--components', a, b, '--component_configs', ca, cb, '--base_config', base, '--out', str(out), '--config_out', str(cout)]
    MK.main(args)
    m = load_prior(str(out))
    assert MX.is_mixture(m) and np.array_equal(m['mu_1'], p1['mu']) and np.array_equal(m['C_0'], p0['C'])
    assert np.exp(m['log_pi']).tolist() == [0.5, 0.5] and m['names'].tolist() == ['flower', 'drive']
    assert m['source_sha256'].tolist() == [file_sha256(a), file_sha256(b)]
    cfg, b_cfg = load_config(str(cout)), load_config(base)
    assert cfg['prior_sha256'] == file_sha256(str(out)) and cfg['prior_kind'] == MX.KIND and cfg['prior_path'] == 'mix.npz'
    assert {k: v for k, v in cfg.items() if k not in ('prior_sha256', 'prior_path', 'prior_kind', 'domain', 'base_config_sha', 'created', 'git_head')} == \
        {k: v for k, v in b_cfg.items() if k not in ('prior_sha256', 'prior_path', 'created')}
    assert cfg['base_config_sha'] == training_sha(b_cfg) != training_sha(cfg)
    with pytest.raises(FileExistsError):
        MK.main(args)
    with pytest.raises(ValueError, match='different R'):
        MK.build([dict(p0, R=small_R, s=3e-7), dict(p1, R=small_R + 1e-3, s=3e-7)])
    with pytest.raises(ValueError, match="sensor config's prior"):
        MK.main(['--components', b, a, '--component_configs', ca, cb, '--base_config', base, '--out', str(tmp_path / 'x.npz'),
                 '--config_out', str(tmp_path / 'x.json')])


class MixStubDS(torch.utils.data.Dataset):
    """Sequential items of a mixture prior on two tiny cubes per component."""

    def __init__(self, R, mix):
        self.R, self.A, self.prior, self.mixture = R, A, mix, True
        self.img_list = [f'/fake/root/MatFlower60/Train/P02{2 + i}/{i}_1.mat' for i in range(4)]
        self.cubes = [_cube(MX.component(mix, i % 2), H=4, seed=i) for i in range(4)]
        self.sensor = {'sha256': 'r'}
        self.collate_fn = DS.sensor_collate_fn

    def __len__(self):
        return 4

    def checkpoint_extra(self):
        return dict(seed_scheme='crc32(relpath)')

    def __getitem__(self, i):
        sigma = sigma_from_snr(30.0, 1.0)
        y, mask = measure(self.cubes[i], self.R, 'sequential', sigma, np.random.default_rng(i))
        x, s, w = MX.mixture_maps(y, None, self.R, self.prior, sigma, self.A)
        return dict(x=((2 * self.cubes[i] - 1) @ self.A.T).astype(np.float32), y=y.astype(np.float32), x0_hat=x,
                    s_post=np.maximum(s, 0.02), s_raw=s, mask=mask, sigma=np.float32(sigma), snr_db=np.float32(30.0),
                    snapshot=np.float32(0.0), w_mix=w)


class Zero(torch.nn.Module):
    def forward(self, x_t, cond, t):
        return torch.zeros_like(x_t)


def test_evaluation_records_the_weights(small_R, synthetic_prior, mix_path):
    ds = MixStubDS(small_R, load_prior(mix_path))
    args = SimpleNamespace(name='t', sensor_device='device1', mode='sequential', snr_db=30.0, subset='gate', methods=['L', 'D'],
                           K=3, pigdm_steps=2, guidance='pigdm', sensor_config='cfg.json', batch_size=3, limit_files=0,
                           data_root='/fake/root', prior=mix_path)
    loader = torch.utils.data.DataLoader(ds, batch_size=3, shuffle=False, collate_fn=ds.collate_fn)
    rec = SE.run_eval(dict(D=Zero()), ds, loader, args, CFG, {}, torch.device('cpu'))
    assert len(rec['mix_weights']) == 4 and rec['mix_names'] == ['flower', 'drive'] and rec['prior_kind'] == MX.KIND
    assert [int(np.argmax(w)) for w in rec['mix_weights']] == [0, 1, 0, 1] and rec['prior_sha256'] == file_sha256(mix_path)
    json.dumps(rec)
    SE.check_mixture_methods(ds, ['L', 'D'])
    for bad in (['L', 'D', 'B'], ['V']):
        with pytest.raises(ValueError, match='mixture prior'):
            SE.check_mixture_methods(ds, bad)
    SE.check_mixture_methods(type('Single', (), dict(mixture=False))(), ['B', 'Bp'])


FILES = {d: [f'{d}/S{i // 4:02d}/S{i // 4:02d}_{i}.mat' for i in range(48)] for d in 'FV'}


def _world(x_loss, b_loss=1.0, l_shift=0.0, wrong=0, noise=0.01):
    """Records: D_M is 1.3 x the specialist, D_X `x_loss` x, B+_M `b_loss` x B+_specialist, B+_specialist = D_specialist;
    `wrong` cubes of each domain get the other component's weight."""
    rng = np.random.default_rng(0)
    hard = {d: np.exp(rng.normal(0, 0.3, 48)) for d in 'FV'}
    spec_names = {n for v in C2.SPEC_F.values() for n in v}

    def load(name):
        if name in spec_names:
            dom, model, kind = 'F', 'F', 'Bp' if name.endswith('_Bp') else 'main'
        else:
            p = name.split('_')
            model, dom, kind = p[1], p[3], 'Bp' if name.endswith('_Bp') else 'main'
        f = dict(F=1.0, V=1.0, M=1.3, X=x_loss)[model]
        noisy = lambda v: (v * np.exp(rng.normal(0, noise, 48))).tolist()
        per = {}
        if kind == 'main':
            per = dict(D=dict(rmse_pct=noisy(2 * f * hard[dom])),
                       L=dict(rmse_pct=(3 * hard[dom] * (1.4 if model == 'M' else 1.0) + (l_shift if model == 'X' else 0.0)).tolist()))
        else:
            per = dict(Bp=dict(mean_rmse_pct=noisy(2 * hard[dom] * (b_loss if model == 'M' else 1.0))), B=dict(mean_rmse_pct=[1.0] * 48))
        rec = dict(name=name, files=FILES[dom], setting=dict(sigma=0.1), per_cube=per,
                   provenance=dict(checkpoints=dict(regress=dict(path='p', epoch=9, sha256='s'))))
        if model == 'X':
            k = CM.DOMAIN_INDEX[dom]
            w = [[0.0, 0.0] for _ in range(48)]
            for i in range(48):
                w[i][k if i >= wrong else 1 - k] = 1.0
            rec.update(mix_weights=w, mix_names=['flower', 'drive'], prior_kind=MX.KIND)
        return rec
    return load


def test_comparison_applies_the_rules():
    r = CM.compare(_world(1.0))
    assert len(r['cells']) == 10 and r['QX1_answer'] == 'yes' and r['checkpoint']['epoch'] == 9
    c = r['cells']['V_device1_30']
    assert c['QX1']['ratio'] == pytest.approx(1.0, abs=0.01) and c['QX1']['verdict'] == 'yes'
    assert c['gain_over_joint']['ratio'] == pytest.approx(1 / 1.3, rel=0.02) and c['QX3']['verdict'] == 'tie'
    assert c['QX3']['joint_3d']['ratio'] == pytest.approx(1 / 1.3, rel=0.02) and c['QX3']['specialist']['ratio'] == pytest.approx(1.0, abs=0.01)
    d = r['domains']['F']
    assert d['QX2']['verdict'] == 'no detectable change' and d['remaining_share']['share'] == pytest.approx(0.0, abs=0.05)
    assert d['prediction_1']['held'] and r['weights']['F_device1_30']['n_wrong'] == 0 and r['cells']['F_device2_30']['QX1']['verdict'] == 'reported only'
    assert r['cells']['F_device1_40']['QX3']['specialist_Bp_vs_D_X']['ratio'] == pytest.approx(1.0, abs=0.01)
    p = r['predictions']
    assert p['1']['held'] and not p['2']['held'] and p['3']['held'] and not p['4']['held']   # QX1 'yes'; every QX3 cell a tie
    assert p['4']['cells']['V_device1_20'] == dict(predicted=['diffusion'], verdict='tie')
    r = CM.compare(_world(1.3, b_loss=1.0))                   # D_X no better than D_M: widening still favours diffusion
    assert r['QX1_answer'] == 'no' and {d['QX2']['verdict'] for d in r['domains'].values()} == {'diffusion gains'}
    assert r['domains']['V']['remaining_share']['share'] == pytest.approx(1.0, abs=0.05) and not r['domains']['V']['prediction_1']['held']
    assert r['cells']['V_device1_40']['QX3']['verdict'] == 'diffusion'
    r = CM.compare(_world(0.8))
    assert {d['QX2']['verdict'] for d in r['domains'].values()} == {'regression gains'}
    assert r['cells']['F_device1_60']['QX3']['verdict'] == 'regression'


def test_comparison_counts_wrong_weights_and_checks_L():
    r = CM.compare(_world(1.0, wrong=5))
    w = r['weights']['F_device1_20']
    assert w['n_wrong'] == 5 and w['n_own_weight_1'] == 43 and len(w['wrong_files']) == 5 and w['QX1_on_wrong'] is not None
    assert w['n_soft'] == 0 and w['n_not_exact'] == 0
    with pytest.raises(ValueError, match='L of D_X'):
        CM.compare(_world(1.0, l_shift=0.01))
    load = _world(1.0)

    def no_weights(name):
        rec = load(name)
        return {k: v for k, v in rec.items() if k != 'mix_weights'} if name.startswith('p3e') else rec
    with pytest.raises(ValueError, match='no mixture weights'):
        CM.compare(no_weights)

    def reordered(name):
        rec = load(name)
        return dict(rec, files=rec['files'][::-1]) if name.startswith('p3e_X_on_V') else rec
    with pytest.raises(ValueError, match='not of the same cubes'):
        CM.compare(reordered)


def test_report_is_written_once(tmp_path):
    load = _world(1.05)
    names = [n for d in 'FV' for m in (d, 'M') for dev, snr in C2.SETTINGS for n in C2.record_names(m, d, dev, snr)] + \
            [CM.mixture_name(d, dev, snr) for d in 'FV' for dev, snr in C2.SETTINGS]
    for n in names:
        (tmp_path / f'{n}.json').write_text(json.dumps(load(n)))
    out = tmp_path / 'report.json'
    CM.main(['--eval_dir', str(tmp_path), '--out', str(out)])
    assert json.loads(out.read_text())['QX1_answer'] in ('yes', 'no', 'undecided')
    with pytest.raises(FileExistsError):
        CM.main(['--eval_dir', str(tmp_path), '--out', str(out)])


def test_queue_evaluates_the_mixture_regressor(monkeypatch):
    monkeypatch.setattr(QM.Q, 'best', lambda name: 61)
    J = QM.jobs()
    assert len(J) == 13 and J[-2]['gpu'] is False and len(J[-2]['needs']) == 10 and J[-2]['name'] == 'report_mixture_prior'
    assert J[-1]['name'] == 'diag_monitoring' and J[-1]['cmd'](3) == ['scripts/sensor/diag_mixture_monitoring.py'] and J[-1]['out'] not in J[-2]['needs']
    chk = J[0]
    assert chk['gpu'] is False and chk['needs'][0].endswith('regress_fam_l1_flowerdrive_mixprior_b64/DONE') and '/runs/' not in chk['out']
    c = chk['cmd'](None)
    assert c[0] == 'scripts/sensor/check_run_args.py' and c[c.index('--ref') + 1].endswith('runs/regress_fam_l1_flowerdrive_b64')
    assert c[c.index('--allow') + 1:c.index('--require_done')] == ['prior', 'sensor_config', 'save_dir', 'device']
    assert all(chk['out'] in j['needs'] for j in J[1:-2] + [J[-1]])
    by = {j['name']: j for j in J}
    f, v = by['p3e_X_on_F_device1_20_main']['cmd'](0), by['p3e_X_on_V_device2_30_main']['cmd'](0)
    assert f[f.index('--subset') + 1] == 'ddpm' and '--file_lists' not in f and f[f.index('--snr_db') + 1] == '20'
    assert v[v.index('--file_lists') + 1].endswith('lists_drive.json') and v[v.index('--sensor_device') + 1] == 'device2'
    for cmd in (f, v):
        assert cmd[cmd.index('--sensor_config') + 1].endswith('config_flower_drive_mix.json')
        assert cmd[cmd.index('--prior') + 1].endswith('linear_prior_mix_flower_drive.npz')
        assert cmd[cmd.index('--regress') + 1].endswith('regress_fam_l1_flowerdrive_mixprior_b64/checkpoint_epoch_61.pth')
        assert cmd[cmd.index('--methods') + 1:][:2] == ['L', 'D']
    assert by['p3e_X_on_F_device1_20_main']['needs'][0].endswith('regress_fam_l1_flowerdrive_mixprior_b64/DONE')


def test_run_arguments_check(tmp_path):
    from scripts.sensor import check_run_args as CA
    ref = dict(mode='regress_fam', seed=42, lr=1e-4, prior='/a/b/linear_prior_R1.npz', save_dir='/x/runs/r42', device='cuda:0', file_lists=None)
    run = dict(ref, seed=43, prior='/c/linear_prior_R1.npz', save_dir='/y/runs/r43', device='cuda:5', file_lists='', resume='auto', pixel_scenario='')
    assert CA.differences(run, ref, ['seed', 'save_dir', 'device']) == {}          # paths by their last part, missing = empty
    assert set(CA.differences(dict(run, lr=2e-4), ref, ['seed', 'save_dir', 'device'])) == {'lr'}
    assert set(CA.differences(run, ref, ['save_dir', 'device'])) == {'seed'}
    for name, a in (('ref', ref), ('run', run)):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'args.json').write_text(json.dumps(a))
    out = tmp_path / 'chk' / 'r.json'
    CA.main(['--run', str(tmp_path / 'run'), '--ref', str(tmp_path / 'ref'), '--allow', 'seed', 'save_dir', 'device', '--out', str(out)])
    assert json.loads(out.read_text())['allowed_differences']['seed'] == dict(run=43, ref=42)
    with pytest.raises(SystemExit, match='differs'):
        CA.main(['--run', str(tmp_path / 'run'), '--ref', str(tmp_path / 'ref'), '--allow', 'save_dir', '--out', str(tmp_path / 'no.json')])
    assert not (tmp_path / 'no.json').exists()
    (tmp_path / 'run' / 'args.json').write_text(json.dumps(dict(run, num_epochs=100)))
    (tmp_path / 'ref' / 'args.json').write_text(json.dumps(dict(ref, num_epochs=100)))
    args = ['--run', str(tmp_path / 'run'), '--ref', str(tmp_path / 'ref'), '--allow', 'seed', 'save_dir', 'device', '--require_done']
    with pytest.raises(SystemExit, match='not finished'):
        CA.main(args + ['--out', str(tmp_path / 'a.json')])                    # no DONE
    (tmp_path / 'run' / 'DONE').write_text('100')
    CA.main(args + ['--out', str(tmp_path / 'b.json')])
    (tmp_path / 'run' / 'STOPPED').write_text('{}')                            # a wall-clock stop also writes DONE
    with pytest.raises(SystemExit, match='not finished'):
        CA.main(args + ['--out', str(tmp_path / 'c.json')])
