"""Spec 2026-12-21 spatial-linear-baseline: the prior file, the dataset and evaluation with it, the frequency kernel of B+f, the
reports, the pilot's rules and the queue."""
import json
import os
import re

import numpy as np
import pytest
import torch
from scipy.fft import dctn

from data_loader import hfd_sensor_sim as DS
from data_loader import spatial_mmse as SM
from data_loader.linear_estimate import expand_matrix, load_prior
from data_loader.sensor_config import check_prior_file, default_training_fields, load_config
from data_loader.sensor_forward import guidance_operator, sigma_from_snr
from data_loader.warmstart_paths import file_sha256
from model import posterior_draw as PD
from scripts.sensor import compare_flower_seeds as CFS
from scripts.sensor import compare_spatial_baseline as CS
from scripts.sensor import make_spatial_prior as MS
from scripts.sensor import pilot_spatial_repair as PR
from scripts.sensor import queue_spatial_baseline as QS
from scripts.sensor import sd_eval as SE
from scripts.sensor import spatial_records as N
from scripts.sensor.compare_two_domains import SETTINGS, record_names

A = expand_matrix(np.linspace(451, 855, 31), 64)


# ----------------------------------------------------------------------------- the prior file and the dataset
@pytest.fixture(scope='module')
def built(fake_sensor_root, synthetic_prior, tmp_path_factory):
    tmp = tmp_path_factory.mktemp('spatial')
    np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    (tmp / 'c.json').write_text(json.dumps(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30,
                                                n_files_P_y=1, created='now', prior_path='lin.npz')))
    args = ['--domain', 'flower', '--data_root', fake_sensor_root, '--base_config', str(tmp / 'c.json'), '--base_prior', str(tmp / 'lin.npz'),
            '--out', str(tmp / 'w.npz'), '--config_out', str(tmp / 'cw.json')]
    MS.main(args)
    return fake_sensor_root, str(tmp / 'w.npz'), load_config(str(tmp / 'cw.json')), args, load_config(str(tmp / 'c.json'))


def test_prior_file_and_config(built):
    root, path, cfg, args, base = built
    p = load_prior(path)
    SM.check_spatial(p); check_prior_file(cfg, path)
    assert cfg['prior_kind'] == SM.KIND and cfg['P_y'] == base['P_y'] and p['bins'].shape == (16, 16) and float(p['s']) == 3e-7
    assert p['snap_var'].shape == (len(SM.SNR_GRID), 16, 16, 64) and p['snap_U'].shape == (256, 256)
    with pytest.raises(FileExistsError):
        MS.main(args)


@pytest.mark.parametrize('mode', ['sequential', 'snapshot'])
def test_dataset_items_hold_the_spatial_estimate(built, mode):
    root, path, cfg, _, _ = built
    ds = DS.HFDSensorSim(root, 'train', cfg, setting=dict(mode=mode, snr_db=30.0), prior_path=path)
    it, p = ds[0], load_prior(path)
    x, s = SM.spatial_maps(SM.SpatialPosterior(p, ds.R, ds.A), it['y'], None if mode == 'sequential' else it['mask'], it['sigma'])
    np.testing.assert_allclose(it['x0_hat'], x, atol=1e-5); np.testing.assert_allclose(it['s_raw'], s, atol=1e-5)
    assert np.array_equal(it['s_post'], np.maximum(it['s_raw'], ds.s_floor_tr)) and 'w_mix' not in it and ds.checkpoint_extra()['prior_kind'] == SM.KIND
    other = DS.HFDSensorSim(root, 'train', cfg, device='device2', setting=dict(mode=mode, snr_db=30.0), prior_path=path)
    assert other.post._snap is None and not np.allclose(other[0]['x0_hat'], it['x0_hat'])                   # device 1's tables are not used
    lin = DS.HFDSensorSim(root, 'train', built[4], setting=dict(mode=mode, snr_db=30.0), prior_path=args_prior(built))
    assert np.array_equal(lin[0]['y'], it['y'])                                                            # the same measurement as with the linear prior


def args_prior(built):
    return built[3][built[3].index('--base_prior') + 1]


def test_scenarios_with_a_spatial_prior(built):
    root, path, cfg, _, _ = built
    from scripts.sensor.scenarios_3b import SCENARIOS
    get = lambda n: DS.HFDSensorSim(root, 'train', cfg, setting=dict(mode='sequential', snr_db=SCENARIOS[n]['snr_db']), prior_path=path, scenario=SCENARIOS[n]['scenario'],
                                    scenario_consts=dict(mean_y=1.0, y_max=[1.0] * 30, quantiles={}))
    a, b = get('states_5_20')[0], get('stride_4_30')[0]
    assert a['x0_hat'].shape == b['x0_hat'].shape == (16, 16, 64) and a['s_raw'].min() > 0 and b['s_raw'].max() == 0
    ds = get('stride_4_30')
    with pytest.raises(ValueError, match=r"only \('L',\)"):
        SE.check_mixture_methods(ds, ['L', 'D'])
    SE.check_mixture_methods(get('states_5_20'), ['L', 'D'])
    with pytest.raises(ValueError, match='white Gaussian'):
        get('poisson_30')


# ----------------------------------------------------------------------------- the frequency kernel
def _world(n=6, C=4, O=3, seed=0):
    rng = np.random.default_rng(seed)
    bins = SM.radial_bins(n, n)
    S = np.stack([(lambda q: q @ q.T)(rng.normal(size=(C, C)) * 0.3 / (1 + b)) for b in range(bins.max() + 1)])
    return rng, bins, S, torch.tensor(rng.normal(size=(O, C))), torch.tensor(rng.normal(size=O))


def test_dct_matrix():
    x = np.random.default_rng(0).normal(size=(5, 7))
    np.testing.assert_allclose(PD.dct_matrix(5) @ x @ PD.dct_matrix(7).T, dctn(x, norm='ortho'), atol=1e-12)


def test_frequency_draw_is_the_exact_posterior():
    rng, bins, S, H, b = _world()
    n, C, O, s2 = 6, 4, 3, 0.05
    s, y = torch.tensor(rng.normal(size=(2, C, n, n)) * 0.1), torch.tensor(rng.normal(size=(2, O, n, n)))
    D = np.kron(PD.dct_matrix(n), PD.dct_matrix(n))                              # dense covariance of the error field, pixel-major
    K = sum(np.kron(D[bins.ravel() == q].T @ D[bins.ravel() == q], S[q]) for q in range(len(S)))
    G = np.kron(np.eye(n * n), H.numpy())
    gain = K @ G.T @ np.linalg.inv(G @ K @ G.T + s2 * np.eye(n * n * O))
    flat = lambda t: t.permute(0, 2, 3, 1).reshape(2, -1).numpy()
    want = flat(s) + (flat(y - b[None, :, None, None] - torch.einsum('oc,bchw->bohw', H, s))) @ gain.T
    np.testing.assert_allclose(flat(PD.frequency_draw(s, H, b, y, s2, S, bins, clamp=None)), want, atol=1e-10)
    big = s[:1].expand(4000, -1, -1, -1), y[:1].expand(4000, -1, -1, -1)
    d = PD.frequency_draw(big[0], H, b, big[1], s2, S, bins, seed=1, clamp=None).permute(0, 2, 3, 1).reshape(4000, -1).numpy()
    P = K - gain @ G @ K
    np.testing.assert_allclose(d.mean(0), want[0], atol=5 * np.sqrt(P.diagonal().max() / 4000)); np.testing.assert_allclose(d.var(0), P.diagonal(), rtol=0.15)


def test_one_covariance_for_every_bin_is_the_pixel_kernel():
    rng, bins, S, H, b = _world()
    s, y = torch.tensor(rng.normal(size=(1, 4, 6, 6)) * 0.1), torch.tensor(rng.normal(size=(1, 3, 6, 6)))
    f = PD.frequency_draw(s, H, b, y, 0.05, np.stack([S[1]] * len(S)), bins)
    np.testing.assert_allclose(f.numpy(), PR.pixel_mean(s, H, b, y, 0.05, S[1]).numpy(), atol=1e-10)
    many = torch.stack([PD.posterior_draw(s, H, b, y, 0.05, S[1], seed=k, clamp=None) for k in range(3000)]).mean(0)
    np.testing.assert_allclose(many.clamp(-1, 1).numpy(), PR.pixel_mean(s, H, b, y, 0.05, S[1]).numpy(), atol=0.05)


def test_frequency_covariance_fit_and_file(tmp_path):
    rng, bins, S, H, b = _world()
    root = np.stack([np.linalg.cholesky(q + 1e-12 * np.eye(4)) for q in S])
    z = np.einsum('hwcd,nhwd->nhwc', root[bins], rng.normal(size=(4000, 6, 6, 4)))
    r = np.einsum('kp,nklc,lq->ncpq', PD.dct_matrix(6), z, PD.dct_matrix(6))
    T, q = PD.frequency_error_covariance(r)
    np.testing.assert_allclose(T, S, atol=0.1 * np.abs(S).max()); assert np.array_equal(q, bins)
    few, _ = PD.frequency_error_covariance(r[:40])                                # 40 cubes: bins 0-2 hold 40, 120, 240 < 310 <= 400 (cumulative)
    own = [np.trace(np.einsum('ni,nj->ij', *(2 * [np.moveaxis(z[:40][:, bins == b] - 0, 1, 1).reshape(-1, 4)]))) for b in range(3)]
    assert few[0].shape == (4, 4) and np.allclose(few[0] / np.trace(few[0]), few[1] / np.trace(few[1])) and not np.allclose(few[3] / np.trace(few[3]), few[0] / np.trace(few[0]))
    assert np.trace(few[1]) == pytest.approx(own[1] / (40 * (bins == 1).sum()), rel=0.05)
    with pytest.raises(ValueError, match='do not hold'):
        PD.frequency_error_covariance(r[:2])
    np.savez(tmp_path / 'k.npz', Sigma_bins=S, bins=bins, meta=np.array(dict(uncond_sha256='u'), dtype=object))
    T, q, m = PD.load_frequency_kernel(str(tmp_path / 'k.npz'))
    assert np.array_equal(T, S) and np.array_equal(q, bins) and m['uncond_sha256'] == 'u'
    with pytest.raises(ValueError, match='is a frequency kernel'):
        PD.load_kernel(str(tmp_path / 'k.npz'))
    np.savez(tmp_path / 'p.npz', Sigma_e=np.eye(4))
    with pytest.raises(ValueError, match='is not a frequency kernel'):
        PD.load_frequency_kernel(str(tmp_path / 'p.npz'))


def test_Bf_is_opt_in_and_needs_its_kernel():
    ns = lambda **k: SE.get_parser().parse_args(['--name', 'n', '--snr_db', '30', '--uncond', 'u'] + [x for a, v in k.items() for x in ([f'--{a}'] + v)])
    assert SE.resolve_methods(ns(f_kernel=['f'])) == ['L', 'B']
    assert SE.resolve_methods(ns(f_kernel=['f'], methods=['B', 'Bf'])) == ['B', 'Bf']
    for bad in (ns(methods=['Bf']), ns(f_kernel=['f'], methods=['Bf'], mode=['snapshot'])):
        with pytest.raises(ValueError, match='Bf needs'):
            SE.resolve_methods(bad)


# ----------------------------------------------------------------------------- the reports
FILES = {d: [f'{d}/S{i // 4:02d}/S{i // 4:02d}_{i}.mat' for i in range(48)] for d in 'FV'}


def _records(scale, swap=()):
    """Records whose RMSE is scale(name, method) times a per-cube difficulty."""
    rng = np.random.default_rng(0)
    hard = {f: np.exp(rng.normal(0, 0.3)) for v in FILES.values() for f in v}

    def load(name):
        dom = 'V' if '_on_V_' in name or name.startswith(('w1_DW_V', 'w1_Bf_V')) else 'F'
        noise = np.random.default_rng(abs(hash(name)) % 2 ** 32).normal(0, 0.01, 48)
        row = lambda m: (scale(name, m) * np.array([hard[f] for f in FILES[dom]]) * np.exp(noise)).tolist()
        pc = {m: dict(mean_rmse_pct=row(m), crps=row(m), cov90=[0.9] * 48) for m in ('L', 'B', 'Bp', 'Bf')}
        pc.update(D=dict(rmse_pct=row('D')), DT=dict(rmse_pct=row('DT')), L_interp_plain=dict(rmse_pct=row('Li')))
        own = 'FV'.index(dom)
        w = [[float(k == (1 - own if i in swap else own)) for k in (0, 1)] for i in range(48)]
        snr = re.search(r'(\d+)(?:_main|_Bp|_B|_DT|_interp)?$', name)
        return dict(name=name, files=FILES[dom], setting=dict(sigma=0.1), per_cube=pc, mix_weights=w, provenance=dict(checkpoints={}), _=snr)
    return load


def test_part_a_names_the_winner():
    base = lambda name, m: dict(L=1.0 if name.startswith('w_') else 5.0, D=1.5, Bp=1.3, DT=0.8, Li=2.0).get(m, 1.0) * (4.0 if re.match(r'w_(F_on_V|V_on_F)', name) else 1.0)
    r, _ = CS.part_a(_records(base), FILES)
    assert r['main'] == dict(D_F='W', Bp_F='W', D_V='W', Bp_V='W')
    assert len(r['by_seed'][f'V_{CS.MEAN}']['per_seed']) == 2 and r['by_folder'][CS.MEAN]['others']['n'] == 48
    e = r['specialists'][f'D_over_W_F_{CS.MEAN}']
    assert e['ratio'] == pytest.approx(1.5, rel=0.02) and e['runs'] == [6, 1] and e['wins_of_b'] == 48
    assert r['pixel_patterns']['DT_over_W_stride_4_30']['verdict'] == 'DT' and r['pixel_patterns']['L_interp_over_W_dead_50']['ratio'] == pytest.approx(2, rel=0.02)
    assert len(r['changed_sensor']) == 28 and len(r['snapshot']) == 10 and r['wrong_prior']['F_device1_30'] == pytest.approx(4, rel=0.02)
    assert r['uncertainty']['F_device1_30']['crps_Bp_over_W']['ratio'] == pytest.approx(1.3, rel=0.02) and r['uncertainty']['cubes_given_the_other_prior']['F_device1_30'] == 0
    assert r['predictions']['6'] is True and r['predictions']['2'] is False
    r2, _ = CS.part_a(_records(base, swap=(0, 1, 2)), FILES)
    assert r2['uncertainty']['cubes_given_the_other_prior']['V_device1_20'] == 3
    assert r2['joint'][f'D_M_over_W_F_{CS.MEAN}']['ratio'] == pytest.approx(1.5 / 4 ** (3 / 48), rel=0.02)      # those cubes got the wrong prior


def test_part_b_and_seed_variation():
    base = lambda name, m: 0.9 * (1.1 if '_s43_' in name else 1 / 1.1 if '_s42_' in name else 1.0) if name.startswith('w1_DW') and m == 'D' else dict(L=1.0, Bf=1.2, D=1.5, Bp=1.3).get(m, 1.0)
    r, _ = CS.part_b(_records(base), FILES)
    assert r['main'] == dict(D_W_F='undecided', Bf_F='W', D_W_V='undecided', Bf_V='W')          # 10 % better on average, but the seeds differ by 21 %
    assert sorted(r['by_seed'][f'F_{CS.MEAN}']) == ['42', '43', '44'] and r['by_seed'][f'F_{CS.MEAN}']['43'] == pytest.approx(0.99, rel=0.02)
    assert r['against_original'][f'Bf_over_Bp_F_{CS.MEAN}']['verdict'] == 'Bf' and r['Bf_over_DW']['F_device1_30']['ratio'] == pytest.approx(1.2 / 0.9, rel=0.02)
    e = CS.contrast([np.full(8, 0.1)], [np.zeros(8)], FILES['F'][:8])
    assert e['df'] == float('inf') or e['df'] >= 1
    assert CS.winner(dict(lo=0.1, hi=0.2), 'D', 'W') == 'W' and CS.winner(dict(lo=-0.2, hi=-0.1), 'D', 'W') == 'D' and CS.winner(dict(lo=-0.1, hi=0.1), 'D', 'W') == 'undecided'


def test_a_pooled_seed_variance_decides_what_two_seeds_cannot():
    f = FILES['V']; rng = np.random.default_rng(0); cube = lambda m: m + rng.normal(0, 0.05, 48)
    d, w = [cube(0.26), cube(0.18)], [np.zeros(48)]                              # two seeds, both about 25 % worse than W
    j = [[cube(x) for x in rng.normal(0, 0.05, 6)] for _ in range(2)]
    own, v = CS.contrast(d, w, f), CS.seed_variance(d, *j)
    pooled = CS.contrast(d, w, f, var_a=v)
    assert v[1] == 11 and CS.winner(own, 'D', 'W') == 'undecided' and CS.winner(pooled, 'D', 'W') == 'W' and pooled['ratio'] == own['ratio']
    s2, df = CS.seed_variance([np.full(3, 0.0), np.full(3, 0.2)], [np.full(3, x) for x in (0.0, 0.1, 0.2)])
    assert df == 3 and s2 == pytest.approx((1 * 0.02 + 2 * 0.01) / 3)
    one = CS.contrast(d[:1], w, f, var_a=(0.04, 5))                               # a single run can borrow a variance
    assert one['se_run'] == pytest.approx(0.2) and CS.contrast(d[:1], w, f)['se_run'] == 0


def test_gate_and_halves():
    mk = lambda v, hi: dict(verdict=v, hi=hi)
    res = dict(against_W={f'{k}_{CS.MEAN}': mk('W', 0.3) for k in ('F_D_W', 'F_Bf', 'V_D_W', 'V_Bf')})
    assert PR.gate(res) == dict(open=False, by=[])
    res['against_W'][f'V_D_W_{CS.MEAN}'] = mk('D_W', -0.01); res['against_W'][f'F_Bf_{CS.MEAN}'] = mk('undecided', 0.01)
    assert PR.gate(res) == dict(open=True, by=['V_D_W'])
    h = PR.halves(FILES['F'])
    assert 20 <= h.sum() <= 28 and all(len(set(h[i:i + 4])) == 1 for i in range(0, 48, 4)) and np.array_equal(h, PR.halves(FILES['F']))


def test_diffusion_variants_reward_the_right_kernel(small_R):
    """Guided draws that are off by a smooth field: the frequency kernel averages the readings' noise, the pixel kernel cannot."""
    rng = np.random.default_rng(0)
    H, b = guidance_operator(small_R, A)
    basis = A @ rng.normal(size=(31, 3)); f = [f'x/S{i // 2:02d}/S{i // 2:02d}_{i}.mat' for i in range(48)]
    err = np.einsum('ck,nk->nc', basis, rng.normal(size=(48, 3)))[:, :, None, None] * 0.02 * np.ones((1, 1, 16, 16))
    draws = np.zeros((2, 48, 64, 16, 16), np.float32); truth = (draws[0] + err).astype(np.float32)
    y = np.einsum('oc,nchw->nohw', H, truth) + b[None, :, None, None] + 0.3 * rng.normal(size=(48, 30, 16, 16))
    z = dict(draws=draws, truth=truth, y=y.astype(np.float32), H=H, b=b, sigma=0.3)
    S = PD.pooled_error_covariance(truth)
    out = PR.diffusion_variants(z, z, S, PR.halves(f), 'cpu')
    assert set(out) == {'B', 'Bp', 'Bf', 'Bf_20dB_kernel'} and out['Bf'].mean() < 0.5 * out['Bp'].mean() and out['Bp'].mean() < out['B'].mean()


# ----------------------------------------------------------------------------- the queue
def test_queue_makes_every_record_the_reports_read():
    J = QS.jobs(); made = {j['out'] for j in J}; names = [j['name'] for j in J]
    asked = set()

    def load(name):
        asked.add(name)
        return _records(lambda n, m: 1.0)(name)
    CS.part_a(load, FILES); CS.part_b(load, FILES)
    new = {n for n in asked if n.startswith(('w_', 'w1_'))}
    assert len(names) == len(set(names)) and new and {QS.Q.rec(n) for n in new} <= made
    old = [n for n in asked - new]
    assert len(old) > 100 and all(re.match(r'(e\d|g_|p3)', n) for n in old)
    by = {j['name']: j for j in J}
    for d in N.DOMS:
        for s in N.DW_SEEDS:
            c = by['train_' + N.dw_run(d, s)]['cmd'](0)
            assert c[c.index('--seed') + 1] == str(s) and N.spatial(d)[1] in c and ('--file_lists' in c) == (d == 'V')
    pilot = by['pilot']['out']
    assert all(pilot in j['needs'] for n, j in by.items() if n.startswith('w1_'))               # no test cube before the pilot is judged
    assert not any(n.startswith(('train', 'w1_', 'kernel')) for n in (j['name'] for j in QS.jobs(('a',))))
    assert {QS.Q.rec(record_names('F', 'F', *SETTINGS[0])[1]), QS.Q.rec(CFS.seed_name('X', 'V', *SETTINGS[0], 47))} <= {QS.Q.rec(n) for n in old}
