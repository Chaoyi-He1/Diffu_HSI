"""The evaluation of section 4 of the Wiener-centred diffusion spec: scores, Gaussian error fields, the solver for missing entries, and the rules
about cubes and records."""
import glob
import importlib
import json
import os
import subprocess

import numpy as np
import pytest
import torch
from scipy import integrate, stats

from data_loader import spatial_mmse as SM
from data_loader.linear_estimate import expand_matrix
from data_loader.sensor_config import default_training_fields
from data_loader.sensor_forward import guidance_operator
from data_loader.warmstart_paths import file_sha256
from model import wiener_diffusion as WD
from model.cube_mean import CubeMean
from model.cube_mean_regressor import CubeMeanRegressor
from model.diffusion_trainer import DiffusionTrainer
from model.residual_wrapper import build_residual_model
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import make_spatial_prior as MS
from scripts.sensor import p5_networks as P5
from scripts.uq import metrics as M

N, L, S, CPU = 16, 31, 6, torch.device('cpu')


@pytest.fixture(scope='module')
def world():
    """A Gaussian field on 16 x 16 cubes, a sensor with 6 states and a trainer, as in test_wiener_diffusion.py."""
    bins = SM.radial_bins(N, N); smooth = np.exp(-0.5 * ((np.arange(L)[:, None] - np.arange(L)[None]) / 6.0) ** 2)
    C = np.stack([(0.3 / (1 + b)) ** 2 * smooth + 1e-6 * np.eye(L) for b in range(bins.max() + 1)]); C[0] *= 5
    prior = dict(kind=np.array(SM.KIND), mu=np.linspace(-0.4, 0.1, L), C_bins=C, bins=bins)
    R = np.exp(-0.5 * ((np.arange(L)[:, None] - np.linspace(3, 27, S)[None]) / 5.0) ** 2) / 6
    A = expand_matrix(); f = WD.WienerField(prior, CPU); H, b = guidance_operator(R, A)
    return dict(field=f, tr=WD.WienerDiffusionTrainer(f, CPU, DiffusionTrainer(device=CPU, n_timesteps=1000).alpha_bars), H=np.asarray(H),
                b=np.asarray(b), post=SM.SpatialPosterior(prior, R, A))


def cubes(f, n, seed=1):
    z = torch.randn((n, f.C, f.H * f.W), generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return f.mu + f.idct(f.spectral(z, torch.sqrt(f.w)[None].expand(n, -1, -1)))


def reading(w, x, sigma, mask=None, seed=2):
    y = torch.einsum('oc,bchw->bohw', torch.as_tensor(w['H']), x) + torch.as_tensor(w['b'])[None, :, None, None]
    y = y + sigma * torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return WD.FieldMeasurement(w['H'], w['b'], y if mask is None else y * mask, sigma, mask)


def masks(kind, n):
    """[n, S, N, N]: a mosaic, the same stride for every cube, or dead pixels of its own for every cube."""
    if kind == 'mosaic':
        ch = np.random.default_rng(3).integers(0, S, N * N); m = np.eye(S)[ch].reshape(N, N, S).transpose(2, 0, 1)[None].repeat(n, 0)
    else:
        p = np.zeros((n, N, N)); g = np.random.default_rng(4)
        if kind == 'stride':
            p[:, ::4, ::4] = 1
        else:
            p[:] = g.random((n, N, N)) > 0.5
        m = np.repeat(p[:, None], S, 1)
    return torch.as_tensor(np.ascontiguousarray(m), dtype=torch.float64)


# ------------------------------------------------------------------------------------------------ scores
def test_crps_of_a_clamped_gaussian_is_the_integral():
    F = lambda z, m, s: stats.norm.cdf((z - m) / s)
    for m, s, x in ((0.0, 0.1, 0.05), (-0.98, 0.1, -1.0), (-1.2, 0.05, -0.99), (0.9, 0.5, 1.0), (0.3, 2.0, -0.4)):
        part = lambda f, a, b: integrate.quad(f, a, b, points=[m] if a < m < b else None)[0]
        want = part(lambda z: F(z, m, s) ** 2, -1, x) + part(lambda z: (1 - F(z, m, s)) ** 2, x, 1)
        t = lambda v: torch.tensor([v], dtype=torch.float64)
        assert float(E.crps_gaussian(t(m), t(s), t(x))) == pytest.approx(want, abs=1e-8)
    # far from the ends: the usual formula
    m, x = torch.rand(50, dtype=torch.float64) - 0.5, torch.rand(50, dtype=torch.float64) - 0.5; s = torch.full((50,), 0.05, dtype=torch.float64)
    np.testing.assert_allclose(E.crps_gaussian(m, s, x).numpy(), M.crps_gaussian(m, s, x), atol=1e-9)
    # and draws of the clamped variable
    z = torch.randn(400000, dtype=torch.float64, generator=torch.Generator().manual_seed(0)).mul(0.1).add(-0.98).clamp(-1, 1)
    a, b = z[:200000], z[200000:]
    t = lambda v: torch.tensor([v]); fair = (a + 0.97).abs().mean() - 0.5 * (a - b).abs().mean()
    assert float(fair) == pytest.approx(float(E.crps_gaussian(t(-0.98), t(0.1), t(-0.97))), rel=0.03)


def test_scores_of_draws_are_those_of_uq_metrics():
    g = torch.Generator().manual_seed(0); d, x = torch.randn((32, 1, 4, 8, 8), generator=g) * 0.2, torch.randn((1, 4, 8, 8), generator=g) * 0.2
    np.testing.assert_allclose(E.crps_draws(d, x).numpy(), M.crps_samples(d.numpy(), x.numpy()), atol=1e-12)
    assert float(E.covered_draws(d, x).mean()) == pytest.approx(M.coverage_samples(d.numpy(), x.numpy())[0.9], abs=1e-12)
    assert float(E.crps_draws(d + 5, torch.ones_like(x)).max()) == 0.0                              # draws beyond the range are clamped


def test_moving_the_draws_costs_no_bias():
    """K draws of N(c + shift, s^2) moved to c score like N(c, s^2) in the mean. Without the correction they would score 1.6 % better (K = 32)."""
    g = torch.Generator().manual_seed(1); n, k, s = 200000, 32, 0.1; x = s * torch.randn(n, generator=g, dtype=torch.float64)
    c = torch.zeros(n, dtype=torch.float64)
    d = 0.3 + s * torch.randn((k, n), generator=g, dtype=torch.float64); want = float(E.crps_gaussian(c, torch.tensor(s), x).mean())
    assert float(E.crps_draws(d, x, c).mean()) == pytest.approx(want, rel=2e-3)
    assert float(E.crps_draws(d - d.mean(0), x).mean()) / want < 0.99


def test_error_field_is_Ws_posterior_and_its_block_means(world):
    f = world['field']; sigma = 0.02; err = E.ErrorField(f, world['H'], sigma); x = cubes(f, 1); m = reading(world, x, sigma)
    y = (m.y + torch.as_tensor(world['b'])[None, :, None, None])[0].permute(1, 2, 0).numpy(); _, sd = world['post'].sequential(y, sigma)
    np.testing.assert_allclose(err.sd().permute(1, 2, 0).numpy(), sd, rtol=1e-5)
    # draws of the scaled field, bin by bin
    c = np.linspace(0.5, 3.0, f.nb); g = torch.Generator().manual_seed(5); z = torch.randn((3000, 64, N * N), generator=g)
    S_ = (f.V * f.w[:, None]) @ f.V.transpose(1, 2); PH = S_ @ torch.as_tensor(world['H']).T
    P = S_ - PH @ torch.linalg.solve(torch.as_tensor(world['H']) @ PH + sigma ** 2 * torch.eye(S, dtype=torch.float64), PH.transpose(1, 2))
    lam, V = torch.linalg.eigh(P)
    root = (V * torch.sqrt(lam.clamp(min=0) * torch.as_tensor(c)[:, None])[:, None]).float()
    e = f.idct(torch.einsum('kcd,bdk->bck', root[f.idx], z).double())
    for n in (1, 8):
        got = E.pool(e, n) if n > 1 else e; want = err.sd(c, n); assert got.shape[1:] == want.shape
        assert float((got.std(0) / want - 1).abs().max()) < 0.09 and abs(float((got.std(0) / want).mean()) - 1) < 0.01
    assert float(err.energy.sum()) == pytest.approx(float((torch.as_tensor(sd, dtype=torch.float64) ** 2).sum()), rel=1e-5)


# ------------------------------------------------------------------------------------------------ missing entries
@pytest.mark.parametrize('kind,direct', [('mosaic', 8000), ('stride', 8000), ('dead', 8000), ('dead', 0), ('stride', 0)])
@pytest.mark.parametrize('sigma', [0.05, 0.002])
def test_the_solver_agrees_with_conjugate_gradients(world, kind, direct, sigma, monkeypatch):
    monkeypatch.setattr(E.MaskedSolver, 'DIRECT', direct); f, tr = world['field'], world['tr']; x = cubes(f, 1).expand(3, -1, -1, -1)
    m = reading(world, x, sigma, masks(kind, 1).expand(3, -1, -1, -1)); solve = E.MaskedSolver(f, m); ns = torch.randn_like(m.y)
    for step in (999, 400, 30, 0):
        g = f.error_eig(tr.s[[step]]) * torch.linspace(0.6, 1.5, f.nb)[None, :, None]; x0 = f.mu + 0.2 * torch.randn_like(x)
        torch.testing.assert_close(solve(f, m, x0, g, noise=ns), WD.condition(f, m, x0, g, noise=ns, tol=1e-11), atol=3e-5, rtol=0)
    assert len(solve.iterations) == (4 if direct == 0 else 0)


def test_the_solver_refuses_what_it_cannot_do(world):
    f = world['field']; x = cubes(f, 2); m = reading(world, x, 0.02, masks('dead', 2)); g = f.w[None]
    with pytest.raises(ValueError, match='share'):
        E.MaskedSolver(f, m)(f, m, f.mu.expand_as(x), g)
    with E.solver(f, m):
        assert isinstance(WD.condition, E.MaskedSolver)
    assert WD.condition.__name__ == 'condition'
    torch.testing.assert_close(E.wiener(f, m), WD.wiener(f, m, tol=1e-10), atol=3e-5, rtol=0)      # W of cubes with masks of their own


@pytest.mark.parametrize('kind', [None, 'mosaic', 'dead'])
def test_draws_and_estimate_are_those_of_the_reviewed_sampler(world, kind):
    f, tr = world['field'], world['tr']; net = lambda x_t, cond, t: -0.1 * cond['x0_hat']; x = cubes(f, 3)
    m = reading(world, x, 0.02, None if kind is None else masks(kind, 3))
    rho = torch.linspace(0.8, 1.3, f.nb).expand(1000, -1); ids = [4, 0, 9]
    want, d = WD.posterior(net, tr, m, 3, 6, rho, cubes=ids, clamp=None, **({} if kind is None else dict(tol=1e-10)))
    b = E.Batch(dict_world(f, tr), m, ids, x, None, None, None); p = E.Prior(b.world, net, 'uncond_w', rho, 3, 6)
    est, got, _ = p.estimate(b, 3); torch.testing.assert_close(got, d, atol=3e-5, rtol=0); torch.testing.assert_close(est, want, atol=3e-5, rtol=0)
    assert p.calls == dict(B_W=18) and list(b._zero) == [(3, 6)]


def dict_world(f, tr):
    from types import SimpleNamespace
    s = WD.SpectralWienerTrainer(f, CPU, tr.alpha_bars)
    return SimpleNamespace(field=f, device=CPU, trainers=dict(uncond_w=tr, uncond_w3=s), U=s.U, clock=lambda: 0.0, dom='F')


def test_error_energy_of_the_untrained_prior_is_Ws(world):
    """The estimate of the zero network is W whatever the number of draws, so the scale is 1; a network adds the noise of K draws, not of k_rho."""
    f, tr = world['field'], world['tr']; w = dict_world(f, tr); sigma = 0.02; x = cubes(f, 40); m = reading(world, x, sigma)
    b = E.Batch(w, m, list(range(40)), x, None, None, None)
    p = E.Prior(w, WD.zero_net, 'uncond_w', n_draws=8, steps=4, k_rho=2); err = E.ErrorField(f, world['H'], sigma)
    clamped = E.wiener(f, m).clamp(-1, 1) - x; torch.testing.assert_close(p.error_energy(b)['B_W'], E.bin_energy(f, clamped), rtol=1e-6, atol=1e-6)
    c = E.bin_energy(f, E.wiener(f, m) - x) / (40 * err.energy)
    assert float((c - 1).abs().max()) < 0.35 and abs(float((c * err.energy).sum() / err.energy.sum()) - 1) < 0.05
    net = lambda x_t, cond, t: 0.6 * torch.sin(40 * x_t)
    got = [E.Prior(w, net, 'uncond_w', n_draws=8, steps=4, k_rho=k).error_energy(b)['B_W'].sum() for k in (2, 8)]
    assert float(got[0] / got[1]) == pytest.approx(1, abs=0.03)


# ------------------------------------------------------------------------------------------------ the whole chain on a small data set
@pytest.fixture(scope='module')
def small(fake_sensor_root, synthetic_prior, tmp_path_factory):
    tmp = tmp_path_factory.mktemp('p5'); np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    (tmp / 'c.json').write_text(json.dumps(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={},
                                                e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='lin.npz')))
    MS.main(['--domain', 'flower', '--data_root', fake_sensor_root, '--base_config', str(tmp / 'c.json'), '--base_prior', str(tmp / 'lin.npz'),
             '--out', str(tmp / 'w.npz'), '--config_out', str(tmp / 'cw.json')])
    # W_mix with one component is W
    w = E.World('F', 'cpu', fake_sensor_root, (str(tmp / 'cw.json'), str(tmp / 'w.npz')), mixture=str(tmp / 'w.npz'))
    return w, sorted(glob.glob(os.path.join(fake_sensor_root, 'MatFlower60', 'Train', 'P02[23]', '*_1.mat')))[:3], E.Setting(w, 'device1_30')


class FlatMean:
    """A cube-mean part that takes the bin 0 from W."""

    def __init__(self, field):
        self.field = field

    def replace(self, xhat, meas):
        return xhat + (WD.wiener(self.field, meas).mean((2, 3), keepdim=True) - xhat.mean((2, 3), keepdim=True))


def test_every_group_in_every_kind_of_setting(small):
    w, files, _ = small; net = lambda x, cond, t: torch.full_like(x, 0.2)
    groups = [E.Classical(w, E.load_field_mixture(w.mixture_path), 4), E.Regressor(w, 'D_WR', net, net, FlatMean(w.field)),
              E.Prior(w, lambda x, c, t: 0.05 * c['x0_hat'], n_draws=4, steps=3, k_rho=2)]
    for name in ('device1_30', 'device2_30', 'shift_2', 'states_5_20', 'stride_4_30', 'dead_50', 'device1_snapshot_30'):
        st = E.Setting(w, name); live = groups if st.closed else [groups[0], groups[2]]
        scales = E.measured_scale(st, live, files) if name in E.SCALED else {}
        out = [E.score(st, files, live, scales)[i][0] for i in range(len(live))]; every = {m: d for a in out for m, d in a.items()}
        assert set(every) == ({'W', 'W_mix', 'D_WR', 'D_WR+cm', 'B_W'} if st.closed else {'W', 'B_W'})
        for m, d in every.items():
            from scripts.sensor.compare_wiener_diffusion import expected_metrics
            want = [q for q in expected_metrics(name, m) if '16x16' not in q]; assert set(want) <= set(d), (name, m, set(want) - set(d))
            assert all(len(d[q]) == 3 and np.isfinite(d[q]).all() for q in want) and len(d['energy']['bin 0']) == 3
            assert np.allclose(d['rmse_pct'], 50 * np.sqrt(np.array(d['energy']['all']) / (64 * N * N)))
        if st.closed:
            np.testing.assert_allclose(every['W']['rmse_pct'], every['W_mix']['rmse_pct'], rtol=1e-5)
        # W is the estimate of the earlier records, also where the numpy solve is skipped
        else:
            ds = E.HFDSensorSim(w.data_root, 'test', w.cfg, device='device1', setting=dict(mode=st.info['mode'], snr_db=30.0),
                                prior_path=w.prior_path, scenario=st.info['scenario']); ds.img_list = files
            it = ds[0]
            assert every['W']['rmse_pct'][0] == pytest.approx(50 * np.sqrt(np.mean((np.clip(it['x0_hat'], -1, 1).astype(float) - it['x']) ** 2)),
                                                              rel=1e-4)
    assert st.info['scenario'] is None and groups[2].calls == dict(B_W=4 * 3)
    with pytest.raises(ValueError, match='Gaussian noise'):
        E.Setting(w, 'poisson_30')


def test_scores_do_not_depend_on_the_batches(small, monkeypatch):
    w, files, st = small; g = [E.Classical(w, E.load_field_mixture(w.mixture_path), 3), E.Prior(w, lambda x, c, t: 0.05 * c['x0_hat'], n_draws=3, steps=3)]
    a = E.score(st, files, g, {}); monkeypatch.setattr(E, 'CHUNK', 1)
    b = [E.Setting(w, 'device1_30')]; monkeypatch.setattr(E.Setting.batches, '__defaults__', (1,)); c = E.score(b[0], files, g, {})
    for (p, _), (q, _) in zip(a, c):
        for m in p:
            np.testing.assert_allclose(p[m]['rmse_pct'], q[m]['rmse_pct'], rtol=1e-6)
            np.testing.assert_allclose(p[m]['crps'], q[m]['crps'], rtol=1e-5)


# ------------------------------------------------------------------------------------------------ names, cubes, records
def test_names_and_groups(monkeypatch):
    runs = lambda *kinds: [f'{k}_s{s}' for k in kinds for s in (42, 43, 44)]
    assert E.groups_of('V', 'device1_60') == ['classical'] + runs('D_W', 'D_WA', 'B_W')
    assert E.groups_of('F', 'shift_1') == ['classical'] + runs('D_W', 'D_WA', 'D_WR', 'B_W')
    assert E.groups_of('F', 'dead_50') == ['classical', 'B_W_s42', 'B_W_s43', 'B_W_s44'] and len(E.PRIMARY['F']) == 19 and len(E.SECONDARY['F']) == 10
    assert E.run_name('V', 'B_W', 43) == E.P.B_W['V'].replace('s42', 's43') and E.run_name('F', 'D_W', 44) == E.N.dw_run('F', 44)
    assert E.parse_group('D_WA_s43') == ('D_WA', 43)
    name = lambda *a: os.path.basename(E.cube_mean_file(*a))
    assert name('F', 'D_WR', 44) == 'cube_mean_regressor_flower_random_s44.pt' and name('V', 'B_W', 42) == 'cube_mean_drive_s42.pt'
    for bad in ('D_X_s42', 'B_W', 'B_W_sx'):
        with pytest.raises(ValueError):
            E.parse_group(bad)
    monkeypatch.setattr(E, 'SEEDS', dict(E.SEEDS, F=(42, 43, 44, 45, 46)))                # a dataset has its own number of runs
    assert len(E.groups_of('F', 'shift_1')) == 21 and len(E.groups_of('F', 'dead_50')) == 6 and len(E.groups_of('V', 'device1_60')) == 10


def test_existing_records_are_refused_or_left_out():
    have = {'p5_fresh_F_device1_60_B_W_s42'}; ex = have.__contains__
    with pytest.raises(FileExistsError):
        E.plan('F', ['fresh', 'old'], ['device1_60'], ['all'], ex)
    (s, todo), = E.plan('F', ['fresh', 'old'], ['device1_60'], ['all'], ex, missing=True)
    assert todo['B_W_s42'] == ['old'] and todo['classical'] == ['fresh', 'old'] and len(todo) == 13
    assert E.plan('F', ['fresh'], ['device1_60'], ['B_W_s42'], ex, missing=True) == []
    (_, few), = E.plan('F', ['fresh'], ['dead_50'], ['classical', 'D_W', 'B_W'], ex); assert list(few) == ['classical', 'B_W_s42', 'B_W_s43', 'B_W_s44']
    for bad in (dict(settings=['dead_50'], dom='V'), dict(settings=['primary', 'device1_60'], dom='F'), dict(groups=['D_WR'], dom='V'),
                dict(settings=['poisson_30'], dom='F')):
        with pytest.raises(ValueError):
            E.plan(**dict(dict(cubes=['fresh'], settings=['device1_60'], groups=['all'], exists=ex, missing=True), **bad))


def test_test_cubes_are_scored_as_the_spec_fixes_it(tmp_path, monkeypatch):
    base = ['--dom', 'F', '--settings', 'device1_60']; monkeypatch.setattr(E, 'test_files', lambda *a: pytest.fail('a test cube was asked for'))
    monkeypatch.setattr(E, 'World', lambda *a: pytest.fail('too far'))
    for extra in (['--epoch', '3'], ['--K', '8'], ['--steps', '10'], ['--limit', '4'], ['--n_rho', '8'], ['--out_dir', str(tmp_path)]):
        with pytest.raises(ValueError, match='as the spec fixes it'):
            E.main(base + ['--cubes', 'fresh'] + extra)
    with pytest.raises(ValueError, match='on their own'):
        E.main(base + ['--cubes', 'fresh', 'clean'])
    for d in ([], ['--out_dir', E.SE.EVAL_DIR]):
        with pytest.raises(ValueError, match='out_dir'):
            E.main(base + d)
    def closed(dom):
        raise ValueError('gate asked')
    monkeypatch.setattr(E, 'check_gate', closed, raising=True)
    with pytest.raises(ValueError, match='gate asked'):                                  # before any list of test cubes is opened (test_files would fail)
        E.main(base + ['--cubes', 'fresh', 'old'])
    monkeypatch.setattr(E, 'check_gate', lambda dom: None); monkeypatch.setattr(P5, 'SENSOR_DIR', str(tmp_path))
    with pytest.raises(ValueError, match='before the networks are frozen'):
        E.main(base + ['--cubes', 'fresh', 'old'])
    (tmp_path / 'p5_networks_F.json').write_text('{}')

    def dirty():
        raise ValueError('tree asked')
    monkeypatch.setattr(E, 'check_tree', dirty)
    with pytest.raises(ValueError, match='tree asked'):
        E.main(base + ['--cubes', 'old'])


def test_the_gate_of_the_pilot(tmp_path):
    p = tmp_path / 'pilot.json'
    with pytest.raises(ValueError, match='pilot'):
        E.check_gate('F', str(p))
    p.write_text(json.dumps(dict(gate=['V']))); E.check_gate('V', str(p))
    with pytest.raises(ValueError, match='closed'):
        E.check_gate('F', str(p))


def test_a_checkpoint_of_another_kind_is_refused(small, tmp_path, monkeypatch):
    w = small[0]; monkeypatch.setattr(E, 'run_dir', lambda run: str(tmp_path))
    meta = dict(mode='regress_fam', base_channels=8, prior_sha256=w.prior_sha, args=dict(seed=42), augment_cubes=True)
    want = dict(mode='regress_fam', seed=42, augment_cubes=True, random_sensor=False)
    for change in (dict(prior_sha256='x'), dict(args=dict(seed=43)), dict(augment_cubes=False), dict(random_sensor=dict(a=1)),
                   dict(mode='uncond_w3')):
        torch.save(dict(meta=dict(meta, **change), model_state_dict={}), tmp_path / 'checkpoint_epoch_5.pth')
        with pytest.raises(ValueError, match='does not fit'):
            E.checkpoint(w, 'run', 5, want)


# ------------------------------------------------------------------------------------------------ the files, the manifest and the order of a run
def part_file(w, kind, path, **change):
    """A cube-mean file by the official recipe, untrained; change: other values, None: the key is missing."""
    m = (CubeMean if kind == 'B_W' else CubeMeanRegressor)(w.field, 4)
    st = dict(m.state(), dom='F', seed=42, steps=8000, far=0.3, n_train=9000, prior_sha256=w.prior_sha, monitoring_loss=[0.5] * 4, git_head='abc')
    st.update({} if kind == 'B_W' else dict(sensors='random' if kind == 'D_WR' else 'device1', sensor_config_sha=E.training_sha(w.cfg)))
    torch.save({k: v for k, v in dict(st, **change).items() if v is not None}, path)


@pytest.fixture
def section4(small, tmp_path, monkeypatch):
    """A complete section 4 of small untrained networks with one seed per method (D_W: epoch 3, with its part 5; B_W: 4), and the monitoring cubes in the
    place of the test cubes. events: what main() did, in order."""
    w, files, _ = small; run = lambda name: str(tmp_path / 'runs' / name); events = []; epochs = {('B_W', False): 4, ('D_W', False): 3, ('D_W', True): 5}
    kind_of = lambda name: 'B_W' if name.startswith('uncond') else 'D_W'
    for kind, epoch in {(k, e) for (k, _), e in epochs.items()}:
        mode = 'uncond_w3' if kind == 'B_W' else 'regress_fam'; torch.manual_seed(epoch); d = run(E.run_name('F', kind, 42)); os.makedirs(d, exist_ok=True)
        meta = dict(mode=mode, base_channels=8, prior_sha256=w.prior_sha, args=dict(seed=42), sensor_device='device1', sensor_config_sha=E.training_sha(w.cfg))
        torch.save(dict(meta=meta, model_state_dict=build_residual_model(mode, 8).state_dict()), f'{d}/checkpoint_epoch_{epoch}.pth')
    for kind in ('B_W', 'D_W'):
        part_file(w, kind, tmp_path / f'{kind}.pt')
    (tmp_path / 'fresh.json').write_text('{}'); real = {k: getattr(E, k) for k in ('make_group', 'measured_scale', 'score')}

    def log(what, f, name):
        return lambda *a, **k: (events.append(f'{what} {name(a)}'), f(*a, **k))[1]
    for where, name, value in (
            (P5, 'SENSOR_DIR', str(tmp_path)), (E, 'SEEDS', dict(F=(42,), V=(42,))), (E, 'KINDS', dict(F=('D_W',), V=('D_W',))), (E, 'K', 3),
            (E, 'STEPS', 2), (E, 'run_dir', run), (E, 'selected', lambda name, cm=False: epochs[kind_of(name), cm]), (E, 'World', lambda *a: w),
            (E, 'cube_mean_file', lambda dom, kind, seed: str(tmp_path / f'{kind}.pt')), (E, 'check_gate', lambda dom: None),
            (E, 'check_tree', lambda: None), (E, 'FRESH', str(tmp_path / 'fresh.json')), (E, 'rho_files_of', lambda dom, root: files[:2]),
            (E.SE, 'output_path', lambda name: str(tmp_path / 'eval' / f'{name}.json')), (E, 'test_files', log('list', lambda *a: files, lambda a: a[0])),
            (E, 'make_group', log('load', real['make_group'], lambda a: a[1])), (E, 'measured_scale', log('scale', real['measured_scale'], lambda a: a[0].name)),
            (E, 'score', log('score', real['score'], lambda a: f"{a[0].name}, {len(glob.glob(str(tmp_path / 'eval' / '*.lock')))} claims"))):
        monkeypatch.setattr(where, name, value)
    return dict(w=w, tmp=tmp_path, events=events, epochs=epochs, run=run)


ARGS = ['--dom', 'F', '--cubes', 'fresh', '--settings', 'device1_30', 'device1_20', '--device', 'cpu']


def test_a_run_on_test_cubes(section4):
    s, tmp = section4, section4['tmp']; path = tmp / 'p5_networks_F.json'
    with pytest.raises(ValueError, match='before the networks are frozen'):
        E.main(ARGS)
    assert s['events'] == [] and not (tmp / 'eval').exists()
    E.main(['--dom', 'F', '--freeze']); m = json.loads(path.read_text()); assert s['events'] == [] and list(m['groups']) == ['classical', 'D_W_s42', 'B_W_s42']
    assert m['seeds'] == [42] and m['spatial_prior_sha256'] == s['w'].prior_sha and m['sensor_config_sha'] == E.training_sha(s['w'].cfg)
    with pytest.raises(FileExistsError, match='frozen'):
        E.main(['--dom', 'F', '--freeze'])
    E.main(ARGS)
    assert s['events'] == [*(f'load {g}' for g in m['groups']), 'list fresh', 'scale device1_30', 'scale device1_20',
                           'score device1_30, 6 claims', 'score device1_20, 3 claims']
    assert sorted(os.listdir(tmp / 'eval')) == sorted(f'p5_fresh_F_{q}_{g}.json' for q in ('device1_30', 'device1_20') for g in m['groups'])      # no claim is left
    read = lambda g: json.loads((tmp / 'eval' / f'p5_fresh_F_device1_30_{g}.json').read_text())
    for g, roles in dict(classical=['mixture'], D_W_s42=['checkpoint', 'checkpoint_cm', 'cube_mean'], B_W_s42=['checkpoint', 'cube_mean']).items():
        p = read(g)['provenance']; assert p['networks_sha256'] == file_sha256(str(path)) and {k: p[k] for k in roles} == m['groups'][g]
        assert list(m['groups'][g]) == roles and all({'path', 'sha256'} <= set(p[k]) for k in roles); code = p['code_sha256']
        assert code['scripts/sensor/p5_networks.py'] == file_sha256(P5.__file__) and {'model/layers.py', 'data_loader/spatial_mmse.py'} <= set(code)
    r = read('D_W_s42'); p = r['provenance']; run = E.run_name('F', 'D_W', 42); assert r['network_calls'] == {'D_W': 1, 'D_W+cm': 1}
    for role, e in (('checkpoint', 3), ('checkpoint_cm', 5)):
        assert (p[role]['run'], p[role]['epoch'], p[role]['sha256']) == (run, e, file_sha256(f"{s['run'](run)}/checkpoint_epoch_{e}.pth"))
    assert p['cube_mean']['options']['steps'] == 8000 and p['cube_mean']['monitoring_loss'] == [0.5] * 4
    with pytest.raises(FileExistsError, match='records exist'):
        E.main(ARGS)


@pytest.mark.parametrize('change', ['epoch', 'epoch_cm', 'checkpoint', 'cube_mean', 'seeds'])
def test_only_the_frozen_networks_score_test_cubes(section4, monkeypatch, change):
    s, tmp = section4, section4['tmp']; E.main(['--dom', 'F', '--freeze']); d = s['run'](E.run_name('F', 'D_W', 42))
    if change == 'epoch':
        s['epochs']['D_W', False] = 5
    elif change == 'epoch_cm':
        s['epochs']['D_W', True] = 3
    elif change == 'checkpoint':
        p = f'{d}/checkpoint_epoch_5.pth'; ck = torch.load(p, weights_only=False); torch.save(dict(ck, more=1), p)
    elif change == 'cube_mean':
        part_file(s['w'], 'D_W', tmp / 'D_W.pt', monitoring_loss=[0.4] * 4)
    else:
        monkeypatch.setattr(E, 'SEEDS', dict(F=(42, 43), V=(42,)))
    role = dict(epoch='checkpoint', epoch_cm='checkpoint_cm', checkpoint='checkpoint_cm', cube_mean='cube_mean').get(change)
    with pytest.raises(ValueError, match=f'D_W_s42 is not what was frozen: {role}: ' if role else 'other seeds'):
        E.main(ARGS + ['--groups', 'classical', *(['D_W'] if role else [])])
    assert not any(e.startswith(('list', 'scale', 'score')) for e in s['events']) and os.listdir(tmp / 'eval') == []                    # nothing read, claims given back


def test_what_a_freeze_needs(section4, monkeypatch):
    s, tmp = section4, section4['tmp']; freeze = ['--dom', 'F', '--freeze']
    monkeypatch.setattr(E, 'test_files', lambda *a: pytest.fail('a test cube was asked for'))
    for extra in (['--epoch', '3'], ['--groups', 'classical'], ['--cubes', 'fresh'], ['--out_dir', str(tmp)]):
        with pytest.raises(ValueError, match='as the spec fixes it'):
            E.main(freeze + extra)
    os.rename(tmp / 'B_W.pt', tmp / 'x.pt')
    with pytest.raises(FileNotFoundError):
        E.main(freeze)
    os.rename(tmp / 'x.pt', tmp / 'B_W.pt'); s['epochs']['D_W', True] = 6
    with pytest.raises(FileNotFoundError, match='checkpoint_epoch_6'):
        E.main(freeze)

    def closed(dom):
        raise ValueError('gate asked')
    monkeypatch.setattr(E, 'check_gate', closed)
    with pytest.raises(ValueError, match='gate asked'):
        E.main(freeze)
    assert not (tmp / 'p5_networks_F.json').exists()


def test_the_part_gets_the_network_chosen_with_it(section4, small):
    """'+cm' is the estimate of the epoch chosen with the part; with one epoch for both the network runs once."""
    s, (w, files, st) = section4, small; b = next(iter(st.batches(files))); bare = {}
    for e in (3, 5):
        s['epochs'].update({('D_W', False): e, ('D_W', True): e}); g = E.make_group(w, 'D_W_s42'); assert g.net is g.net_cm; calls = []
        g.net.register_forward_hook(lambda *a: calls.append(1)); bare[e] = g.estimates(b)[0]; assert len(calls) == 1
    s['epochs'].update({('D_W', False): 3, ('D_W', True): 5}); got, took = E.make_group(w, 'D_W_s42').estimates(b)
    assert float((bare[3]['D_W'] - bare[5]['D_W']).abs().max()) > 1e-3 and set(took) == {'D_W', 'D_W+cm'}
    torch.testing.assert_close(got['D_W'], bare[3]['D_W'], rtol=0, atol=0); torch.testing.assert_close(got['D_W+cm'], bare[5]['D_W+cm'], rtol=0, atol=0)
    p = E.make_group(w, 'D_W_s42', epoch=5).provenance; assert p['checkpoint']['epoch'] == p['checkpoint_cm']['epoch'] == 5


def test_cube_mean_files_must_follow_the_recipe(section4):
    w, tmp = section4['w'], section4['tmp']; old = '94faeb5d8eafd0aab1cd69ee4eaa5d645e1fe10b'
    both = [dict(steps=100), dict(far=0.0), dict(drop=0.0), dict(n_train=8999), dict(context=3), dict(width=256), dict(steps=None), dict(far=None),
            dict(drop=None), dict(seed=43), dict(dom='V'), dict(prior_sha256='x')]
    for kind, more in (('B_W', [dict(drop=None, git_head=old), dict(steps=100, git_head=old)]),
                       ('D_W', [dict(sensor_config_sha='x'), dict(sensors='random'), dict(steps=None, git_head=old)])):
        for change in both + more:
            part_file(w, kind, tmp / f'{kind}.pt', **change)
            with pytest.raises(ValueError, match=f"does not fit {kind} seed 42 on F: {next(iter(change))}: "):
                E.small_networks(w, kind, 42)
        part_file(w, kind, tmp / f'{kind}.pt', nets=CubeMean(w.field, 4, n_nets=1).state()['nets'])
        with pytest.raises(ValueError, match='nets: 1, required 4'):
            E.small_networks(w, kind, 42)
    part_file(w, 'B_W', tmp / 'B_W.pt', steps=None, far=None, git_head=old)                # B_W's two files of that commit do not state these
    m, p = E.small_networks(w, 'B_W', 42); assert len(m.nets) == 4 and p['options']['steps'] == 8000 and p['options']['far'] == 0.3


# ------------------------------------------------------------------------------------------------ claims, records, code
def test_claims(tmp_path):
    a, b, c = (str(tmp_path / 'eval' / f'{n}.json') for n in 'abc'); here = lambda: sorted(os.listdir(tmp_path / 'eval'))
    with E.claims([a, b]) as release:
        assert here() == ['a.json.lock', 'b.json.lock'] and f'pid {os.getpid()} on ' in open(a + '.lock').read()
        with pytest.raises(FileExistsError, match=rf'b.json is being computed by pid {os.getpid()} on .*delete'):
            with E.claims([c, b]):
                pytest.fail('claimed twice')
        assert here() == ['a.json.lock', 'b.json.lock']                                  # c was given back, b still belongs to the first
        E.SE.write_record(a, dict(x=1)); release(a); assert here() == ['a.json', 'b.json.lock']
    assert here() == ['a.json']
    with pytest.raises(FileExistsError, match='never overwritten'):                      # written between plan() and the claim
        with E.claims([c, a]):
            pytest.fail('claimed a record that exists')
    with pytest.raises(KeyboardInterrupt):
        with E.claims([c]):
            raise KeyboardInterrupt
    assert here() == ['a.json']


def test_a_second_launch_stops_at_once(section4, monkeypatch):
    E.main(['--dom', 'F', '--freeze']); monkeypatch.setattr(E, 'evaluate', lambda *a: E.main(ARGS + ['--groups', 'B_W']))      # while the first computes
    with pytest.raises(FileExistsError, match='is being computed by pid'):
        E.main(ARGS)
    assert os.listdir(section4['tmp'] / 'eval') == []


def test_a_record_written_meanwhile_is_not_replaced(tmp_path, monkeypatch):
    p = tmp_path / 'r.json'

    def dump(rec, f):
        f.write('mine'); p.write_text('theirs')
    monkeypatch.setattr(E.SE.json, 'dump', dump)
    with pytest.raises(FileExistsError, match='never overwritten'):
        E.SE.write_record(str(p), {})
    assert p.read_text() == 'theirs' and os.listdir(tmp_path) == ['r.json']


def test_only_committed_code_scores_test_cubes(tmp_path):
    repo = tmp_path / 'repo'; (repo / 'sub').mkdir(parents=True); start = ['git', '-C', str(repo), '-c', 'user.name=a', '-c', 'user.email=a']
    git = lambda *a: subprocess.run(start + list(a), check=True, capture_output=True)
    (repo / 'a.py').write_text('1'); (repo / 'GIT_HEAD').write_text('abc'); E.check_tree(str(repo))                                    # an export
    git('init'); git('add', 'a.py'); git('commit', '-m', 'x'); (repo / 'notes.md').write_text('x'); E.check_tree(str(repo))
    (repo / 'sub' / 'b.py').write_text('1')
    with pytest.raises(ValueError, match='sub/b.py'):                                    # untracked; the GIT_HEAD file does not make a checkout an export
        E.check_tree(str(repo))
    (repo / 'sub' / 'b.py').unlink(); (repo / 'a.py').write_text('2')
    with pytest.raises(ValueError, match='a.py'):
        E.check_tree(str(repo))
    bare = tmp_path / 'bare'; bare.mkdir()
    with pytest.raises(ValueError, match='uncommitted'):                                 # neither
        E.check_tree(str(bare))


def test_the_hashes_are_those_of_the_code_that_runs(tmp_path, monkeypatch):
    (tmp_path / 'p5_mod_a.py').write_text('x = 1'); (tmp_path / 'p5_mod_b.py').write_text('x = 1'); monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module('p5_mod_a'); had = E.code_sha256(str(tmp_path)); assert had == {'p5_mod_a.py': file_sha256(str(tmp_path / 'p5_mod_a.py'))}
    (tmp_path / 'p5_mod_a.py').write_text('x = 2'); assert E.code_sha256(str(tmp_path)) == had
    importlib.import_module('p5_mod_b'); assert list(E.code_sha256(str(tmp_path))) == ['p5_mod_a.py', 'p5_mod_b.py']
