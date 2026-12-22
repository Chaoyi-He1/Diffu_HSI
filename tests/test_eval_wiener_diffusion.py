"""The evaluation of section 4 of the Wiener-centred diffusion spec: scores, Gaussian error fields, the solver for missing entries, and the rules
about cubes and records."""
import glob
import json
import os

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
from model.diffusion_trainer import DiffusionTrainer
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import make_spatial_prior as MS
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
    b = E.Batch(dict_world(f, tr), m, ids, x, None, None, None); p = E.Prior(b.world, 42, net=net, mode='uncond_w', rho=rho, n_draws=3, steps=6)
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
    p = E.Prior(w, 42, net=WD.zero_net, mode='uncond_w', n_draws=8, steps=4, k_rho=2); err = E.ErrorField(f, world['H'], sigma)
    clamped = E.wiener(f, m).clamp(-1, 1) - x; torch.testing.assert_close(p.error_energy(b)['B_W'], E.bin_energy(f, clamped), rtol=1e-6, atol=1e-6)
    c = E.bin_energy(f, E.wiener(f, m) - x) / (40 * err.energy)
    assert float((c - 1).abs().max()) < 0.35 and abs(float((c * err.energy).sum() / err.energy.sum()) - 1) < 0.05
    net = lambda x_t, cond, t: 0.6 * torch.sin(40 * x_t)
    got = [E.Prior(w, 42, net=net, mode='uncond_w', n_draws=8, steps=4, k_rho=k).error_energy(b)['B_W'].sum() for k in (2, 8)]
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
    groups = [E.Classical(w, 4), E.Regressor(w, 'D_WR', 43, net=net, cube_mean=FlatMean(w.field)),
              E.Prior(w, 42, net=lambda x, c, t: 0.05 * c['x0_hat'], n_draws=4, steps=3, k_rho=2)]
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
    w, files, st = small; g = [E.Classical(w, 3), E.Prior(w, 42, net=lambda x, c, t: 0.05 * c['x0_hat'], n_draws=3, steps=3)]
    a = E.score(st, files, g, {}); monkeypatch.setattr(E, 'CHUNK', 1)
    b = [E.Setting(w, 'device1_30')]; monkeypatch.setattr(E.Setting.batches, '__defaults__', (1,)); c = E.score(b[0], files, g, {})
    for (p, _), (q, _) in zip(a, c):
        for m in p:
            np.testing.assert_allclose(p[m]['rmse_pct'], q[m]['rmse_pct'], rtol=1e-6)
            np.testing.assert_allclose(p[m]['crps'], q[m]['crps'], rtol=1e-5)


# ------------------------------------------------------------------------------------------------ names, cubes, records
def test_names_and_groups():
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
            E.network(w, 'run', 5, want)
