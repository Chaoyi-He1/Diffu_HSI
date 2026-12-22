"""The Wiener-centred diffusion prior (model/wiener_diffusion.py): with an untrained (zero) network everything must be W itself."""
import numpy as np
import pytest
import torch

from data_loader import spatial_mmse as SM
from data_loader.linear_estimate import expand_matrix
from data_loader.sensor_forward import guidance_operator
from model import wiener_diffusion as WD
from model.diffusion_trainer import DiffusionTrainer

N, L, S = 8, 31, 6
CPU = torch.device('cpu')


@pytest.fixture(scope='module')
def world():
    rng = np.random.default_rng(0)
    bins = SM.radial_bins(N, N); nb = bins.max() + 1
    smooth = np.exp(-0.5 * ((np.arange(L)[:, None] - np.arange(L)[None]) / 6.0) ** 2)
    C = np.stack([(0.3 / (1 + b)) ** 2 * smooth + 1e-6 * np.eye(L) for b in range(nb)])
    C[0] *= 20
    prior = dict(kind=np.array(SM.KIND), mu=np.linspace(-0.4, 0.1, L), C_bins=C, bins=bins)
    R = np.exp(-0.5 * ((np.arange(L)[:, None] - np.linspace(3, 27, S)[None]) / 5.0) ** 2) / 6
    A = expand_matrix()
    field = WD.WienerField(prior, CPU)
    tr = WD.WienerDiffusionTrainer(field, CPU, DiffusionTrainer(device=CPU, n_timesteps=1000).alpha_bars)
    return dict(prior=prior, R=R, A=A, field=field, tr=tr, op=guidance_operator(R, A), post=SM.SpatialPosterior(prior, R, A), rng=rng)


def cubes(w, n, seed=1):
    """n draws of the field, [n, 64, N, N] on the trainer scale."""
    f, g = w['field'], torch.Generator().manual_seed(seed)
    z = torch.randn((n, f.C, N * N), generator=g, dtype=torch.float64)
    return f.mu + f.idct(f.spectral(z, torch.sqrt(f.w)[None].expand(n, -1, -1)))


def reading(w, x, sigma, seed=2, mask=None):
    H, b = w['op']
    y = torch.einsum('oc,bchw->bohw', torch.as_tensor(H), x) + torch.as_tensor(b)[None, :, None, None]
    y = y + sigma * torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return y if mask is None else y * mask


def mosaic(n):
    ch = np.random.default_rng(3).integers(0, S, N * N)
    return torch.as_tensor(np.eye(S)[ch].reshape(N, N, S)).permute(2, 0, 1)[None].expand(n, -1, -1, -1)


@pytest.mark.parametrize('sigma', [0.05, 0.002])
@pytest.mark.parametrize('kind', ['sequential', 'snapshot'])
def test_conditioning_the_field_is_W(world, sigma, kind):
    x = cubes(world, 2); mask = mosaic(2) if kind == 'snapshot' else None
    y = reading(world, x, sigma, mask=mask); H, b = world['op']; f = world['field']
    got = WD.condition(f, WD.FieldMeasurement(H, b, y, sigma, mask), f.mu.expand_as(x), f.w[None].expand(2, -1, -1), tol=1e-10)
    for i in range(2):
        want, _ = SM.spatial_maps(world['post'], y[i].permute(1, 2, 0).numpy(), None if mask is None else mask[i].permute(1, 2, 0).numpy(), sigma)
        np.testing.assert_allclose(got[i].permute(1, 2, 0).numpy(), want, atol=2e-5)


def test_cg_agrees_with_the_closed_form(world):
    x = cubes(world, 2); sigma = 0.01; H, b = world['op']; f = world['field']; y = reading(world, x, sigma)
    m = WD.FieldMeasurement(H, b, y, sigma); a = WD.condition(f, m, f.mu.expand_as(x), f.w[None].expand(2, -1, -1))
    m.mask = torch.ones_like(y)
    torch.testing.assert_close(WD.condition(f, m, f.mu.expand_as(x), f.w[None].expand(2, -1, -1), tol=1e-10), a, atol=1e-7, rtol=0)


def test_the_denoiser_and_its_error(world):
    tr, x = world['tr'], cubes(world, 400)
    for step in (5, 200, 700):
        t = torch.full((400,), step); ab = tr.alpha_bars[step]
        x_t = torch.sqrt(ab) * x + torch.sqrt(1 - ab) * torch.randn(x.shape, generator=torch.Generator().manual_seed(step), dtype=torch.float64)
        c, e = tr.centre(x_t, t)
        r = ((x - c) / e) ** 2
        assert abs(float(r.mean()) - 1) < 0.08                          # unit variance: the loss of an untrained network is 1
    torch.manual_seed(0); info = tr.get_loss(lambda a, b, c: torch.zeros_like(a), x.float())[1]
    assert abs(float(info['loss']) - 1) < 0.1


def test_dihedral_commutes_with_the_denoiser(world):
    f, x = world['field'], cubes(world, 3); s = torch.tensor([0.1, 1.0, 5.0])
    for op in (lambda a: a.flip(2), lambda a: a.flip(3), lambda a: a.transpose(2, 3)):
        torch.testing.assert_close(f.denoise(op(x), s), op(f.denoise(x, s)), atol=1e-9, rtol=0)


@pytest.mark.parametrize('symmetry', ['square', 'mirror'])
def test_turns_and_their_inverse(world, symmetry, monkeypatch):
    f = world['field']; tr = WD.WienerDiffusionTrainer(f, CPU, world['tr'].alpha_bars, symmetry=symmetry); x = cubes(world, 1).expand(200, -1, -1, -1); torch.manual_seed(0)
    k = tr.allowed(torch.randint(0, 2, (200, 3))); t = WD.turn(x, k); torch.testing.assert_close(WD.turn(t, k, back=True), x, atol=0, rtol=0)
    group = [op(y) for op in (lambda a: a, lambda a: a.transpose(1, 2)) for y in (x[0], x[0].flip(1), x[0].flip(2), x[0].flip(1).flip(2))]
    which = {min(range(8), key=lambda j: float((y - group[j]).abs().max())) for y in t}; assert which == (set(range(8)) if symmetry == 'square' else {0, 2})
    seen = []; monkeypatch.setattr(WD, 'turn', lambda x, k, back=False: seen.append(k) or x); net = torch.nn.Conv2d(64, 64, 1); model = lambda a, c, t: net(a.float()); model.training = True
    tr.get_loss(model, x[:64].float()); assert len(seen) == 1 and bool(seen[0][:, 1].any()) and bool(seen[0][:, [0, 2]].any()) == (symmetry == 'square')
    with pytest.raises(ValueError, match='symmetry'):
        WD.WienerDiffusionTrainer(f, CPU, world['tr'].alpha_bars, symmetry='cube')


@pytest.mark.parametrize('sigma,steps', [(0.02, 50), (0.002, 12)])
@pytest.mark.parametrize('kind', ['sequential', 'snapshot'])
def test_untrained_samples_are_draws_of_Ws_posterior(world, kind, sigma, steps):
    """Mean and variance of 400 draws against the exact posterior of W: no step error, also with few steps and little noise."""
    n = 400; x = cubes(world, 1); mask = mosaic(1) if kind == 'snapshot' else None
    y = reading(world, x, sigma, mask=mask); H, b = world['op']
    want, sd = SM.spatial_maps(world['post'], y[0].permute(1, 2, 0).numpy(), None if mask is None else mask[0].permute(1, 2, 0).numpy(), sigma)
    m = WD.FieldMeasurement(H, b, y.expand(n, -1, -1, -1), sigma, None if mask is None else mask.expand(n, -1, -1, -1))
    d = WD.sample(WD.zero_net, world['tr'], m, range(n), steps, clamp=None)
    got, gsd = d.mean(0).permute(1, 2, 0).numpy(), d.std(0).permute(1, 2, 0).numpy()
    assert np.sqrt(np.mean(((got - want) / sd) ** 2)) < 0.08            # 1 / sqrt(400) = 0.05
    assert abs(np.sqrt(np.mean(gsd ** 2) / np.mean(sd ** 2)) - 1) < 0.05        # the largest frequency bin has few coefficients: 400 draws give 2 %


@pytest.mark.parametrize('name', ['flower', 'drive'])
@pytest.mark.parametrize('snr,kind', [(60, 'sequential'), (20, 'sequential'), (60, 'snapshot')])
def test_untrained_samples_on_the_real_fields(name, snr, kind):
    """The spread of one draw over a 64 x 64 cube, per band, against W's exact posterior SD, and CG at the hardest setting."""
    import os
    from data_loader.sensor_forward import sigma_from_snr
    from data_loader.sensor_model import load_sensor
    from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT
    path = os.path.join(RESULTS_ROOT, f'spatial_prior_{name}.npz')
    if not os.path.exists(path):
        pytest.skip('the spatial priors are not in git')
    z = np.load(path, allow_pickle=False); p = {k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}; f = WD.WienerField(p, CPU)
    tr = WD.WienerDiffusionTrainer(f, CPU, DiffusionTrainer(device=CPU, n_timesteps=1000).alpha_bars)
    H, b = guidance_operator(load_sensor('device1', DATA_ROOT)['R'], expand_matrix()); H, b = np.asarray(H), np.asarray(b)
    g = torch.Generator().manual_seed(0)
    x = f.mu + f.idct(f.spectral(torch.randn((1, 64, 4096), generator=g, dtype=torch.float64), torch.sqrt(f.w)[None]))
    y = torch.einsum('oc,bchw->bohw', torch.as_tensor(H), x) + torch.as_tensor(b)[None, :, None, None]
    sigma = float(y.pow(2).mean().sqrt()) * 10 ** (-snr / 20)
    y = y + sigma * torch.randn(y.shape, generator=g, dtype=torch.float64)
    mask = None if kind == 'sequential' else torch.eye(30, dtype=torch.float64)[torch.randint(0, 30, (4096,), generator=g)].T.reshape(1, 30, 64, 64)
    m = WD.FieldMeasurement(H, b, y if mask is None else y * mask, sigma, mask)
    if kind == 'snapshot':                                              # one conditioning at the first and one at a middle step
        for step in (999, 300):
            e = f.error_eig(tr.s[[step]]); a = WD.condition(f, m, f.mu.expand_as(x), e); c = WD.condition(f, m, f.mu.expand_as(x), e, tol=1e-7)
            assert float((a - c).abs().max()) < 2e-3
        return
    S = (f.V * f.w[:, None, :]) @ f.V.transpose(1, 2); PH = S @ torch.as_tensor(H).T
    post = S - PH @ torch.linalg.solve(torch.as_tensor(H) @ PH + sigma ** 2 * torch.eye(30, dtype=torch.float64), PH.transpose(1, 2))
    d = f.dct(WD.sample(WD.zero_net, tr, m, [0], 50, clamp=None) - WD.wiener(f, m))[0]
    lam, Q = torch.linalg.eigh(0.5 * (post + post.transpose(1, 2))); live = lam > 1e-7 * lam.amax(1, keepdim=True)
    z2 = torch.einsum('ncj,cn->nj', Q[f.idx], d) ** 2 / lam[f.idx].clamp(min=1e-300) * live[f.idx]       # whitened: 1.0 each on average
    assert abs(float(z2.sum() / live[f.idx].sum()) - 1) < 0.015         # 1e5 coefficients: SD 0.0045
    top = live & (lam.cumsum(1) > 0.5 * lam.sum(1, keepdim=True))        # the widest directions of every bin on their own
    assert abs(float((z2 * top[f.idx]).sum() / top[f.idx].sum()) - 1) < 0.05


def test_the_point_estimate_with_an_untrained_network_is_W(world):
    x = cubes(world, 3); y = reading(world, x, 0.01); m = WD.FieldMeasurement(*world['op'], y, 0.01)
    est, d = WD.posterior(WD.zero_net, world['tr'], m, 3, 10, clamp=None, batch=4)
    torch.testing.assert_close(est, WD.wiener(world['field'], m), atol=1e-9, rtol=0)
    assert d.shape == (3, 3, 64, N, N)
    alone = WD.sample(WD.zero_net, world['tr'], m.take([2]), [WD.draw_seed(1, 2)], 10, clamp=None)
    torch.testing.assert_close(alone[0].float(), d[1, 2], atol=1e-6, rtol=0)      # a draw does not depend on its batch


def test_the_point_estimate_is_the_mean_of_the_draws_without_their_noise(world):
    """With a small network output (a weak contraction towards the mean, which moves the estimate) the coupled estimate and the plain mean of many draws agree."""
    tr = world['tr']; net = lambda x_t, cond, t: -0.05 * (cond['x0_hat'] - tr.field.mu.float()) / cond['s_post'].clamp(min=1e-3) * (t[:, None, None, None] < 500)
    x = cubes(world, 1); y = reading(world, x, 0.01); m = WD.FieldMeasurement(*world['op'], y, 0.01)
    est, d = WD.posterior(net, tr, m, 300, 20, clamp=None, batch=100); est8, _ = WD.posterior(net, tr, m, 8, 20, clamp=None)
    sd = d.std(0); W = WD.wiener(tr.field, m)
    assert float(((est - W)[0].abs() / sd[0]).max()) > 0.3                        # the network matters here
    dev = lambda a: float((((a - est) / sd) ** 2).mean().sqrt())
    assert dev(d.double().mean(0)) < 0.2 and dev(est8) < 0.1, (dev(d.double().mean(0)), dev(est8), dev(d[:8].double().mean(0)))     # 1 / sqrt(300) = 0.06, few effective coefficients
    assert dev(est8) < 0.5 * dev(d[:8].double().mean(0))                          # 8 coupled draws are far less noisy than 8 plain ones


# ------------------------------------------------------------------------------------------------ uncond_w3
@pytest.fixture(scope='module')
def spectral(world):
    return WD.SpectralWienerTrainer(world['field'], CPU, world['tr'].alpha_bars)


def noisy(tr, x, t, seed=0):
    ab = tr.alpha_bars[t][:, None, None, None]
    return torch.sqrt(ab) * x + torch.sqrt(1 - ab) * torch.randn(x.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def test_spectral_inputs_and_loss_have_unit_size(world, spectral):
    tr, x = spectral, cubes(world, 600)
    assert tr.K == L and torch.allclose(tr.omega.sum(1), torch.ones(1000, dtype=torch.float64))
    for step in (0, 60, 300, 800):
        t = torch.full((600,), step); x_t = noisy(tr, x, t, step)
        c, a, b, l = tr.inputs(x_t, t)
        torch.testing.assert_close(c, tr.field.denoise(x_t / torch.sqrt(tr.alpha_bars[step]), tr.s[t]), atol=1e-9, rtol=0)
        assert a.shape == x.shape and float(a[:, tr.K:].abs().max()) == 0
        assert float(((a[:, :tr.K] ** 2).mean((0, 2, 3)) - 1).abs().max()) < 0.12
        torch.manual_seed(step); info = tr.get_loss(WD.zero_net, x, t=t)[1]
        assert abs(float(info['loss']) - 1) < 0.12, step                  # an untrained network scores 1.0; the cube mean alone makes up much of the error at step 800


def test_spectral_loss_is_the_relative_squared_error_of_the_denoiser(world, spectral):
    """With any network: loss = |x - D|^2 / E|x - c|^2; with the true residual it is 0 and D is x."""
    tr, x = spectral, cubes(world, 4).float(); t = torch.tensor([0, 100, 400, 900]); seen = {}

    def net(a, cond, tt):
        seen['x_t'] = a; return 0.3 * a - 0.1 * cond['x0_hat']
    torch.manual_seed(3); info = tr.get_loss(net, x, t=t)[1]; torch.manual_seed(3); ab = tr.alpha_bars[t][:, None, None, None]
    x_t = torch.sqrt(ab) * x.double() + torch.sqrt(1 - ab) * torch.randn_like(x).double()
    own = torch.einsum('n,bnj->b', tr.field.count, tr.field.error_eig(tr.s[t]))      # E |x - c|^2 summed over the cube
    torch.testing.assert_close(info['per_sample'].double(), ((x.double() - tr.denoise(net, x_t, t)) ** 2).sum((1, 2, 3)) / own, rtol=2e-3, atol=0)
    c = tr.inputs(x_t, t)[0]; r = tr.coords(x.double() - c) / tr.e[t][:, :, None, None]
    oracle = lambda a, cond, tt: torch.nn.functional.pad(r, (0, 0, 0, 0, 0, 64 - tr.K))
    assert float((tr.denoise(oracle, x_t, t) - x).abs().max()) < 1e-3   # the K directions hold everything the field knows
    torch.testing.assert_close(tr.denoise(WD.zero_net, x_t, t), c)


def test_spectral_levels_cover_step_zero(spectral):
    torch.manual_seed(0); t = spectral.draw_t(200000); s = spectral.s[t]
    assert int((t == 0).sum()) > 100 and abs(float((s < 1.0).double().mean()) - 0.7) < 0.01


def test_spectral_training_step(world):
    from model.residual_wrapper import SENSOR_MODES, build_residual_model
    assert 'uncond_w3' in SENSOR_MODES
    bins = SM.radial_bins(16, 16); p = dict(world['prior'], bins=bins, C_bins=np.stack([world['prior']['C_bins'][min(b, 3)] for b in range(bins.max() + 1)]))
    tr = WD.SpectralWienerTrainer(WD.WienerField(p, CPU), CPU, world['tr'].alpha_bars); m = build_residual_model('uncond_w3', 8)
    loss, info = tr.get_loss(m, torch.randn(2, 64, 16, 16) * 0.1); loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(q.grad).all() for q in m.parameters() if q.grad is not None)


def test_the_cube_mean_part_is_used_by_both_trainers(world, spectral):
    from model.cube_mean import CubeMean
    cm = CubeMean(world['field'], 1, 16, 1); torch.nn.init.normal_(cm.nets[0][-1].weight, std=0.2); net = WD.amp(WD.zero_net, cm)
    x = cubes(world, 2); t = torch.tensor([100, 600])
    for tr in (world['tr'], spectral):
        x_t = noisy(tr, x, t); a, b = tr.denoise(net, x_t, t), tr.denoise(WD.zero_net, x_t, t); d = a - b
        assert float(d.abs().max()) > 1e-3 and float((d - d.mean((2, 3), keepdim=True)).abs().max()) < 1e-7     # only the cube mean moves
        torch.testing.assert_close(a, cm.replace(tr, b, x_t, t))


def test_the_signs_of_the_eigenvectors_are_those_of_the_first_training(world, tmp_path):
    """Another device may return every eigenvector with the other sign: the coordinates of a trained network must not depend on it."""
    path = str(tmp_path / 'w.npz'); np.savez(path, **world['prior'])
    with pytest.raises(FileNotFoundError, match='signs'):
        WD.load_field(path, CPU)
    a = WD.load_field(path, CPU, first=True); basis = tmp_path / 'w_basis.npz'; s = np.random.default_rng(0)
    with np.load(basis) as z:
        old = dict(z)
    new = dict(old, V=old['V'] * s.choice([-1.0, 1.0], (len(old['V']), 1, old['V'].shape[2])), U=old['U'] * s.choice([-1.0, 1.0], old['U'].shape[1])); np.savez(basis, **new)
    b = WD.load_field(path, CPU, first=True); live = b.w > 1e-8 * b.w.max(); sel = live[:, None].expand_as(b.V).numpy()
    np.testing.assert_allclose(b.V.numpy()[sel], new['V'][sel], atol=1e-9); np.testing.assert_allclose(b.U.numpy(), new['U'], atol=1e-9); assert not np.allclose(a.U.numpy(), b.U.numpy())
    x = cubes(world, 2); t = torch.tensor([100, 600]); q = [WD.SpectralWienerTrainer(f, CPU, world['tr'].alpha_bars) for f in (a, b)]; torch.testing.assert_close(*(c.inputs(x, t)[0] for c in q))
    np.savez(basis, **dict(new, prior_sha256='x'))
    with pytest.raises(ValueError, match='another prior'):
        WD.load_field(path, CPU)
    np.savez(basis, **dict(new, V=np.roll(new['V'], 1, 2)))
    with pytest.raises(ValueError, match='not the eigenvectors'):
        WD.load_field(path, CPU)


def test_calibration(world):
    """On its own draws the field needs no correction: rho = 1 whatever the network says. On cubes with twice its SD the exact correction is known; a denoiser that makes
    twice that correction gets the factor 1/2, and what is left is the exact error."""
    f, tr = world['field'], world['tr']; at = [0, 100, 400, 999]; own = [cubes(world, 200, seed=s) for s in (5, 6)]
    al, rho = WD.calibrate(WD.zero_net, tr, own, at); assert al.shape == (1000, f.nb, f.w.shape[1]) and rho.shape == (1000, f.nb)
    assert float((rho[at].mean(1) - 1).abs().max()) < 0.12
    al, r2 = WD.calibrate(lambda x, c, t: 0.3 * torch.sin(50 * x), tr, own, at); assert float(al.mean()) < 0.1 and float((r2[at] / rho[at] - 1).abs().max()) < 0.05

    class Twice(WD.WienerDiffusionTrainer):
        def denoise(self, model, x_t, t):
            s = self.s[t]; x = x_t / torch.sqrt(self.alpha_bars[t]).view(-1, 1, 1, 1); c = f.denoise(x, s); w = 4 * f.w[None]
            return c + 2 * (f.mu + f.idct(f.spectral(f.dct(x - f.mu), w / (w + s[:, None, None] ** 2))) - c)
    al, rho = WD.calibrate(None, Twice(f, CPU, tr.alpha_bars), [f.mu + 2 * (x - f.mu) for x in own], at); live = f.w > 1e-3 * f.w.max()
    a = al[400][live] - 0.5; assert float(a.abs().mean()) < 0.06 and abs(float(a.mean())) < 0.03 and float((al[250] - (al[100] + al[400]) / 2).abs().max()) < 0.5
    s2 = tr.s[400] ** 2; want = (4 * f.w * s2 / (4 * f.w + s2)).sum(1) / (f.w * s2 / (f.w + s2)).sum(1); assert float((rho[400] / want - 1).abs().max()) < 0.12


def test_the_factors_and_the_turns_enter_the_sampler(world, monkeypatch):
    f, tr = world['field'], world['tr']; x = cubes(world, 2); t = torch.tensor([100, 600]); x_t = noisy(tr, x, t); net = lambda x, c, t: 0.2 * torch.sin(30 * x)
    al = torch.rand((1000, f.nb, f.w.shape[1]), dtype=torch.float64, generator=torch.Generator().manual_seed(0)); c = tr.denoise(WD.zero_net, x_t, t); d = tr.denoise(WD.amp(net), x_t, t) - c
    torch.testing.assert_close(tr.denoise(WD.amp(net, alpha=al), x_t, t), c + torch.cat([f.idct(f.spectral(f.dct(d[[i]]), al[t[i]][None])) for i in (0, 1)]), atol=1e-6, rtol=0)
    # a network that always adds the same ramp: with 'mirror' the ramp along the rows stays, the one along the columns is turned away on average
    n = x.shape[-1]; r = torch.linspace(-1, 1, n); H, b = world['op']; m = WD.FieldMeasurement(H, b, reading(world, x[:1], 0.05).expand(80, -1, -1, -1), 0.05); left = {}
    for sym in ('square', 'mirror'):
        s = WD.WienerDiffusionTrainer(f, CPU, tr.alpha_bars, symmetry=sym)
        for ax, ramp in (('rows', r[:, None]), ('columns', r[None])):
            one = lambda x, c, t: (0.5 * ramp).expand_as(x); q = (WD.sample(one, s, m, range(80), 5, clamp=None) - WD.sample(WD.zero_net, s, m, range(80), 5, clamp=None)).mean(0)
            left[sym, ax] = float((q * ramp).mean())
    top = left['mirror', 'rows']; assert top > 0 and all(abs(left[k]) < 0.35 * top for k in left if k != ('mirror', 'rows'))


def test_training_step_and_mode(world):
    from model.residual_wrapper import SENSOR_MODES, batch_to_cond, build_residual_model
    assert 'uncond_w' in SENSOR_MODES
    m = build_residual_model('uncond_w', 8)
    x, cond, scale = batch_to_cond('uncond_w', dict(x=torch.zeros(2, 64, 16, 16)), 0.02, CPU)
    assert cond == {'sensor': None} and scale is None
    bins = SM.radial_bins(16, 16); p = dict(world['prior'], bins=bins, C_bins=np.stack([world['prior']['C_bins'][min(b, 3)] for b in range(bins.max() + 1)]))
    tr = WD.WienerDiffusionTrainer(WD.WienerField(p, CPU), CPU, world['tr'].alpha_bars)
    loss, info = tr.get_loss(m, torch.randn(2, 64, 16, 16) * 0.1)
    loss.backward()
    assert torch.isfinite(loss) and info['t'].shape == (2,)


def test_noise_levels_are_log_uniform(world):
    torch.manual_seed(0); tr = world['tr']; ls = torch.log(tr.s[tr.draw_t(20000)])
    h = torch.histc(ls.float(), 5, float(torch.log(tr.s[0])), float(torch.log(tr.s[-1]))) / 20000
    assert float((h[1:] - 0.2).abs().max()) < 0.02 and abs(float(h[0]) - 0.2) < 0.06      # the lowest steps of the schedule are coarse
