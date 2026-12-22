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


def zero(x_t, cond, t):
    return torch.zeros_like(x_t)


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
    info = tr.get_loss(lambda a, b, c: torch.zeros_like(a), x.float())[1]
    assert abs(float(info['loss']) - 1) < 0.1


def test_dihedral_commutes_with_the_denoiser(world):
    f, x = world['field'], cubes(world, 3); s = torch.tensor([0.1, 1.0, 5.0])
    for op in (lambda a: a.flip(2), lambda a: a.flip(3), lambda a: a.transpose(2, 3)):
        torch.testing.assert_close(f.denoise(op(x), s), op(f.denoise(x, s)), atol=1e-9, rtol=0)
    d = WD.WienerDiffusionTrainer.dihedral(x.float())
    assert d.shape == x.shape and torch.allclose(d.sum((2, 3)), x.float().sum((2, 3)), atol=1e-3)


@pytest.mark.parametrize('kind', ['sequential', 'snapshot'])
def test_untrained_samples_are_draws_of_Ws_posterior(world, kind):
    """Mean and variance of 400 draws against the exact posterior of W."""
    sigma, n = 0.02, 400; x = cubes(world, 1); mask = mosaic(1) if kind == 'snapshot' else None
    y = reading(world, x, sigma, mask=mask); H, b = world['op']
    want, sd = SM.spatial_maps(world['post'], y[0].permute(1, 2, 0).numpy(), None if mask is None else mask[0].permute(1, 2, 0).numpy(), sigma)
    m = WD.FieldMeasurement(H, b, y.expand(n, -1, -1, -1), sigma, None if mask is None else mask.expand(n, -1, -1, -1))
    d = WD.sample(zero, world['tr'], m, (n, 64, N, N), 100, 0, clamp=None)
    got, gsd = d.mean(0).permute(1, 2, 0).numpy(), d.std(0).permute(1, 2, 0).numpy()
    assert np.sqrt(np.mean(((got - want) / sd) ** 2)) < 0.12            # 1 / sqrt(400) = 0.05 plus the step error
    assert abs(np.sqrt(np.mean(gsd ** 2) / np.mean(sd ** 2)) - 1) < 0.06


def test_error_ratio_of_the_field_itself_is_one(world):
    rho = WD.error_ratio(zero, world['tr'], [cubes(world, 200, seed=s) for s in (5, 6)], [0, 100, 400, 999])
    assert rho.shape == (1000, world['field'].nb)
    assert float((rho[[0, 100, 400, 999]].mean(1) - 1).abs().max()) < 0.12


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
