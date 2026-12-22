"""The mixture of Gaussian fields (data_loader/field_mixture.py) against dense Gaussian algebra on small patches, and against W for one component."""
import os

import numpy as np
import pytest
import torch
from scipy.fft import dctn
from scipy.stats import multivariate_normal

from data_loader import field_mixture as FM
from data_loader import spatial_mmse as SM
from data_loader.linear_estimate import expand_matrix
from data_loader.sensor_forward import guidance_operator
from model import wiener_diffusion as WD

H, W, L, K = 5, 4, 31, 3
CPU = torch.device('cpu')
A = expand_matrix()
BINS = SM.radial_bins(H, W); NB = BINS.max() + 1


def response(S, seed=0):
    """A smooth [L, S] response matrix; S may exceed the 31 bands."""
    c = np.random.default_rng(seed).uniform(0, L - 1, S)
    return np.exp(-0.5 * ((np.arange(L)[:, None] - c[None]) / 4.0) ** 2) / 6


def mixture(spread, H=H, W=W):
    """K fields with different spectra and roll-offs; `spread` sets how different they are."""
    rng = np.random.default_rng(1); nb = SM.radial_bins(H, W).max() + 1; d = np.arange(L)[:, None] - np.arange(L)[None]
    one = lambda k, b: (0.3 * np.exp(spread * rng.normal()) / (1 + b)) ** 2 * np.exp(-0.5 * (d / (5.0 + 3 * k * spread)) ** 2) + 1e-5 * np.eye(L)
    C = np.stack([[one(k, b) for b in range(nb)] for k in range(K)])
    mu = np.linspace(-0.4, 0.1, L)[None] + 0.1 * spread * rng.normal(size=(K, 1))
    return dict(kind=np.array(FM.KIND), pi=np.array([0.5, 0.3, 0.2]), mu=mu, C_bins=C, bins=SM.radial_bins(H, W))


BASIS = np.stack([dctn(np.eye(H * W)[p].reshape(H, W), norm='ortho').ravel() for p in range(H * W)], 1)      # [frequency, pixel]


def dense_field(p, k):
    """Mean [HWL] and covariance [HWL, HWL] of a cube of field k, pixel-major."""
    return np.tile(p['mu'][k], H * W), sum(np.kron(BASIS[BINS.ravel() == b].T @ BASIS[BINS.ravel() == b], p['C_bins'][k][b]) for b in range(NB))


def cube(p, k, seed):
    m, C = dense_field(p, k)
    return (m + np.linalg.cholesky(C) @ np.random.default_rng(seed).normal(size=len(m))).reshape(H, W, L)


def reading(R, x, sigma, seed):
    """(H, b, y [1, O, H, W]) of the native cube x, in the conventions of the trainer scale; the sensor sees (x + 1) / 2."""
    op, b = guidance_operator(R, A); y = (x + 1) / 2 @ R + sigma * np.random.default_rng(seed).normal(size=(*x.shape[:2], R.shape[1]))
    return np.asarray(op), np.asarray(b), torch.as_tensor(y).permute(2, 0, 1)[None]


def dense_posterior(p, R, y, sigma):
    """Weights, log evidence, mean and covariance per component [K, HW x 64 (, HW x 64)] from the full covariance matrices."""
    G = np.kron(np.eye(H * W), R.T / 2); v = y[0].permute(1, 2, 0).numpy().ravel() - np.tile(R.sum(0) / 2, H * W)
    lift = np.kron(np.eye(H * W), A); lj, M, P = [], [], []
    for k in range(len(p['pi'])):
        m, C = dense_field(p, k); Q = G @ C @ G.T + sigma ** 2 * np.eye(len(G)); gain = np.linalg.solve(Q, G @ C).T
        lj.append(np.log(p['pi'][k]) + multivariate_normal(G @ m, Q, allow_singular=False).logpdf(v))
        M.append(lift @ (m + gain @ (v - G @ m))); P.append(lift @ (C - gain @ G @ C) @ lift.T)
    ev = np.logaddexp.reduce(lj)
    return np.exp(np.array(lj) - ev), ev, np.array(M), np.array(P)


flat = lambda a: a.permute(0, 2, 3, 1).reshape(len(a), -1).numpy()


@pytest.mark.parametrize('S', [6, 30, 40])
@pytest.mark.parametrize('sigma,spread', [(0.3, 0.1), (0.02, 0.05)])
def test_the_posterior_is_the_dense_one(S, sigma, spread):
    """Weights, evidence, mean and SD, with fewer and with more states than bands; the settings are ones where no component takes all the weight."""
    p = mixture(spread); R = response(S); mix = FM.FieldMixture(p, CPU); ys = []; want = []
    for i in range(3):
        op, b, y = reading(R, cube(p, i, 10 + i), sigma, 20 + i); ys.append(y); want.append(dense_posterior(p, R, y, sigma))
    post = mix.posterior(op, b, torch.cat(ys), sigma); mean, sd = flat(post.mean()), flat(post.sd_map())
    assert min(w[0].max() for w in want) < 0.95
    for i, (w, ev, M, P) in enumerate(want):
        np.testing.assert_allclose(post.w[i].numpy(), w, atol=1e-7); np.testing.assert_allclose(float(post.log_evidence[i]), ev, rtol=1e-9, atol=1e-6)
        m = w @ M; var = w @ (np.diagonal(P, axis1=1, axis2=2) + (M - m) ** 2)
        np.testing.assert_allclose(mean[i], m, atol=1e-7); np.testing.assert_allclose(sd[i], np.sqrt(var), rtol=1e-6)
    y = torch.cat(ys); torch.testing.assert_close(mix.estimate(op, b, y, sigma), post.mean())
    torch.testing.assert_close(mix.sd_map(op, b, y, sigma), post.sd_map())
    torch.testing.assert_close(mix.weights(op, b, y, sigma), post.w); torch.testing.assert_close(mix.log_evidence(op, b, y, sigma), post.log_evidence)


def test_component_covariance_per_bin():
    p = mixture(0.3); R = response(7); sigma = 0.01; mix = FM.FieldMixture(p, CPU)
    op, _ = guidance_operator(R, A); got = mix.component_cov(op, sigma).numpy()
    for k in range(K):
        for b in range(NB):
            C = p['C_bins'][k][b]; want = np.linalg.inv(np.linalg.inv(C) + R @ R.T / 4 / sigma ** 2)      # information form, another route than the code's
            np.testing.assert_allclose(got[k, b], want, atol=1e-7 * np.abs(C).max())
    np.testing.assert_allclose(mix.component_cov(op, sigma, [2]).numpy()[0], got[2])


def test_draws_have_the_mixtures_mean_and_covariance():
    """6,000 draws of one reading with several live components against the dense mixture's moments and the share of the components."""
    p = mixture(0.1); p['mu'] = p['mu'] + np.array([-0.15, 0.0, 0.15])[:, None]; R = response(3); sigma = 2.0; mix = FM.FieldMixture(p, CPU); n = 6000
    op, b, y = reading(R, cube(p, 1, 3), sigma, 4); w, _, M, P = dense_posterior(p, R, y, sigma); assert w.max() < 0.7 and w.min() > 0.05
    d = np.concatenate([flat(mix.draw(op, b, y.expand(1000, -1, -1, -1), sigma, range(i, i + 1000))) for i in range(0, n, 1000)])
    m = w @ M; C = np.einsum('k,kij->ij', w, P) + np.einsum('k,ki,kj->ij', w, M - m, M - m); sd = np.sqrt(np.diag(C))
    u = np.linalg.svd(C)[0][:, :12]; e = d @ u - m @ u; s = np.sqrt(np.diag(u.T @ C @ u))            # the widest directions hold the spread between components
    assert np.abs(e.mean(0) / s).max() < 4 / np.sqrt(n); np.testing.assert_allclose(np.corrcoef((e / s).T), np.eye(12), atol=0.06)
    np.testing.assert_allclose(e.std(0) / s, 1, atol=0.05)
    np.testing.assert_allclose(d.std(0) / sd, 1, atol=0.05)
    a = mix.draw(op, b, y.expand(3, -1, -1, -1), sigma, [5, 6, 7])
    torch.testing.assert_close(a[1:2], mix.draw(op, b, y, sigma, [6]))                                 # not a matter of the batch
    with pytest.raises(ValueError):
        mix.draw(op, b, y, sigma, [1, 2])


def spatial_priors():
    from data_loader.warmstart_paths import RESULTS_ROOT
    d = np.arange(L)[:, None] - np.arange(L)[None]; bins = SM.radial_bins(64, 64)
    yield 'synthetic', dict(kind=np.array(SM.KIND), mu=np.linspace(-0.4, 0.1, L), bins=bins,
                            C_bins=np.stack([(0.3 / (1 + b)) ** 2 * (400 if b == 0 else 1) * np.exp(-0.5 * (d / 6.0) ** 2) for b in range(bins.max() + 1)]))
    for name in ('flower', 'drive'):
        path = os.path.join(RESULTS_ROOT, f'spatial_prior_{name}.npz')
        if os.path.exists(path):                                                         # not in git
            with np.load(path, allow_pickle=False) as z:
                yield name, {k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}


def test_one_component_with_Ws_field_is_W():
    """Estimate against WD.wiener to 1e-6 and SD against spatial_mmse, at 64 x 64, from 60 to 20 dB, for 30 and for 42 states."""
    for name, p in spatial_priors():
        f, mix = WD.WienerField(p, CPU), FM.FieldMixture(p, CPU); g = torch.Generator().manual_seed(0)
        x = f.mu + f.idct(f.spectral(torch.randn((2, 64, 4096), generator=g, dtype=torch.float64), torch.sqrt(f.w)[None].expand(2, -1, -1)))
        for S, snr in ((30, 60), (30, 20), (42, 60)):
            R = response(S) * 6; op, b = map(np.asarray, guidance_operator(R, A))
            y = torch.einsum('oc,bchw->bohw', torch.as_tensor(op), x) + torch.as_tensor(b)[None, :, None, None]
            sigma = float(y.pow(2).mean().sqrt()) * 10 ** (-snr / 20); y = y + sigma * torch.randn(y.shape, generator=g, dtype=torch.float64)
            post = mix.posterior(op, b, y, sigma); want = WD.wiener(f, WD.FieldMeasurement(op, b, y, sigma))
            assert float((post.mean() - want).abs().max()) < 1e-6, (name, S, snr); assert torch.equal(post.w, torch.ones(2, 1, dtype=torch.float64))
            if S == 30:
                sd = SM.spatial_maps(SM.SpatialPosterior(p, R, A), y[0].permute(1, 2, 0).numpy(), None, sigma)[1]
                np.testing.assert_allclose(post.sd_map()[0].permute(1, 2, 0).numpy(), sd, atol=1e-6)


def test_the_likelihood_finds_the_component():
    """Low noise and distinct fields: the weight sits on the component that made the cube, and the estimate is that component's own."""
    p = mixture(0.6); R = response(8); sigma = 0.005; mix = FM.FieldMixture(p, CPU)
    for k in range(K):
        op, b, y = reading(R, cube(p, k, 30 + k), sigma, 40 + k); w = mix.weights(op, b, y, sigma)[0]; assert int(w.argmax()) == k and float(w[k]) > 0.999
        alone = FM.FieldMixture(dict(p, pi=np.ones(1), mu=p['mu'][k:k + 1], C_bins=p['C_bins'][k:k + 1]), CPU)
        assert float((alone.estimate(op, b, y, sigma) - mix.estimate(op, b, y, sigma)).abs().max()) < 0.01


def test_splitting_a_component_changes_nothing():
    """Each of the 3 fields given as 13 copies that share its weight (39 components, more than one chunk): the same distribution, so the same posterior."""
    p = mixture(0.1); R = response(6); sigma = 0.3; op, b, y = reading(R, cube(p, 0, 7), sigma, 8); n = 13; assert K * n > 2 * FM.CHUNK
    q = dict(p, pi=np.repeat(p['pi'], n) / n, mu=np.repeat(p['mu'], n, 0), C_bins=np.repeat(p['C_bins'], n, 0))
    a, c = (FM.FieldMixture(v, CPU).posterior(op, b, y, sigma) for v in (p, q)); kw = dict(rtol=0, atol=1e-10)
    torch.testing.assert_close(c.w.reshape(1, K, n).sum(2), a.w, **kw); torch.testing.assert_close(c.log_evidence, a.log_evidence, rtol=0, atol=1e-8)
    torch.testing.assert_close(c.mean(), a.mean(), **kw); torch.testing.assert_close(c.sd_map(), a.sd_map(), **kw)


def test_the_tables_follow_the_sensor():
    """One set of tables is kept: another sensor, noise level or offset must replace it."""
    p = mixture(0.1); mix = FM.FieldMixture(p, CPU); x = cube(p, 0, 1)
    for S, sigma in ((6, 0.1), (6, 0.02), (9, 0.02), (6, 0.1)):
        op, b, y = reading(response(S), x, sigma, 2)
        torch.testing.assert_close(mix.estimate(op, b, y, sigma), FM.FieldMixture(p, CPU).estimate(op, b, y, sigma))
        torch.testing.assert_close(mix.estimate(op, b + 0.1, y + 0.1, sigma), mix.estimate(op, b, y, sigma))
    with pytest.raises(ValueError):
        mix.estimate(op, b, y, 0.0)


# --------------------------------------------------------------------------------------------- the fit
def training(n=60, spread=0.6, seed=0):
    """n cubes from the mixture, their components and their moments."""
    p = mixture(spread); k = np.random.default_rng(seed).integers(0, K, n); x = np.stack([cube(p, c, 1000 * seed + 100 + i) for i, c in enumerate(k)])
    m = [FM.cube_moments(c) for c in x]
    return p, k, x, FM.MixtureFit(np.stack([a for a, _ in m]), np.stack([b for _, b in m]), (H, W), CPU)


def test_one_component_is_the_pooled_field():
    _, _, x, fit = training(); p = fit.fit(1); mu, C = SM.fit_moments(x, H, W, L)
    np.testing.assert_allclose(p['mu'][0], mu, atol=1e-12); np.testing.assert_allclose(p['C_bins'][0], C, atol=1e-12); assert p['n_cubes'].tolist() == [60]


def test_the_m_step_shrinks_towards_the_pooled_field():
    """Against moments taken straight from the coefficients; a label nobody carries is dropped."""
    _, _, x, fit = training(); lab = np.random.default_rng(5).integers(0, 3, len(x)) * 2                    # labels 0, 2, 4
    pi, m, C = (a.numpy() for a in fit.m_step(torch.as_tensor(lab)))
    z = np.stack([dctn(c, axes=(0, 1), norm='ortho') for c in x]); pool = SM.fit_moments(x, H, W, L)
    assert len(pi) == 3
    for j, k in enumerate((0, 2, 4)):
        q = z[lab == k]; n = len(q); assert pi[j] == n / len(x)
        mean = (q[:, 0, 0].sum(0) + 3 * z[:, 0, 0].mean(0)) / (n + 3); np.testing.assert_allclose(m[j], mean, atol=1e-12)
        for b in range(1, NB):
            v = q[:, BINS == b].reshape(-1, L); np.testing.assert_allclose(C[j, b], (v.T @ v / (BINS == b).sum() + 3 * pool[1][b]) / (n + 3), atol=1e-12)
        d, r = q[:, 0, 0] - mean, mean - z[:, 0, 0].mean(0)
        np.testing.assert_allclose(C[j, 0], (d.T @ d + 30 * pool[1][0] + 3 * np.outer(r, r)) / (n + 30), atol=1e-12)


def test_the_e_step_is_the_dense_density():
    """E_e log N(x + e; m, C + floor^2 I): the density of the cube itself less half the trace of floor^2 times the precision."""
    p, _, x, fit = training(8); m = p['mu'] * np.sqrt(H * W); f2 = FM.FLOOR ** 2
    got = fit.log_density(*(torch.as_tensor(a) for a in (p['pi'], m, p['C_bins']))).numpy()
    for k in range(K):
        mean, C = dense_field(p, k); C = C + f2 * np.eye(len(C)); lp = multivariate_normal(mean, C).logpdf(x.reshape(len(x), -1))
        want = np.log(p['pi'][k]) + lp - 0.5 * f2 * np.trace(np.linalg.inv(C))
        np.testing.assert_allclose(got[:, k], want, rtol=1e-9)


def test_the_m_step_maximises_the_objective():
    """J at fixed labels falls for every small change of a component's mean or of one of its covariances, and the prior is 0 at the pooled field."""
    _, k, _, fit = training(); lab = torch.as_tensor(k); pi, m, C = fit.m_step(lab)
    g = torch.Generator().manual_seed(0); r = lambda *s: torch.randn(s, generator=g, dtype=torch.float64)
    J = lambda pi, m, C: float(fit.log_density(pi, m, C)[torch.arange(fit.N), lab].sum() + fit.log_prior(m, C).sum()); best = J(pi, m, C)
    for b in range(NB):
        for sign in (1, -1):
            e = torch.eye(L, dtype=torch.float64) + sign * 1e-2 * r(L, L); D = C.clone(); D[:, b] = e @ C[:, b] @ e.T; assert J(pi, m, D) < best
    for sign in (1, -1):
        assert J(pi, m + sign * 1e-2 * r(K, L), C) < best and J(torch.softmax(torch.log(pi) + sign * 0.05 * r(K), 0), m, C) < best
    assert abs(float(fit.log_prior(fit.m0[None], fit.C0[None]))) < 1e-8 and bool((fit.log_prior(m, C) < 0).all())


def test_em_finds_planted_fields():
    """Three distinct fields, 300 cubes: the components are the planted ones up to their order, J never falls and the last step moves no cube."""
    p, k, _, fit = training(300); got = fit.fit(3, seed=1); J = got['em_J']; assert len(J) > 2 and (np.diff(J) > -1e-6).all() and got['em_moved_last'] == 0
    assert J[-1] == got['em_J_restarts'].max() and got['seed_kept'] == 1 + got['em_J_restarts'].argmax() and np.isclose(got['pi'].sum(), 1)
    match = [int(np.argmin(np.abs(np.log(got['C_bins'][:, 1:, 5, 5] / p['C_bins'][j, 1:, 5, 5])).sum(1))) for j in range(3)]
    assert sorted(match) == [0, 1, 2]
    assert got['n_cubes'][match].tolist() == np.bincount(k).tolist()
    np.testing.assert_allclose(np.log(got['C_bins'][match][:, 1:, 5, 5] / p['C_bins'][:, 1:, 5, 5]), 0, atol=0.35)
    again = fit.fit(3, seed=1); np.testing.assert_array_equal(got['C_bins'], again['C_bins']); FM.check_field_mixture(got); FM.FieldMixture(got, CPU)


def test_more_components_than_fields_still_climb():
    """K = 12 for three fields, with components that die on the way: J still never falls."""
    fit = training(120, seed=2)[3]
    for s in range(3):
        J = fit._run(12, s, 300)[1]; assert (np.diff(J) > -1e-6).all()


def test_malformed_priors_are_refused(tmp_path):
    p = mixture(0.1); np.savez(tmp_path / 'p.npz', **p); q = FM.load_field_mixture(tmp_path / 'p.npz')
    FM.check_field_mixture(q); np.testing.assert_array_equal(q['C_bins'], p['C_bins'])
    for bad in (dict(kind=np.array('x')), dict(pi=np.array([0.5, 0.3, 0.1])), dict(mu=p['mu'][:2]),
                dict(C_bins=p['C_bins'][:, 1:]), dict(bins=np.flip(p['bins'], 0))):
        with pytest.raises(ValueError):
            FM.FieldMixture(dict(p, **bad), CPU)


def test_the_choice_of_K_and_the_score():
    from scripts.sensor import make_field_mixture as M
    ev = {1: np.zeros((4, 3)), 32: np.full((4, 3), 2.0), 128: np.vstack([np.full((1, 3), 9.0), np.zeros((3, 3))])}; assert M.choose(ev) == 128
    x = torch.zeros(2, 64, 4, 4, dtype=torch.float64); off = torch.tensor([0.1, 3.0])[:, None, None, None]
    np.testing.assert_allclose(M.rmse(x + off, x).numpy(), [5.0, 50.0], rtol=1e-6)                       # clamped to 1
    r = M.interval(np.log([0.5, 2.0, 1.0, 1.0]), ['a/1_1', 'a/1_2', 'a/2_1', 'a/3_1'])
    assert np.isclose(r['ratio'], 1.0) and r['wins'] == 1 and r['clusters'] == 3


def test_existing_outputs_are_refused(tmp_path):
    from scripts.sensor import make_field_mixture as M
    (tmp_path / 'field_mixture_drive.npz').write_bytes(b'x')
    with pytest.raises(FileExistsError):
        M.main(['--out_dir', str(tmp_path), '--diag', str(tmp_path / 'd.json')])
