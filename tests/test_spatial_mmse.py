"""The spatial-spectral linear MMSE (data_loader/spatial_mmse.py) against the dense Gaussian posterior on small patches."""
import numpy as np
import pytest

from data_loader import spatial_mmse as SM

H, W, L, S = 7, 6, 5, 4


@pytest.fixture(scope='module')
def world():
    """A small prior, its dense covariance over all H W L unknowns, a response matrix and a lift matrix."""
    rng = np.random.default_rng(0)
    bins = SM.radial_bins(H, W); nb = bins.max() + 1
    C = np.stack([(lambda q: q @ q.T * 4 / (1 + b) ** 2)(rng.normal(size=(L, L)) * 0.2) for b in range(nb)])
    prior = dict(kind=np.array(SM.KIND), mu=rng.uniform(-0.5, 0.5, L), C_bins=C, bins=bins)
    from scipy.fft import dctn
    basis = np.stack([dctn(np.eye(H * W)[p].reshape(H, W), norm='ortho').ravel() for p in range(H * W)], 1)    # [frequency, pixel]
    K = sum(np.kron(basis[bins.ravel() == b].T @ basis[bins.ravel() == b], C[b] / 4) for b in range(nb))      # x01 scale, pixel-major
    return prior, K, rng.uniform(0, 1, (L, S)), rng.uniform(0, 1, (8, L))


def dense(world, G, y, s2):
    """The exact posterior for readings y = G x + noise: lifted mean and std on the trainer scale."""
    prior, K, _, A = world
    mu = np.tile((prior['mu'] + 1) / 2, H * W); lift = np.kron(np.eye(H * W), A)
    gain = K @ G.T @ np.linalg.inv(G @ K @ G.T + s2 * np.eye(len(G)))
    m, P = mu + gain @ (y - G @ mu), K - gain @ G @ K
    return (2 * lift @ m - 1).reshape(H, W, -1), 2 * np.sqrt(np.einsum('ij,jk,ik->i', lift, P, lift)).reshape(H, W, -1)


def reading(world, sigma, seed):
    prior, K, R, _ = world
    rng = np.random.default_rng(seed)
    x = np.tile((prior['mu'] + 1) / 2, H * W) + np.linalg.cholesky(K + 1e-12 * np.eye(len(K))) @ rng.normal(size=H * W * L)
    return x.reshape(H, W, L) @ R + sigma * rng.normal(size=(H, W, S))


@pytest.mark.parametrize('sigma', [0.3, 0.02])
def test_sequential_is_the_exact_posterior(world, sigma):
    prior, _, R, A = world
    y = reading(world, sigma, 1)
    x, s = SM.spatial_maps(SM.SpatialPosterior(prior, R, A), y, None, sigma)
    xd, sd = dense(world, np.kron(np.eye(H * W), R.T), y.ravel(), sigma ** 2)
    np.testing.assert_allclose(x, xd, atol=2e-5); np.testing.assert_allclose(s, sd, atol=2e-5)


@pytest.mark.parametrize('sigma', [0.3, 0.02])
def test_snapshot_is_the_exact_posterior(world, sigma):
    prior, _, R, A = world
    ch = np.random.default_rng(3).integers(0, S, H * W)
    mask = np.eye(S)[ch].reshape(H, W, S)
    y = reading(world, sigma, 2) * mask
    G = np.zeros((H * W, H * W * L))
    for p in range(H * W):
        G[p, p * L:(p + 1) * L] = R[:, ch[p]]
    xd, sd = dense(world, G, y.reshape(-1, S)[np.arange(H * W), ch], sigma ** 2)
    post = SM.SpatialPosterior(prior, R, A)
    x, s = SM.spatial_maps(post, y, mask, sigma)
    np.testing.assert_allclose(x, xd, atol=2e-5); np.testing.assert_allclose(s, sd, atol=2e-5)
    post.use_tables(post.snapshot_tables(ch, np.geomspace(1e-5, 1, 200)))        # tabulated variance, exact mean
    x2, s2 = SM.spatial_maps(post, y, mask, sigma)
    np.testing.assert_allclose(x2, xd, atol=2e-5); np.testing.assert_allclose(s2, sd, rtol=2e-3)


@pytest.mark.parametrize('sigma', [0.3, 0.02])
@pytest.mark.parametrize('dense_max', [0, 5000])                                  # conjugate gradients, factorisation
def test_a_set_of_pixels_is_the_exact_posterior_mean(world, sigma, dense_max, monkeypatch):
    monkeypatch.setattr(SM, 'DENSE_MAX', dense_max)
    prior, _, R, A = world
    m = np.random.default_rng(4).random((H, W)) < 0.4
    y = reading(world, sigma, 5) * m[..., None]
    G = np.kron(np.eye(H * W)[m.ravel()], R.T)
    xd, _ = dense(world, G, y[m].ravel(), sigma ** 2)
    post = SM.SpatialPosterior(prior, R, A)
    np.testing.assert_allclose(post.pixels(y, m, sigma), xd, atol=2e-5)
    full = np.ones((H, W), bool); y = reading(world, sigma, 6)
    np.testing.assert_allclose(post.pixels(y, full, sigma), post.sequential(y, sigma)[0], atol=2e-5)


def test_more_states_than_bands_and_a_single_state(world):
    prior, _, _, A = world
    for n in (1, 9):
        R = np.random.default_rng(n).uniform(0, 1, (L, n)); y = np.random.default_rng(7).uniform(0, 1, (H, W, n))
        xd, sd = dense(world, np.kron(np.eye(H * W), R.T), y.ravel(), 0.01)
        x, s = SM.SpatialPosterior(prior, R, A).sequential(y, 0.1)
        np.testing.assert_allclose(x, xd, atol=2e-5); np.testing.assert_allclose(s, sd, atol=2e-5)


def test_the_fit_recovers_the_moments(world):
    prior, K, _, _ = world
    rng = np.random.default_rng(8); root = np.linalg.cholesky(K + 1e-12 * np.eye(len(K)))
    cubes = [((prior['mu'] + 1) / 2 + (root @ rng.normal(size=len(K))).reshape(H, W, L)) * 2 - 1 for _ in range(6000)]
    mu, C = SM.fit_moments(iter(cubes), H, W, L)
    np.testing.assert_allclose(mu, prior['mu'], atol=0.02)
    np.testing.assert_allclose(C, prior['C_bins'], atol=0.08 * np.abs(prior['C_bins']).max())
    one = np.stack(cubes[:50])
    pix = (one - SM.fit_moments(iter(cubes[:50]), H, W, L)[0]).reshape(-1, L)    # Parseval: the bins' total is the per-pixel covariance
    C50, cnt = SM.fit_moments(iter(cubes[:50]), H, W, L)[1], np.bincount(prior['bins'].ravel())
    np.testing.assert_allclose(np.einsum('b,bij->ij', cnt / (H * W), C50), pix.T @ pix / len(pix), atol=1e-10)


def test_malformed_priors_are_refused(world):
    prior, *_ = world
    SM.check_spatial(prior)
    with pytest.raises(ValueError, match='not a spatial prior'):
        SM.check_spatial(dict(mu=1, C=2))
    with pytest.raises(ValueError, match='symmetric'):
        SM.check_spatial(dict(prior, C_bins=prior['C_bins'] + np.triu(np.ones((L, L)), 1)))
    with pytest.raises(ValueError, match='do not index'):
        SM.check_spatial(dict(prior, C_bins=prior['C_bins'][:-1]))
