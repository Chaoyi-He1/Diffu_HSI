"""Phase 3e (spec 2026-12-19 mixture-prior regressor): the centre and posterior-std map under a Gaussian mixture prior
over cubes. Every pixel of a cube comes from one component k, drawn once per cube with probability pi_k; given k the
pixels are independent, x_p ~ N(mu_k, C_k), as under the single Gaussian prior of mmse.py. Given the cube's readings Y:

    w_k(Y)       = pi_k prod_p p_k(y_p) / sum_j pi_j prod_p p_j(y_p)
                   sequential: p_k(y_p) = N(y_p; R^T mu_k, R^T C_k R + sigma^2 I)
                   snapshot:   p_k(y_p) = N(y_p,c; r_c^T mu_k, r_c^T C_k r_c + sigma^2), c the channel pixel p measures
    E[x_p | Y]   = sum_k w_k xhat_k,p                                    xhat_k: the component's MMSE map (mmse.mmse_maps)
    Var[x_p | Y] = sum_k w_k (s_k,p^2 + (xhat_k,p - E[x_p | Y])^2)       per band of the 64-band grid

Both moments are exact on the 64-band grid (it is a linear map of the 31 bands). When one weight is 1 (to float64
precision) the maps are the component's own maps. The prior file (scripts/sensor/make_mixture_prior.py) holds, per
component k, mu_k and C_k on the trainer scale like a single prior's mu and C, and log_pi, names, kind = 'cube_mixture'.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from data_loader.mmse import mmse_maps, prior01

KIND = 'cube_mixture'
LOG2PI = float(np.log(2.0 * np.pi))


def is_mixture(prior):
    """True for a mixture prior file's dict (it carries kind = 'cube_mixture')."""
    return 'kind' in prior and str(np.asarray(prior['kind'])) == KIND


def n_components(prior):
    return int(np.asarray(prior['log_pi']).shape[0])


def component(prior, k):
    """Component k as a single-Gaussian prior dict (trainer-scale mu, C), the form mmse.mmse_maps reads."""
    return dict(mu=np.asarray(prior[f'mu_{k}'], np.float64), C=np.asarray(prior[f'C_{k}'], np.float64))


def check_mixture(prior):
    """Refuse a malformed mixture dict: log_pi must be a normalised [K] log-probability with K >= 2 and every component
    must have mu [L] and a symmetric C [L, L]."""
    if not is_mixture(prior):
        raise ValueError(f"not a mixture prior (kind {prior.get('kind')!r})")
    lp = np.asarray(prior['log_pi'], np.float64)
    if lp.ndim != 1 or lp.shape[0] < 2 or not np.isclose(np.exp(lp).sum(), 1.0, atol=1e-12):
        raise ValueError(f'log_pi must be a normalised log-probability over >= 2 components, got {lp}')
    for k in range(lp.shape[0]):
        c = component(prior, k)
        if c['mu'].ndim != 1 or c['C'].shape != (c['mu'].shape[0],) * 2 or not np.allclose(c['C'], c['C'].T):
            raise ValueError(f'component {k}: mu {c["mu"].shape}, C {c["C"].shape} (C must be symmetric [L, L])')


def loglik_sequential(y, R, mu01, C01, noise_var):
    """Sum over pixels of log N(y_p; R^T mu, R^T C R + noise_var I); y [N, S], physical (x01) scale, float64."""
    R = np.asarray(R, np.float64)
    G = R.T @ np.asarray(C01, np.float64) @ R + float(noise_var) * np.eye(R.shape[1])
    cf = cho_factor(0.5 * (G + G.T), lower=True)
    r = np.asarray(y, np.float64) - np.asarray(mu01, np.float64) @ R               # [N, S]
    quad = float(np.sum(r * cho_solve(cf, r.T).T))
    logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
    n, s = r.shape
    return -0.5 * (quad + n * (logdet + s * LOG2PI))


def loglik_snapshot(y_k, k, R, mu01, C01, noise_var):
    """Sum over pixels of log N(y_p; r_c^T mu, r_c^T C r_c + noise_var), r_c = R[:, c] the channel pixel p measures."""
    R = np.asarray(R, np.float64)
    r = R[:, np.asarray(k).astype(int)].T                                          # [N, L]
    m = r @ np.asarray(mu01, np.float64)
    v = np.sum((r @ np.asarray(C01, np.float64)) * r, 1) + float(noise_var)
    e = np.asarray(y_k, np.float64) - m
    return -0.5 * float(np.sum(LOG2PI + np.log(v) + e ** 2 / v))


def component_logliks(y, mask, R, prior, sigma):
    """[K] log p_k(Y) of one cube y [H, W, S]; mask None / all ones = sequential, one-hot [H, W, S] = snapshot."""
    S = y.shape[-1]
    nv = float(sigma) ** 2
    yf = np.asarray(y, np.float64).reshape(-1, S)
    snapshot = mask is not None and not np.all(np.asarray(mask) == 1)
    if snapshot:
        ch = np.asarray(mask).reshape(-1, S).argmax(1)
        yk = yf[np.arange(len(ch)), ch]
    out = []
    for k in range(n_components(prior)):
        mu01, C01 = prior01(component(prior, k))
        out.append(loglik_snapshot(yk, ch, R, mu01, C01, nv) if snapshot else loglik_sequential(yf, R, mu01, C01, nv))
    return np.array(out)


def mixture_weights(y, mask, R, prior, sigma):
    """[K] posterior component weights w_k(Y) (float64, sum 1) and the [K] log-likelihoods they come from."""
    ll = component_logliks(y, mask, R, prior, sigma)
    a = np.asarray(prior['log_pi'], np.float64) + ll
    a = a - a.max()
    w = np.exp(a)
    return w / w.sum(), ll


def combine(w, maps):
    """Mixture moments from the components' (x_hat, std) maps [H, W, M] (trainer scale; None for a component of weight 0)
    and weights w [K] -> float32 (x_hat, std). When one weight is the only non-zero one, its component's maps are
    returned unchanged."""
    w = np.asarray(w, np.float64)
    nz = [k for k in range(len(w)) if w[k] > 0]
    if len(nz) == 1:
        return np.asarray(maps[nz[0]][0], np.float32), np.asarray(maps[nz[0]][1], np.float32)
    xs = {k: np.asarray(maps[k][0], np.float64) for k in nz}
    mean = sum(w[k] * xs[k] for k in nz)
    var = sum(w[k] * (np.asarray(maps[k][1], np.float64) ** 2 + (xs[k] - mean) ** 2) for k in nz)
    return mean.astype(np.float32), np.sqrt(np.maximum(var, 0.0)).astype(np.float32)


def mixture_maps(y, mask, R, prior, sigma, A):
    """The mixture prior's (x_hat, std) maps [H, W, M] float32 on the trainer scale, as mmse.mmse_maps returns for a
    single prior, and the cube's [K] component weights. mask None / all ones = sequential, one-hot = snapshot."""
    w, _ = mixture_weights(y, mask, R, prior, sigma)
    maps = [mmse_maps(y, mask, R, component(prior, k), sigma, A) if w[k] > 0 else None for k in range(len(w))]
    x, s = combine(w, maps)
    return x, s, w
