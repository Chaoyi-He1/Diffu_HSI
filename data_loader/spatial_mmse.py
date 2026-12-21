"""The spatial-spectral linear MMSE estimate ("W", a Wiener filter; spec 2026-12-21 spatial-linear-baseline).

The per-pixel estimate L (mmse.py) treats the pixels of a cube as independent. Here the cube is one stationary Gaussian field:

    x(p) = mu + z(p),   z = sum_k phi_k(p) c_k,   c_k ~ N(0, C_b(k)) independent,

phi_k the orthonormal 2-D DCT basis of the H x W patch and b(k) the radial frequency bin round(|k|). mu [L] and one [L, L]
covariance per bin are measured on training patches (scripts/sensor/make_spatial_prior.py); nothing else is learned or tuned.
Given y = R^T x + white noise the posterior is exact:

    sequential  every pixel measured in every state: the DCT decouples the frequencies, one small gain per bin;
    snapshot    one state per pixel (the fixed mosaic): the [HW, HW] covariance K0 of the readings is decomposed once,
                K0 + sigma^2 I = U (lam + sigma^2) U^T, for every sigma;
    pixels      an arbitrary set of fully measured pixels: the readings' covariance is solved directly when it is small, otherwise by
                conjugate gradients (mean only).

spatial_maps returns the mean and the standard deviation per pixel and band, on the 64-band grid and the trainer scale, as
mmse.mmse_maps does, so a prior file of this kind is read wherever a linear prior is (HFDSensorSim). numpy / scipy only.
"""
import numpy as np
from scipy.fft import dctn, idctn
from scipy.linalg import cho_factor, cho_solve

KIND = 'spatial_dct'
DENSE_MAX = 7680                                 # pixels(): systems up to this size (256 pixels x 30 states) are factorised
SNR_GRID = np.arange(20.0, 60.01, 0.5)           # the snapshot variance is tabulated on these SNRs (the training family's range)


def is_spatial(prior):
    return 'kind' in prior and str(np.asarray(prior['kind'])) == KIND


def radial_bins(H, W):
    """[H, W] int: the bin round(sqrt(i^2 + j^2)) of the DCT frequency (i, j); 0 is the patch mean alone."""
    return np.rint(np.hypot(np.arange(H)[:, None], np.arange(W)[None, :])).astype(int)


def check_spatial(prior):
    if not is_spatial(prior):
        raise ValueError(f"not a spatial prior (kind {prior.get('kind')!r})")
    C, L, B = np.asarray(prior['C_bins']), np.asarray(prior['mu']).shape[0], np.asarray(prior['bins'])
    if C.ndim != 3 or C.shape[1:] != (L, L) or not np.allclose(C, C.transpose(0, 2, 1)):
        raise ValueError(f'C_bins {C.shape} must hold symmetric [{L}, {L}] matrices')
    if not np.array_equal(B, radial_bins(*B.shape)) or B.max() + 1 != len(C):
        raise ValueError(f'bins {B.shape} do not index the {len(C)} covariances')


def fit_moments(cubes, H, W, L):
    """(mu [L], C_bins [nb, L, L]) of an iterable of cubes [H, W, L]: the mean spectrum, and per bin the second moment of the
    DCT coefficients about it (the constant mu only enters the bin 0)."""
    bins = radial_bins(H, W)
    nb, count = bins.max() + 1, np.bincount(bins.ravel())
    order = np.argsort(bins.ravel(), kind='stable')
    edges = np.concatenate([[0], np.cumsum(count)])
    S, dc, n = np.zeros((nb, L, L)), np.zeros(L), 0
    for x in cubes:
        z = dctn(np.asarray(x, np.float64), axes=(0, 1), norm='ortho').reshape(-1, L)[order]
        dc += z[0]; n += 1
        for b in range(nb):
            v = z[edges[b]:edges[b + 1]]
            S[b] += v.T @ v
    C = S / (n * count)[:, None, None]
    m0 = dc / n                                  # E c_0 = sqrt(HW) mu
    C[0] -= np.outer(m0, m0)
    return m0 / np.sqrt(H * W), 0.5 * (C + C.transpose(0, 2, 1))


def _sym_sqrt(C):
    w, V = np.linalg.eigh(C)
    return V * np.sqrt(np.maximum(w, 0.0))[..., None, :]


class SpatialPosterior:
    """The exact posterior of one prior and one response matrix R [L, S] on the x01 scale; A [M, L] lifts to the 64-band grid."""

    def __init__(self, prior, R, A):
        check_spatial(prior)
        self.mu = (np.asarray(prior['mu'], np.float64) + 1.0) / 2.0
        self.C = np.asarray(prior['C_bins'], np.float64) / 4.0
        self.R, self.A = np.asarray(R, np.float64), np.asarray(A, np.float64)
        self.bins = np.asarray(prior['bins']).astype(int)
        self.H, self.W = self.bins.shape
        self.L, self.S, self.M = self.R.shape[0], self.R.shape[1], self.A.shape[0]
        self.order = np.argsort(self.bins.ravel(), kind='stable')
        self.edges = np.concatenate([[0], np.cumsum(np.bincount(self.bins.ravel()))])
        self.lam, self.U = np.linalg.eigh(self.R.T @ self.C @ self.R)            # per bin: R^T C R = U lam U^T
        self.lam = np.maximum(self.lam, 0.0)
        self.CRU = self.C @ self.R @ self.U                                      # [nb, L, S]
        F = self.A @ self.CRU
        self.F2 = F ** 2                                                         # [nb, M, S]
        self.var0 = np.einsum('ml,blk,mk->bm', self.A, self.C, self.A)           # prior variance per bin on the 64-band grid
        phi_h, phi_w = (dctn(np.eye(n), axes=(0,), norm='ortho') ** 2 for n in (self.H, self.W))    # [frequency, position]
        self.phi2 = np.stack([np.einsum('ij,ip,jq->pq', (self.bins == b).astype(float), phi_h, phi_w)
                              for b in range(len(self.C))], -1)                  # [H, W, nb]: sum of phi_k(p)^2 over the bin
        self._snap, self._chol = None, None

    def _per_bin(self, z, G):
        """Apply G [nb, out, in] to the coefficients z [H, W, in]."""
        f = z.reshape(-1, z.shape[-1])[self.order]
        out = np.empty((f.shape[0], G.shape[1]))
        for b in range(len(G)):
            s = slice(self.edges[b], self.edges[b + 1])
            out[s] = f[s] @ G[b].T
        r = np.empty_like(out); r[self.order] = out
        return r.reshape(self.H, self.W, -1)

    def _lift(self, x, var):
        return (2.0 * (x @ self.A.T) - 1.0).astype(np.float32), None if var is None else (2.0 * np.sqrt(np.maximum(var, 0.0))).astype(np.float32)

    # ------------------------------------------------------------------------- sequential
    def sequential(self, y, sigma):
        d = 1.0 / (self.lam + float(sigma) ** 2)                                 # [nb, S]
        G = np.einsum('bls,bs,bts->blt', self.CRU, d, self.U)
        c = self._per_bin(dctn(np.asarray(y, np.float64) - self.mu @ self.R, axes=(0, 1), norm='ortho'), G)
        var = self.phi2 @ (self.var0 - np.einsum('bms,bs->bm', self.F2, d))
        return self._lift(self.mu + idctn(c, axes=(0, 1), norm='ortho'), var)

    # ------------------------------------------------------------------------- snapshot
    def _basis(self):
        """[frequency, pixel] orthonormal DCT basis, the frequencies in bin order (self.edges)."""
        return np.kron(dctn(np.eye(self.H), axes=(0,), norm='ortho'), dctn(np.eye(self.W), axes=(0,), norm='ortho'))[self.order]

    def _readings_cov(self, ch):
        """[N, N] covariance of the noise-free readings r_ch(p)^T x(p)."""
        N, D = self.H * self.W, self._basis()
        Q, K0 = self.R.T @ self.C @ self.R, np.zeros((N, N))
        for b in range(len(self.C)):
            P = D[self.edges[b]:self.edges[b + 1]]
            K0 += (P.T @ P) * Q[b][ch[:, None], ch[None, :]]
        return K0

    def _cross(self, a, ch):
        """Cov(x, readings) a for a [n, N] -> [n, H, W, L]."""
        f = (a[:, :, None] * self.R.T[ch][None]).reshape(-1, self.H, self.W, self.L)
        z = dctn(f, axes=(1, 2), norm='ortho')
        return idctn(np.stack([self._per_bin(q, self.C) for q in z]), axes=(1, 2), norm='ortho')

    def snapshot_tables(self, ch, sigma2s, block=64):
        """dict(ch, lam [N], U [N, N], sigma2s, var [g, H, W, M] float32): everything snapshot() needs for the mosaic ch [N]."""
        lam, U = np.linalg.eigh(self._readings_cov(ch))
        lam = np.maximum(lam, 0.0)
        w = 1.0 / (lam[None] + np.asarray(sigma2s, np.float64)[:, None])         # [g, N]
        red = np.zeros((len(w), self.H * self.W * self.M))
        for a in range(0, len(lam), block):
            B = (self._cross(U[:, a:a + block].T, ch) @ self.A.T).reshape(-1, self.H * self.W * self.M)
            red += w[:, a:a + block] @ B ** 2
        var = (self.phi2 @ self.var0).ravel()[None] - red
        return dict(ch=np.asarray(ch), lam=lam, U=U, sigma2s=np.asarray(sigma2s, np.float64),
                    var=np.maximum(var, 0.0).reshape(-1, self.H, self.W, self.M).astype(np.float32))

    def use_tables(self, t):
        self._snap = t

    def snapshot(self, y, mask, sigma):
        s2, ch = float(sigma) ** 2, np.asarray(mask).reshape(-1, self.S).argmax(1)
        t = self._snap
        if t is None or not np.array_equal(t['ch'], ch) or not t['sigma2s'].min() * (1 - 1e-9) <= s2 <= t['sigma2s'].max() * (1 + 1e-9):
            t = self._snap = self.snapshot_tables(ch, [s2])
        yk = np.asarray(y, np.float64).reshape(-1, self.S)[np.arange(len(ch)), ch] - self.mu @ self.R[:, ch]
        alpha = t['U'] @ ((yk @ t['U']) / (t['lam'] + s2))
        x = self.mu + self._cross(alpha[None], ch)[0]
        g = np.log(t['sigma2s'])
        o = np.argsort(g); q = float(np.interp(np.log(s2), g[o], np.arange(len(g))))
        i = min(int(q), len(g) - 1); j = min(i + 1, len(g) - 1); f = q - i
        return self._lift(x, (1 - f) * t['var'][o[i]].astype(np.float64) + f * t['var'][o[j]])

    # ------------------------------------------------------------------------- a set of measured pixels
    def pixels(self, y, measured, sigma, tol=1e-9, max_iter=20000):
        """Mean only: y [H, W, S] read at the pixels `measured` (bool [H, W]). The readings are rotated to the principal states of
        their prior covariance; states whose variance is below 1e-8 sigma^2 carry nothing and are dropped. Up to DENSE_MAX readings the
        system is factorised (the factor is kept for the next cube with the same pixels). Beyond that CG runs until the residual is tol
        times the right-hand side; a run that does not reach it raises."""
        s2, m = float(sigma) ** 2, np.asarray(measured, bool)[..., None]
        tot = np.einsum('b,bst->st', np.diff(self.edges) / (self.H * self.W), self.R.T @ self.C @ self.R)
        w, V = np.linalg.eigh(tot)
        V = V[:, w > 1e-8 * s2]
        Rr = self.R @ V
        G, CR = Rr.T @ self.C @ Rr, self.C @ Rr
        dct, idct = (lambda a: dctn(a, axes=(0, 1), norm='ortho')), (lambda a: idctn(a, axes=(0, 1), norm='ortho'))
        op = lambda a: m * idct(self._per_bin(dct(a), G)) + s2 * a
        r = rhs = m * ((np.asarray(y, np.float64) - self.mu @ self.R) @ V)
        on = np.flatnonzero(m.ravel())
        if len(on) * V.shape[1] <= DENSE_MAX:
            key = (on.tobytes(), s2)
            if self._chol is None or self._chol[0] != key:
                D = self._basis()[:, on]
                K = sum(np.kron(D[self.edges[b]:self.edges[b + 1]].T @ D[self.edges[b]:self.edges[b + 1]], G[b]) for b in range(len(G)))
                self._chol = key, cho_factor(K + s2 * np.eye(len(K)), lower=True)
            a = np.zeros_like(rhs)
            a.reshape(-1, V.shape[1])[on] = cho_solve(self._chol[1], rhs.reshape(-1, V.shape[1])[on].ravel()).reshape(len(on), -1)
            return self._lift(self.mu + idct(self._per_bin(dct(a), CR)), None)[0]
        a, p, rr = np.zeros_like(rhs), rhs, float(np.sum(rhs ** 2))
        stop = tol ** 2 * rr
        for _ in range(max_iter):
            if rr <= stop:
                break
            q = op(p); s = rr / float(np.sum(p * q))
            a = a + s * p; r = r - s * q
            new = float(np.sum(r ** 2)); p = r + (new / rr) * p; rr = new
        else:
            raise RuntimeError(f'CG did not converge in {max_iter} iterations (residual {np.sqrt(rr / stop) * tol:.1e})')
        return self._lift(self.mu + idct(self._per_bin(dct(a), CR)), None)[0]


def prior_tables(prior):
    """The device-1 snapshot tables stored in a prior file (make_spatial_prior.py), or None."""
    keys = ('ch', 'lam', 'U', 'sigma2s', 'var')
    return {k: np.asarray(prior['snap_' + k]) for k in keys} if 'snap_U' in prior else None


def spatial_maps(post, y, mask, sigma):
    """(x_hat, std) [H, W, M] float32 on the trainer scale from a SpatialPosterior; mask None / all ones = sequential, one-hot = snapshot."""
    if mask is None or np.all(np.asarray(mask) == 1):
        return post.sequential(y, sigma)
    return post.snapshot(y, mask, sigma)
