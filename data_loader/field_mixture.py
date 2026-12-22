"""W_mix: the exact posterior under a mixture of stationary Gaussian fields, a stronger classical opponent than W and still without a network.

W (spatial_mmse.py) treats every cube as a draw of one Gaussian field. Here a cube is drawn from one of K such fields, chosen once per cube:

    k ~ pi,   x(p) = mu_k + sum_j phi_j(p) c_j,   c_j ~ N(0, C_k,b(j)) independent,

phi_j the orthonormal 2-D DCT basis and b(j) the radial frequency bin, both as in spatial_mmse.py. For a sequential reading y = H x + b + sigma n (every
pixel in every state; any response matrix with any number of states) the posterior is a Gaussian mixture in closed form:

    w_k(y)     prop. to pi_k N(y; H mu_k + b, Cov_k(y))               the frequencies are independent given k
    E[x | y] = sum_k w_k m_k(y)                                       m_k: W's estimate with field k
    Var[x|y] = sum_k w_k (Var_k + (m_k - E[x | y])^2)

    mix = FieldMixture(prior, device)                                 # K = 1 with W's own field is W; a prior of spatial_mmse.py may be passed as it is
    mix.estimate(H, b, y, sigma), mix.sd_map(...), mix.draw(..., seeds), mix.weights(...), mix.log_evidence(...)
    post = mix.posterior(H, b, y, sigma)                              # the same as one object, when more than one of them is needed

y is [B, O, H, W] and x [B, 64, H, W] on the 64-band trainer scale, H [O, 64] and b [O] from sensor_forward.guidance_operator: the conventions of
model.wiener_diffusion.FieldMeasurement. Nothing is clamped. Everything is float64; inside, a cube is held in its 31 native bands.

fit_mixture is a hard EM on the clean training cubes, from their sufficient statistics (cube_moments). scripts/sensor/make_field_mixture.py runs it.
"""
import numpy as np
import torch
from scipy.fft import dctn

from data_loader.linear_estimate import expand_matrix
from data_loader.spatial_mmse import check_spatial, is_spatial, radial_bins

KIND = 'spatial_dct_mixture'
LOG2PI = float(np.log(2.0 * np.pi))
SHRINK, SHRINK0 = 3.0, 30.0                      # pseudo-cubes of the pooled field: mean and bins >= 1; bin 0 (one coefficient per cube for 31 bands)
FLOOR = 0.01                                     # EM only: SD (trainer scale) of the noise added to every coefficient, 0.5 % of the range
CHUNK = 16                                       # components (or cubes) handled at once where the memory would grow with K
W_MIN = 1e-12                                    # sd_map: components below this weight are left out of the spread between the components
RADIAL_GROUPS = ((1, 3), (3, 6), (6, 11), (11, 21), (21, 41), (41, 10 ** 6))      # k-means features: bins [lo, hi)


# --------------------------------------------------------------------------------------------- the prior
def as_mixture(prior):
    """The mixture dict itself, or the one-component mixture of a spatial prior (W's field)."""
    if is_spatial(prior):
        check_spatial(prior)
        mu, C = (np.asarray(prior[k], np.float64)[None] for k in ('mu', 'C_bins'))
        return dict(kind=np.array(KIND), pi=np.ones(1), mu=mu, C_bins=C, bins=prior['bins'])
    return prior


def check_field_mixture(prior):
    if 'kind' not in prior or str(np.asarray(prior['kind'])) != KIND:
        raise ValueError(f"not a mixture of fields (kind {prior.get('kind')!r})")
    pi, mu, C, B = (np.asarray(prior[k]) for k in ('pi', 'mu', 'C_bins', 'bins'))
    if pi.ndim != 1 or (pi <= 0).any() or not np.isclose(pi.sum(), 1.0, atol=1e-9):
        raise ValueError('pi must hold positive weights that sum to 1')
    if mu.ndim != 2 or len(mu) != len(pi) or C.shape != (len(pi), int(B.max()) + 1, mu.shape[1], mu.shape[1]) or not np.allclose(C, C.transpose(0, 1, 3, 2)):
        raise ValueError(f'mu {mu.shape} and C_bins {C.shape} must be [K, L] and symmetric [K, nb, L, L] with K = {len(pi)}, nb = {int(B.max()) + 1}')
    if not np.array_equal(B, radial_bins(*B.shape)):
        raise ValueError(f'bins {B.shape} are not the radial bins')


def load_field_mixture(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------------------------- the posterior
class FieldMixture:
    def __init__(self, prior, device):
        p = as_mixture(prior); check_field_mixture(p)
        f = dict(device=device, dtype=torch.float64); t = lambda a: torch.as_tensor(np.asarray(a, np.float64)).to(**f)
        bins = np.asarray(p['bins']).astype(int); self.H, self.W = bins.shape
        self.log_pi, self.A = torch.log(t(p['pi'])), t(expand_matrix())
        self.m = t(p['mu']) * (self.H * self.W) ** 0.5                                   # [K, L]: the mean of the coefficient of bin 0
        C = t(p['C_bins'])                                                               # in chunks: the GPU's batched eigh takes 6 GB of workspace for K = 256
        w, V = (torch.cat(a) for a in zip(*(torch.linalg.eigh(0.5 * (c + c.transpose(2, 3))) for c in C.split(CHUNK))))
        self.F = V * torch.sqrt(w.clamp(min=0.0))[..., None, :]                          # [K, nb, L, L]: C_kb = F F^T
        self.K, self.nb, self.L = C.shape[:3]
        self.order = torch.as_tensor(np.argsort(bins.ravel(), kind='stable')).to(device)     # the coefficients are held in bin order
        count = np.bincount(bins.ravel()); self.count, self.edges = t(count), np.concatenate([[0], np.cumsum(count)]).tolist()
        Dh, Dw = (dctn(np.eye(n), axes=(0,), norm='ortho') for n in bins.shape)          # [frequency, position]
        self.Dh, self.Dw = t(Dh), t(Dw)
        self.phi2 = t(np.einsum('bij,ip,jq->bpq', (bins[None] == np.arange(self.nb)[:, None, None]).astype(float), Dh ** 2, Dw ** 2, optimize=True))
        self._key, self._tab = None, None

    def dct(self, x):
        """[B, c, H, W] -> [B, c, HW], the frequencies in bin order."""
        return torch.einsum('kp,bcpq,lq->bckl', self.Dh, x, self.Dw).flatten(2)[:, :, self.order]

    def idct(self, z):
        c = torch.empty_like(z); c[:, :, self.order] = z
        return torch.einsum('kp,bckl,lq->bcpq', self.Dh, c.unflatten(2, (self.H, self.W)), self.Dw)

    def per_bin(self, M, z):
        """Apply M [B, nb, i, j] to the coefficients z [B, j, HW]."""
        return torch.cat([M[:, b] @ z[:, :, self.edges[b]:self.edges[b + 1]] for b in range(self.nb)], 2)

    def tables(self, H, sigma):
        """What depends on the sensor and the noise only (kept for the next batch). The readings are rotated by U, H A = U T with at most L columns: what is
        left of the O states is noise alone and has the same likelihood under every component, so the cost does not grow with the number of states."""
        H, s2 = np.asarray(H, np.float64), float(sigma) ** 2
        if s2 <= 0:
            raise ValueError('the readings need noise (sigma > 0)')
        key = (H.shape, H.tobytes(), s2)
        if self._key != key:
            self._key = self._tab = None                                                 # frees the old tables first
            U, T = torch.linalg.qr(torch.as_tensor(H).to(self.A) @ self.A)               # [O, r], [r, L], r = min(O, L)
            TF = T @ self.F; Q = TF @ TF.transpose(2, 3) + s2 * torch.eye(len(T)).to(T)
            chol = torch.linalg.cholesky(Q)                                              # [K, nb, r, r]
            G = torch.cholesky_solve(TF @ self.F.transpose(2, 3), chol).transpose(2, 3)  # [K, nb, L, r]: the gains
            h = self.m @ T.T                                                             # [K, r]: the reading of the mean
            logdet = 2.0 * (torch.log(torch.diagonal(chol, dim1=2, dim2=3)).sum(2) @ self.count) + self.H * self.W * (len(H) - len(T)) * np.log(s2)
            self._tab = dict(U=U, s2=s2, O=len(H), TF=TF, chol=chol, G=G, h=h, logdet=logdet,
                             off=self.m - (G[:, 0] @ h[:, :, None])[:, :, 0])            # m_k = off at bin 0 + G z
            self._key = key
        return self._tab

    def root(self, tab, k):
        """[n, nb, L, L]: M with M M^T = the posterior covariance of the components k [n] per bin (31 bands), F (I + F^T T^T T F / s2)^-1 F^T."""
        F, TF = self.F[k], tab['TF'][k]
        chol = torch.linalg.cholesky(torch.eye(self.L).to(F) + TF.transpose(2, 3) @ TF / tab['s2'])
        return torch.linalg.solve_triangular(chol, F.transpose(2, 3), upper=False).transpose(2, 3)

    def component_cov(self, H, sigma, k=None):
        """[n, nb, L, L]: the posterior covariance of the DCT coefficients of the components k (default all), in the 31 native bands. No reading enters it."""
        k = torch.as_tensor(np.arange(self.K) if k is None else k).to(self.A.device); M = self.root(self.tables(H, sigma), k)
        return M @ M.transpose(2, 3)

    def posterior(self, H, b, y, sigma):
        return MixturePosterior(self, self.tables(H, sigma), b, y)

    def estimate(self, H, b, y, sigma):
        """[B, 64, H, W]: the posterior mean."""
        return self.posterior(H, b, y, sigma).mean()

    def weights(self, H, b, y, sigma):
        """[B, K]: the posterior probability of every component."""
        return self.posterior(H, b, y, sigma).w

    def log_evidence(self, H, b, y, sigma):
        """[B]: log p(y), the marginal likelihood of each cube's whole reading (natural log)."""
        return self.posterior(H, b, y, sigma).log_evidence

    def sd_map(self, H, b, y, sigma):
        """[B, 64, H, W]: the SD of the posterior, inside and between the components."""
        return self.posterior(H, b, y, sigma).sd_map()

    def draw(self, H, b, y, sigma, seeds):
        """[B, 64, H, W]: one exact posterior draw per cube; seeds: one integer per cube, so a cube's draw does not depend on its batch."""
        return self.posterior(H, b, y, sigma).draw(seeds)


class MixturePosterior:
    """The posterior of a batch of readings: w [B, K], log_evidence [B], mean(), sd_map(), draw(seeds)."""

    def __init__(self, mix, tab, b, y):
        self.mix, self.tab = mix, tab
        r = y.to(mix.A) - torch.as_tensor(np.asarray(b)).to(mix.A)[None, :, None, None]; c = torch.einsum('or,bohw->brhw', tab['U'], r)
        rest = ((r - torch.einsum('or,brhw->bohw', tab['U'], c)) ** 2).sum((1, 2, 3)) if tab['O'] > c.shape[1] else 0.0
        self.z = z = mix.dct(c); B, n = z.shape[:2]; quad = torch.zeros(B, mix.K).to(z)
        for b in range(mix.nb):                                                          # |chol^-1 v|^2: at 60 dB an explicit inverse would lose digits
            v = z[:, :, mix.edges[b]:mix.edges[b + 1]].transpose(0, 1).reshape(n, -1)[None].expand(mix.K, -1, -1)      # [K, r, B x coefficients]
            u = torch.linalg.solve_triangular(tab['chol'][:, b], v - tab['h'][:, :, None] if b == 0 else v, upper=False)
            quad += (u ** 2).sum(1).reshape(mix.K, B, -1).sum(2).T
        rest = rest[:, None] / tab['s2'] if torch.is_tensor(rest) else 0.0
        joint = mix.log_pi - 0.5 * (quad + rest + tab['logdet'] + tab['O'] * mix.H * mix.W * LOG2PI)
        self.log_evidence = torch.logsumexp(joint, 1); self.w = torch.softmax(joint, 1)

    def _mean(self, w, z):
        """Coefficients [n, L, HW] of sum_k w_k m_k: m_k is affine in the reading, so the weighted gain does it without holding K estimates."""
        t, m = self.tab, self.mix
        x = m.per_bin((w @ t['G'].flatten(1)).reshape(len(w), m.nb, m.L, -1), z); x[:, :, 0] += w @ t['off']
        return x

    def _lift(self, x):
        return torch.einsum('cl,blhw->bchw', self.mix.A, self.mix.idct(x))

    def _one(self, k):
        return torch.nn.functional.one_hot(k, self.mix.K).to(self.w)

    def mean(self):
        return self._lift(self._mean(self.w, self.z))

    def sd_map(self):
        m = self.mix; d = []
        for k in torch.arange(m.K, device=self.w.device).split(CHUNK):
            d.append(((m.A @ m.root(self.tab, k)) ** 2).sum(3))                          # [n, nb, 64]: the diagonal of A P_kb A^T
        var = torch.einsum('bpq,nbc->ncpq', m.phi2, torch.einsum('nk,kbc->nbc', self.w, torch.cat(d)))
        x = self._mean(self.w, self.z); i, k = (self.w > W_MIN).nonzero(as_tuple=True)
        for a, c in zip(i.split(CHUNK), k.split(CHUNK)):
            var.index_add_(0, a, self.w[a, c][:, None, None, None] * self._lift(self._mean(self._one(c), self.z[a]) - x[a]) ** 2)
        return torch.sqrt(var)

    def draw(self, seeds):
        m, dev = self.mix, self.w.device
        if len(seeds) != len(self.w):
            raise ValueError(f'{len(seeds)} seeds for {len(self.w)} cubes')
        gens = [torch.Generator(device=dev).manual_seed(int(s)) for s in seeds]
        k = torch.stack([torch.multinomial(w, 1, generator=g)[0] for w, g in zip(self.w, gens)])
        e = torch.stack([torch.randn((m.L, m.H * m.W), generator=g, device=dev, dtype=torch.float64) for g in gens])
        return self._lift(self._mean(self._one(k), self.z) + m.per_bin(m.root(self.tab, k), e))


# --------------------------------------------------------------------------------------------- the fit
def cube_moments(x):
    """The sufficient statistics of one cube x [H, W, L] (trainer scale): the coefficient of bin 0 [L] and, per bin b >= 1, the sum over its coefficients
    of their outer products [nb - 1, L (L + 1) / 2] (upper triangle)."""
    H, W, L = x.shape; bins = radial_bins(H, W).ravel(); order = np.argsort(bins, kind='stable'); edges = np.cumsum(np.bincount(bins)); iu = np.triu_indices(L)
    z = dctn(np.asarray(x, np.float64), axes=(0, 1), norm='ortho').reshape(-1, L)[order]
    return z[0], np.stack([(v.T @ v)[iu] for v in (z[a:b] for a, b in zip(edges[:-1], edges[1:]))])


def _full(v, L):
    i, j = torch.triu_indices(L, L, device=v.device); M = torch.empty(*v.shape[:-1], L, L).to(v)
    M[..., i, j] = v; M[..., j, i] = v
    return M


class MixtureFit:
    """Hard EM. dc [N, L] and S [N, nb - 1, L (L + 1) / 2]: cube_moments of the N cubes of size [H, W]; on `device` in float64.

    Both steps climb one objective, so its trace never falls and the EM ends:

        J = sum_n max_k [log pi_k + E_e log N(x_n + e; m_k, C_k + FLOOR^2 I)] + sum_k [prior(m_k, C_k) - prior(pooled field)],   e ~ N(0, FLOOR^2 I)

    The floor keeps directions far below any reading's noise (HSI-Drive's 31 bands are made from 25) from deciding where a cube goes. prior: SHRINK
    pseudo-cubes of the pooled field in the mean and in the bins >= 1, SHRINK0 in the covariance of bin 0 (for that bin a normal-inverse-Wishart prior).
    The M step is then the weighted moment of a component's cubes and the pseudo-cubes; with K = 1 it is the pooled field itself (spatial_mmse.fit_moments).
    An empty component is dropped."""

    def __init__(self, dc, S, size, device, shrink=SHRINK, shrink0=SHRINK0, floor=FLOOR):
        t = lambda a: torch.as_tensor(a).to(device=device, dtype=torch.float64)
        self.dc, self.S, self.size, self.shrink, self.shrink0, self.floor = t(dc), t(S).flatten(1), tuple(size), shrink, shrink0, floor
        self.N, self.L = self.dc.shape; self.count = t(np.bincount(radial_bins(*size).ravel())); self.nb = len(self.count)
        self.m0 = self.dc.mean(0); d = self.dc - self.m0
        self.S0 = self.S.mean(0); self.C0 = self._cov(self.S0[None], (d.T @ d / self.N)[None])[0]       # the pooled field; S0 is a sum over each bin

    def _cov(self, tot, C0):
        """[K, nb, L, L] from the sums over the bins >= 1 [K, (nb - 1) L (L + 1) / 2] and the covariance of bin 0."""
        return torch.cat([C0[:, None], _full(tot.reshape(len(tot), self.nb - 1, -1), self.L) / self.count[1:, None, None]], 1)

    def m_step(self, lab):
        """(pi [K], m [K, L], C [K, nb, L, L]) of the cubes with labels lab [N]; m is the mean of the coefficient of bin 0."""
        lab = torch.unique(lab, return_inverse=True)[1]; n = torch.bincount(lab).double(); K = len(n); a, a0 = self.shrink, self.shrink0
        add = lambda v: torch.zeros(K, *v.shape[1:]).to(v).index_add_(0, lab, v)
        m = (add(self.dc) + a * self.m0) / (n + a)[:, None]; d, q = self.dc - m[lab], m - self.m0
        C0 = (add(d[:, :, None] * d[:, None]) + a0 * self.C0[0] + a * q[:, :, None] * q[:, None]) / (n + a0)[:, None, None]
        return n / self.N, m, self._cov((add(self.S) + a * self.S0) / (n + a)[:, None], C0)

    def _factors(self, C):
        """Inverse and log determinant [K, nb] of C + floor^2 I; the floor bounds the condition number."""
        chol = torch.linalg.cholesky(C + self.floor ** 2 * torch.eye(self.L).to(C))
        return torch.cholesky_inverse(chol), 2.0 * torch.log(torch.diagonal(chol, dim1=2, dim2=3)).sum(2)

    def log_density(self, pi, m, C):
        """[N, K]: log pi_k + E_e log N(cube + e; m_k, C_k + floor^2 I) over all coefficients."""
        i, j = torch.triu_indices(self.L, self.L, device=C.device); inv, logdet = self._factors(C)
        quad = self.S @ (inv[:, 1:, i, j] * torch.where(i == j, 1.0, 2.0)).flatten(1).T
        for k in range(len(m)):
            d = self.dc - m[k]; quad[:, k] += ((d @ inv[k, 0]) * d).sum(1)
        own = (logdet + self.floor ** 2 * torch.diagonal(inv, dim1=2, dim2=3).sum(2)) @ self.count
        return torch.log(pi) - 0.5 * (quad + own + self.count.sum() * self.L * LOG2PI)

    def log_prior(self, m, C):
        """[K]: prior(m_k, C_k) - prior(pooled field), at most 0."""
        w = self.shrink * self.count; w = torch.cat([w.new_tensor([self.shrink0]), w[1:]])       # pseudo-coefficients per bin
        ref, q = self.C0 + self.floor ** 2 * torch.eye(self.L).to(C), m - self.m0
        inv, logdet = self._factors(C); at_pool = (self._factors(self.C0[None])[1][0] + self.L) @ w
        return -0.5 * ((logdet + (inv * ref).sum((2, 3))) @ w + self.shrink * torch.einsum('ki,kij,kj->k', q, inv[:, 0], q) - at_pool)

    def features(self):
        """[N, f] standardised: log energy per group of bins and of 8 bands, and the cube mean at every 8th band."""
        i, j = torch.triu_indices(self.L, self.L, device=self.S.device); en = self.S.reshape(self.N, self.nb - 1, -1)[:, :, i == j]; f = []
        for lo, hi in RADIAL_GROUPS:
            if lo < self.nb:
                f += [torch.log(en[:, lo - 1:hi - 1, c:c + 8].sum((1, 2)) + 1e-6) for c in range(0, self.L, 8)]
        f = torch.cat([torch.stack(f, 1), self.dc[:, ::8]], 1)
        return (f - f.mean(0)) / f.std(0)

    def k_means(self, K, seed, n_iter=20):
        """Labels [N] from random training cubes as centres; a centre that loses all its cubes is put on another random cube."""
        if K > self.N:
            raise ValueError(f'{K} components for {self.N} cubes')
        g = np.random.default_rng(seed); f = self.features()
        pick = lambda k: f[torch.as_tensor(g.choice(self.N, k, replace=False)).to(f.device)]; cen = pick(K)
        for _ in range(n_iter):
            lab = torch.cdist(f, cen).argmin(1); n = torch.bincount(lab, minlength=K)
            cen = torch.zeros_like(cen).index_add_(0, lab, f) / n.clamp(min=1)[:, None]; cen[n == 0] = pick(int((n == 0).sum()))
        return torch.cdist(f, cen).argmin(1)

    def _run(self, K, seed, max_iter):
        lab = self.k_means(K, seed) if K > 1 else torch.zeros(self.N, dtype=torch.long, device=self.dc.device); J = []
        for _ in range(max_iter):
            pi, m, C = self.m_step(lab); ld = self.log_density(pi, m, C)
            lab = torch.unique(lab, return_inverse=True)[1]                              # the columns of ld are the non-empty components
            new = ld.argmax(1); J.append(float(ld.max(1).values.sum() + self.log_prior(m, C).sum())); moved = int((new != lab).sum()); lab = new
            if moved == 0:
                break
        return lab, np.array(J), moved

    def fit(self, K, seed=0, restarts=3, max_iter=300):
        """The prior dict of the mixture with the largest J over the k-means seeds seed, seed + 1, ...; n_cubes, the trace of J, the number of cubes that
        moved in the last step (0: converged) and every restart's J are kept with it."""
        runs = [self._run(K, s, max_iter) for s in (range(seed, seed + restarts) if K > 1 else [seed])]; best = int(np.argmax([r[1][-1] for r in runs]))
        lab, J, moved = runs[best]; pi, m, C = self.m_step(lab); H, W = self.size
        return dict(kind=np.array(KIND), pi=pi.cpu().numpy(), mu=m.cpu().numpy() / np.sqrt(H * W), C_bins=C.cpu().numpy(), bins=radial_bins(H, W),
                    n_cubes=torch.bincount(torch.unique(lab, return_inverse=True)[1]).cpu().numpy(), K_asked=K, seed=seed, seed_kept=seed + best,
                    n_fit_files=self.N, em_J=J, em_moved_last=moved, em_J_restarts=np.array([r[1][-1] for r in runs]),
                    shrink=self.shrink, shrink0=self.shrink0, floor=self.floor)
