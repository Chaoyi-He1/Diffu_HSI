"""Wiener-centred diffusion prior (B_W; spec 2026-12-22 wiener-centred-diffusion): model, training loss and guided sampler.

The stationary Gaussian field of data_loader/spatial_mmse.py ("W": a mean spectrum and one covariance S_b per spatial-frequency bin)
has a closed-form denoiser at every noise level. The network learns only what that denoiser misses:

    x_t = sqrt(ab) x + sqrt(1 - ab) eps,   s^2 = (1 - ab) / ab,
    c(x_t) = mu + S (S + s^2)^-1 (x_t / sqrt(ab) - mu)          the Gaussian denoiser, per frequency
    E(s)   = s^2 S (S + s^2)^-1                                 its error covariance, per frequency
    D(x_t) = c(x_t) + e(s) * net([x_t, c, e], t)                e: the error's SD per band, averaged over the frequencies

so the L2 loss on (x - c) / e is the mean squared error in units of W's own (1.0 = W), and an untrained network (zero output) is
the Gaussian field itself. The sampler draws x_0 | x_t, y from N(D(x_t), rho E(s)) conditioned exactly on y = H x + b + noise at every step; with
an untrained network its draws are draws of W's posterior. rho (level x bin) is the trained denoiser's error energy over E's.
Cubes are [B, 64, H, W] on the trainer scale; the linear algebra is float64.
"""
import os

import numpy as np
import torch

from data_loader.linear_estimate import expand_matrix
from data_loader.random_sensor import SYMMETRIES
from data_loader.spatial_mmse import check_spatial
from data_loader.warmstart_paths import file_sha256
from model.posterior_draw import dct_matrix

UNCOND = {'sensor': None}


def _v(a, x):
    return a.view(-1, *([1] * (x.dim() - 1)))


def turn(x, k, back=False):
    """The cubes x [B, C, H, H] flipped along H, along W and transposed where k [B, 3] (bool) says so; back: the inverse."""
    ops = [(0, lambda a: a.flip(2)), (1, lambda a: a.flip(3)), (2, lambda a: a.transpose(2, 3))]
    for i, f in ops[::-1] if back else ops:
        x = torch.where(_v(k[:, i], x), f(x), x)
    return x


def _finish(trainer, model, c, D, x_t, t):
    """D with the frequency bin 0 of model.cube_mean, then its correction to the Gaussian denoiser c scaled by model.alpha [T, nb, r] (calibrate)."""
    cm, alpha, f = getattr(model, 'cube_mean', None), getattr(model, 'alpha', None), trainer.field
    D = D if cm is None else cm.replace(trainer, D, x_t, t)
    return D if alpha is None else c + f.idct(f.spectral(f.dct(D - c), alpha[t]))


class WienerField:
    """The Gaussian field of a spatial prior on the 64-band trainer scale. sigma arguments s are per cube, [B]."""

    def __init__(self, prior, device):
        check_spatial(prior)
        f = dict(device=device, dtype=torch.float64)
        A = torch.as_tensor(expand_matrix()).to(**f)
        self.mu = (A @ torch.as_tensor(np.asarray(prior['mu'], np.float64)).to(**f))[None, :, None, None]
        S = A @ torch.as_tensor(np.asarray(prior['C_bins'], np.float64)).to(**f) @ A.T
        w, V = torch.linalg.eigh(0.5 * (S + S.transpose(1, 2)))                          # S_b = V diag(w) V^T, ascending
        r = int((w > 1e-12 * w.amax(1, keepdim=True)).sum(1).max())                      # rank: 31 of the 64 bands, 25 for HSI-Drive
        self.V, self.w = V[:, :, -r:], w[:, -r:].clamp(min=0.0)                          # [nb, C, r], [nb, r]
        bins = np.asarray(prior['bins']).astype(int)
        self.idx = torch.as_tensor(bins.reshape(-1)).to(device)                          # [HW]
        self.count = torch.bincount(self.idx).double()
        self.H, self.W, self.C, self.nb = *bins.shape, S.shape[1], len(S)
        self.Dh, self.Dw = (torch.as_tensor(dct_matrix(n)).to(**f) for n in bins.shape)
        lam, U = torch.linalg.eigh(torch.einsum('n,nij,nj,nkj->ik', self.count / self.count.sum(), self.V, self.w, self.V))
        K = int((lam > 1e-8 * lam[-1]).sum()); self.lam, self.U = lam.flip(0)[:K], U.flip(1)[:, :K]      # the principal directions of the pixel covariance: [K], [C, K]
        self.V2 = self.V ** 2

    def align(self, V, U):
        """Take the signs of the eigenvectors from V [nb, C, r] and U [C, K], another device's result for the same prior."""
        def signs(a, ref, live):
            o = (a * ref.to(a)).sum(-2)
            if a.shape != ref.shape or float(o.abs()[live].min()) < 0.99:
                raise ValueError('these are not the eigenvectors of this prior')
            return a * torch.where(o < 0, -1.0, 1.0).unsqueeze(-2)
        self.V, self.U = signs(self.V, V, self.w > 1e-8 * self.w.max()), signs(self.U, U, self.lam > 0)
        return self

    def dct(self, x):
        """[B, c, H, W] -> [B, c, HW]"""
        return torch.einsum('kp,bcpq,lq->bckl', self.Dh, x.double(), self.Dw).reshape(x.shape[0], x.shape[1], -1)

    def idct(self, c):
        return torch.einsum('kp,bckl,lq->bcpq', self.Dh, c.reshape(c.shape[0], c.shape[1], self.H, self.W), self.Dw)

    def spectral(self, z, g):
        """Apply V diag(g) V^T per bin to the coefficients z [B, C, HW]; g [B, nb, r], or [1, nb, r] for the whole batch."""
        V = self.V[self.idx]                                                             # [HW, C, r]
        u = torch.einsum('kdc,bdk->bck', V, z) * g[:, self.idx].transpose(1, 2)
        return torch.einsum('kcd,bdk->bck', V, u)

    def error_eig(self, s):
        """Eigenvalues [B, nb, r] of E(s) in the basis V."""
        s2 = s.double()[:, None, None] ** 2
        return s2 * self.w[None] / (self.w[None] + s2)

    def denoise(self, x_over, s):
        """E[x | x + s eps] under the field; x_over = x_t / sqrt(ab)."""
        g = self.w[None] / (self.w[None] + s.double()[:, None, None] ** 2)
        return self.mu + self.idct(self.spectral(self.dct(x_over - self.mu), g))

    def error_sd(self, s):
        """[B, C]: the SD of the Gaussian denoiser's error per band, averaged (as a variance) over the frequencies."""
        var = torch.einsum('bck,nbk->nbc', self.V2, self.error_eig(s))                    # [B, nb, C]: diag of E per bin
        return torch.sqrt(torch.einsum('b,nbc->nc', self.count, var) / self.count.sum())


def basis_file(prior):
    return os.path.splitext(prior)[0] + '_basis.npz'


def load_field(prior, device, first=False):
    """The WienerField of a prior file with fixed signs of its eigenvectors. The networks' inputs and outputs are coordinates along these vectors, and the sign that eigh returns
    differs between CPU and GPU: with the wrong ones a trained network loses its gain without an error. <prior>_basis.npz holds the vectors that the networks were trained
    with; first=True (a training) writes it if there is none."""
    path, sha = basis_file(prior), file_sha256(prior)
    with np.load(prior, allow_pickle=False) as z:
        field = WienerField({k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}, device)
    if first and not os.path.exists(path):
        tmp = f'{path}.{os.getpid()}.npz'; np.savez(tmp, V=field.V.cpu().numpy(), U=field.U.cpu().numpy(), prior_sha256=sha); os.replace(tmp, path)
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path}: the signs of the eigenvectors that networks for this prior are trained with')
    with np.load(path, allow_pickle=False) as z:
        if str(z['prior_sha256']) != sha:
            raise ValueError(f'{path} belongs to another prior than {prior}')
        return field.align(torch.as_tensor(z['V']), torch.as_tensor(z['U']))


class WienerDiffusionTrainer:
    """Training interface of DiffusionTrainer (get_loss) for --mode uncond_w. The noise level is log-uniform in s over the VP schedule (step 0
    itself is never drawn: kept as the first pilot was trained); while training, every cube is turned at random by one of the images' symmetries (the field is radially symmetric, so its denoiser commutes
    with that): 'square', all 8, or 'mirror', left-right only."""

    prediction_type, loss_type = 'x0', 'l2'

    def __init__(self, field, device, alpha_bars, augment=True, symmetry='square'):
        if symmetry not in SYMMETRIES:
            raise ValueError(f'unknown symmetry {symmetry!r}')
        self.field, self.device, self.augment, self.symmetry = field, device, augment, symmetry
        self.alpha_bars = alpha_bars.double().to(device)
        self.n_timesteps = len(alpha_bars)
        self.s = torch.sqrt((1.0 - self.alpha_bars) / self.alpha_bars)
        self.last_nfe = 0

    def draw_t(self, n):
        ls = torch.log(self.s)
        u = ls[0] + (ls[-1] - ls[0]) * torch.rand(n, device=self.device, dtype=torch.float64)
        return (torch.searchsorted(ls, u)).clamp(max=self.n_timesteps - 1)

    def centre(self, x_t, t):
        """(c, e) for x_t [B, C, H, W] at the integer steps t: float32, e [B, C, 1, 1] expanded to x_t's shape."""
        ab, s = self.alpha_bars[t], self.s[t]
        c = self.field.denoise(x_t.double() / _v(torch.sqrt(ab), x_t), s)
        return c.float(), self.field.error_sd(s).float()[:, :, None, None].expand_as(x_t)

    def denoise(self, model, x_t, t):
        """D(x_t), float64."""
        c, e = self.centre(x_t, t)
        r = model(x_t.float(), dict(sensor=None, x0_hat=c, s_post=e), t)
        return _finish(self, model, c.double(), c.double() + e.double() * r.double(), x_t, t)

    def allowed(self, k):
        """Random bits k [..., 3] -> the turns of this symmetry."""
        return k.bool() if self.symmetry == 'square' else k.bool() & torch.tensor([False, True, False], device=k.device)

    def get_loss(self, model, x_0, cond=None, t=None, *, loss_in_fp32=True):
        x = x_0.float().to(self.device)
        if self.augment and getattr(model, 'training', False):
            x = turn(x, self.allowed(torch.randint(0, 2, (len(x), 3), device=x.device)))
        t = self.draw_t(x.shape[0]) if t is None else t
        ab = self.alpha_bars[t]
        x_t = (_v(torch.sqrt(ab), x) * x.double() + _v(torch.sqrt(1.0 - ab), x) * torch.randn_like(x).double()).float()
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            c, e = self.centre(x_t, t)
        r = model(x_t, dict(sensor=None, x0_hat=c, s_post=e), t).float()
        per = ((r - (x - c) / e) ** 2).mean((1, 2, 3))
        return per.mean(), dict(loss=per.mean().detach(), per_sample=per.detach(), t=t)


class SpectralWienerTrainer(WienerDiffusionTrainer):
    """--mode uncond_w3 (spec 2026-12-22, ruling 2): the same Gaussian denoiser c and the same network, with the network's inputs and output in the K principal
    spectral directions u_k of the field's pixel covariance, each scaled to its own size:

        inputs  U^T (x_t / sqrt(ab) - c) / d_k,   U^T (c - mu) / sqrt(lambda_k),   log(e_k / sqrt(lambda_k)) / 3
        D(x_t) = c + U diag(e_k) net

    lambda_k, e_k^2 and d_k^2 are the variances along u_k of the field, of c's error and of the removed noise, averaged over the frequencies. The loss is
    |x - D|^2 over its expectation for the field's own denoiser (1.0 = W). Levels: LOW_SHARE of the draws log-uniform on s below S_SPLIT (50 % of the range), the
    rest log-uniform above. The cube mean, one coefficient in 4096, is left to model/cube_mean.py."""

    LOW_SHARE, S_SPLIT = 0.7, 1.0

    def __init__(self, field, device, alpha_bars, augment=True, symmetry='square'):
        super().__init__(field, device, alpha_bars, augment, symmetry)
        f = field; share = f.count / f.count.sum(); self.lam, self.U, self.K = f.lam, f.U, len(f.lam)
        P = torch.einsum('ck,ncj->nkj', self.U, f.V) ** 2 * share[:, None, None]           # weight of the bin's eigenvalue j in direction k
        s2 = (self.s ** 2)[:, None, None]; tot = f.w[None] + s2
        on_k = lambda g: torch.einsum('nkj,tnj->tk', P, g)
        self.e, self.d = torch.sqrt(on_k(s2 * f.w[None] / tot)), torch.sqrt(on_k(s2 ** 2 / tot))   # [T, K]
        self.omega = self.e ** 2 / (self.e ** 2).sum(1, keepdim=True)                      # each direction's share of c's error energy

    def draw_t(self, n):
        ls = torch.log(self.s); f = dict(device=self.device, dtype=torch.float64); cut = float(np.log(self.S_SPLIT))
        lo = torch.rand(n, **f) < self.LOW_SHARE; r = torch.rand(n, **f)
        u = torch.where(lo, ls[0] + (cut - ls[0]) * r, cut + (ls[-1] - cut) * r)
        i = torch.searchsorted(ls, u).clamp(1, self.n_timesteps - 1)
        return torch.where(u - ls[i - 1] < ls[i] - u, i - 1, i)                            # the nearest step: step 0 is drawn too

    def coords(self, v):
        return torch.einsum('ck,bchw->bkhw', self.U, v)

    def inputs(self, x_t, t):
        """(c float64, the three network inputs float32, zero-padded from K to C channels)."""
        ab, s = self.alpha_bars[t], self.s[t]; x_over = x_t.double() / _v(torch.sqrt(ab), x_t)
        c = self.field.denoise(x_over, s); sl = torch.sqrt(self.lam)
        q = self.coords(x_over - c) / self.d[t][:, :, None, None]
        m = self.coords(c - self.field.mu) / sl[None, :, None, None]
        l = (torch.log(self.e[t] / sl) / 3.0)[:, :, None, None].expand_as(q)
        pad = lambda a: torch.nn.functional.pad(a.float(), (0, 0, 0, 0, 0, self.field.C - self.K))
        return c, pad(q), pad(m), pad(l)

    def _net(self, model, a, b, l, t):
        return model(a, dict(sensor=None, x0_hat=b, s_post=l), t)[:, :self.K]

    def denoise(self, model, x_t, t):
        c, a, b, l = self.inputs(x_t, t)
        return _finish(self, model, c, c + torch.einsum('ck,bkhw->bchw', self.U, self.e[t][:, :, None, None] * self._net(model, a, b, l, t).double()), x_t, t)

    def get_loss(self, model, x_0, cond=None, t=None, *, loss_in_fp32=True):
        x = x_0.float().to(self.device)
        if self.augment and getattr(model, 'training', False):
            x = turn(x, self.allowed(torch.randint(0, 2, (len(x), 3), device=x.device)))
        t = self.draw_t(x.shape[0]) if t is None else t
        ab = self.alpha_bars[t]
        x_t = _v(torch.sqrt(ab), x) * x.double() + _v(torch.sqrt(1.0 - ab), x) * torch.randn_like(x).double()
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            c, a, b, l = self.inputs(x_t, t)
            target = (self.coords(x.double() - c) / self.e[t][:, :, None, None]).float()
        r = self._net(model, a, b, l, t).float()
        per = (self.omega[t].float() * ((r - target) ** 2).mean((2, 3))).sum(1)
        return per.mean(), dict(loss=per.mean().detach(), per_sample=per.detach(), t=t)


W_TRAINERS = dict(uncond_w=WienerDiffusionTrainer, uncond_w3=SpectralWienerTrainer)


# ----------------------------------------------------------------------------- guided sampling
class FieldMeasurement:
    """y = (H x + b + sigma n) on the measured entries (mask [B, O, H, W] of 0 / 1, None = every state of every pixel)."""

    def __init__(self, H, b, y, sigma, mask=None):
        f = dict(device=y.device, dtype=torch.float64)
        self.H, self.sigma2 = torch.as_tensor(np.asarray(H)).to(**f), float(sigma) ** 2
        self.mask = None if mask is None or bool((mask == 1).all()) else mask.to(**f)
        self.y = y.double() - torch.as_tensor(np.asarray(b)).to(**f)[None, :, None, None]

    def m(self, v):
        return v if self.mask is None else v * self.mask

    def take(self, i):
        """The measurement of the cubes i (indices, repeats allowed)."""
        o = object.__new__(FieldMeasurement); o.H, o.sigma2, o.y = self.H, self.sigma2, self.y[i]
        o.mask = None if self.mask is None else self.mask[i]
        return o

    def resid(self, x):
        return self.m(self.y - torch.einsum('oc,bchw->bohw', self.H, x))


def condition(field, meas, x0, g, tol=1e-5, max_iter=20000, noise=None):
    """The mean of N(x0, P) given the measurement, P = V diag(g) V^T per frequency (g [B or 1, nb, r]); noise: standard normal, added to the reading
    in units of its SD (with x0 perturbed by the prior's covariance the result is a draw from the conditional). Every state of every pixel measured: one
    small system per frequency bin. Otherwise conjugate gradients on (M H P H^T M + sigma^2) a = r, preconditioned by the fully measured
    system scaled to the measured share."""
    H, s2, r = meas.H, meas.sigma2, meas.resid(x0)
    if noise is not None:
        r = r + meas.m(noise) * s2 ** 0.5
    O, V = H.shape[0], field.V
    P = torch.einsum('bij,nbj,bkj->nbik', V, g, V)                                       # [B, nb, C, C]
    PHt = P @ H.T                                                                        # [B, nb, C, O]
    eye = torch.eye(O, device=H.device, dtype=H.dtype)
    per_bin = lambda M, z: torch.einsum('bkij,bjk->bik', M[:, field.idx], z)             # M [B, nb, i, j], z [B, j, HW]
    if meas.mask is None:
        G = torch.linalg.solve(H @ PHt + s2 * eye, PHt.transpose(2, 3)).transpose(2, 3)
        return x0 + field.idct(per_bin(G, field.dct(r)))
    HPH = H @ PHt
    share = float(meas.mask.mean())
    Minv = torch.linalg.inv(share * HPH + s2 * eye)
    op = lambda a: meas.m(field.idct(per_bin(HPH, field.dct(a)))) + s2 * a
    pre = lambda a: meas.m(field.idct(per_bin(Minv, field.dct(a))))
    dot = lambda a, b: (a * b).sum((1, 2, 3), keepdim=True)
    a, z = torch.zeros_like(r), pre(r)
    p, rz, stop = z, dot(r, z), tol ** 2 * dot(r, r)
    for _ in range(max_iter):
        if bool((dot(r, r) <= stop).all()):
            break
        q = op(p); step = rz / dot(p, q).clamp(min=1e-300)
        a = a + step * p; r = r - step * q
        z = pre(r); new = dot(r, z); p = z + new / rz.clamp(min=1e-300) * p; rz = new
    else:
        raise RuntimeError(f'CG did not converge in {max_iter} iterations')
    return x0 + field.idct(per_bin(PHt, field.dct(a)))


def step_grid(trainer, n_steps):
    """n_steps integer times from T - 1 to 0, even in log s (duplicates at the low end are dropped)."""
    ls = torch.log(trainer.s)
    t = torch.searchsorted(ls, torch.linspace(float(ls[-1]), float(ls[0]), n_steps, device=ls.device, dtype=ls.dtype)).clamp(max=len(ls) - 1)
    return sorted(set(t.tolist()) | {0, len(ls) - 1}, reverse=True)


def _noise(shape, gens, device):
    return torch.stack([torch.randn(shape[1:], generator=g, device=device, dtype=torch.float64) for g in gens])


@torch.no_grad()
def sample(model, trainer, meas, seeds, n_steps, rho=None, clamp=(-1.0, 1.0), **cg):
    """One posterior draw per cube; seeds: one integer per cube (a cube's draw does not depend on its batch). At every step the network sees x_t in a random turn (one of
    trainer.symmetry) and its output is turned back: the prior is symmetric even where the network is not. Then x_0 is drawn
    from N(D(x_t), rho E) given the measurement (perturb the prior mean and the reading, then condition once) and x_prev from the exact
    q(x_prev | x_t, x_0); the last x_0 is returned. Conditioning is exact for the field itself, so with an untrained network the draws have
    W's posterior mean and covariance at any number of steps. rho: None or the [T, nb] ratio of the trained denoiser's error energy to
    the Gaussian one's (calibrate). The noise does not depend on the network: draws of two networks with the same seeds are coupled."""
    f = trainer.field; shape = (len(seeds), f.C, f.H, f.W)
    gens = [torch.Generator(device=trainer.device).manual_seed(int(k)) for k in seeds]
    ts = step_grid(trainer, n_steps)
    trainer.last_nfe = len(ts)
    turns = trainer.allowed(torch.stack([torch.randint(0, 2, (len(ts), 3), generator=g, device=trainer.device) for g in gens]))
    x = _noise(shape, gens, trainer.device)                                                # s(T - 1) is above the field's largest SD
    for i, step in enumerate(ts):
        t = torch.full((shape[0],), step, device=trainer.device, dtype=torch.long)
        g = f.error_eig(trainer.s[t[:1]])                                                  # [1, nb, r]: one level for the batch
        if rho is not None:
            g = g * rho[step].to(g)[None, :, None]
        x0 = turn(trainer.denoise(model, turn(x, turns[:, i]), t), turns[:, i], back=True) + f.idct(f.spectral(f.dct(_noise(shape, gens, trainer.device)), torch.sqrt(g)))
        x0 = condition(f, meas, x0, g, noise=_noise(meas.y.shape, gens, trainer.device), **cg)
        if i + 1 == len(ts):
            return x0 if clamp is None else x0.clamp(*clamp)
        ab, prev = trainer.alpha_bars[step], trainer.alpha_bars[ts[i + 1]]; al = ab / prev
        x = (torch.sqrt(prev) * (1 - al) * x0 + torch.sqrt(al) * (1 - prev) * x) / (1 - ab) \
            + torch.sqrt((1 - al) * (1 - prev) / (1 - ab)) * _noise(shape, gens, trainer.device)


def zero_net(x_t, cond, t):
    """The untrained network: the Gaussian field alone."""
    return torch.zeros_like(x_t)


def wiener(field, meas, **cg):
    """W: the posterior mean of the field."""
    n = len(meas.y)
    return condition(field, meas, field.mu.expand(n, -1, field.H, field.W), field.w[None].expand(n, -1, -1), **cg)


def amp(net, cube_mean=None, alpha=None):
    """The network under bf16 autocast, as it was trained (5 times faster than float32 on the GPU, output within 1 %). cube_mean: a model.cube_mean.CubeMean that
    supplies the frequency bin 0 of the denoiser; alpha: the factors of calibrate."""
    def run(x_t, cond, t):
        with torch.autocast(x_t.device.type, dtype=torch.bfloat16):
            r = net(x_t, cond, t)
        return r.float()
    run.net, run.cube_mean, run.alpha = net, cube_mean, alpha
    return run


def draw_seed(k, cube):
    return 1_000_003 * int(k) + 7919 * int(cube)


def posterior(model, trainer, meas, K, n_steps, rho=None, first=0, cubes=None, batch=64, clamp=(-1.0, 1.0), **cg):
    """(point estimate [B, C, H, W], raw draws [K, B, C, H, W] float32). Point estimate: W + mean over the K seeds of (draw with the network - draw with
    the zero network from the same noise). The second draw has mean W exactly, so this has the expectation of the plain mean of the draws and far less
    noise. cubes: the cubes' indices in their dataset (they only enter the seeds; default 0, 1, ...). The draws of all cubes are packed into batches of `batch`."""
    n = len(meas.y); cubes = range(n) if cubes is None else [int(c) for c in cubes]; W = wiener(trainer.field, meas, **cg); jobs = [(k, i) for k in range(K) for i in range(n)]; acc = torch.zeros_like(W); out = [None] * len(jobs)
    for a in range(0, len(jobs), batch):
        job = jobs[a:a + batch]; i = torch.tensor([j[1] for j in job], device=W.device); seeds = [draw_seed(first + k, cubes[c]) for k, c in job]
        m = meas.take(i); d = sample(model, trainer, m, seeds, n_steps, rho, None, **cg)
        acc.index_add_(0, i, (d - sample(zero_net, trainer, m, seeds, n_steps, None, None, **cg)) / K)
        out[a:a + batch] = list((d if clamp is None else d.clamp(*clamp)).float())
    est = W + acc
    return (est if clamp is None else est.clamp(*clamp)), torch.stack(out).reshape(K, *W.shape)


class Factors:
    """Least-squares factors alpha of a correction d to a Gaussian estimate, towards the truth's own deviation y from it, along every eigen-direction of every frequency bin."""

    def __init__(self, field):
        self.field = field; z = lambda: torch.zeros(field.nb, field.w.shape[1], device=field.mu.device, dtype=torch.float64)
        self.dy, self.dd, self.yy, self.n = z(), z(), z(), 0

    def add(self, d, y, weight=None):
        """weight [B]: the sums become weighted sums over the cubes, and error() the weighted mean."""
        f = self.field; u, v = (torch.einsum('kdc,bdk->bck', f.V[f.idx], f.dct(e)) for e in (d, y)); self.n += len(d) if weight is None else float(weight.sum())
        for s, q in ((self.dy, u * v), (self.dd, u * u), (self.yy, v * v)):
            s.index_add_(0, f.idx, (q if weight is None else q * weight[:, None, None]).sum(0).T)

    def alpha(self, top=1.5):
        return (self.dy / self.dd.clamp(min=1e-300)).clamp(0.0, top)

    def error(self, alpha):
        """[nb]: what is left of y per bin after alpha d is taken away, per cube."""
        return (self.yy - 2.0 * alpha * self.dy + alpha ** 2 * self.dd).sum(1) / self.n


@torch.no_grad()
def calibrate(model, trainer, batches, levels, weighted=False):
    """(alpha [T, nb, r], rho [T, nb]) of a denoiser on held-out clean cubes, measured at the steps `levels`, interpolated in log s and constant outside them. No sensor is
    involved. alpha: the factors of its correction D - c to the Gaussian denoiser c. Far from the training scenes a network says too much: at high noise and in weak
    directions the best factor is 0.1 to 0.5. rho: the error energy of the corrected denoiser per frequency bin over the field's own prediction trace(E_b).
    weighted (the pooled field of several datasets, spec 2026-12-23): every cube counts by 1 / its own error energy |x - c|^2 at the level, so that no dataset outweighs the others."""
    f, acc = trainer.field, [Factors(trainer.field) for _ in levels]
    for j, x in enumerate(batches):
        x = x.double().to(trainer.device)
        for i, step in enumerate(levels):
            g = torch.Generator(device='cpu').manual_seed(1000 * j + i)
            eps = torch.randn(x.shape, generator=g, dtype=torch.float64).to(x.device)
            t = torch.full((len(x),), step, device=x.device, dtype=torch.long); ab = trainer.alpha_bars[step]
            x_t = torch.sqrt(ab) * x + torch.sqrt(1.0 - ab) * eps; c = f.denoise(x_t / torch.sqrt(ab), trainer.s[t])
            acc[i].add(trainer.denoise(model, x_t, t) - c, x - c, 1.0 / ((x - c) ** 2).sum((1, 2, 3)) if weighted else None)
    lv = torch.as_tensor(levels, device=trainer.device); al = torch.stack([a.alpha() for a in acc])
    rho = torch.stack([a.error(b) for a, b in zip(acc, al)]) / (f.count[None] * f.error_eig(trainer.s[lv]).sum(2)).clamp(min=1e-300)
    return tuple(_between(trainer, lv, v) for v in (al, rho))


def _between(trainer, steps, v):
    """The values v [len(steps), ...] at every step of the schedule: linear in log s, constant outside."""
    ls = torch.log(trainer.s); o = torch.argsort(steps); a, v = ls[steps[o]].contiguous(), v[o]; i = torch.searchsorted(a, ls).clamp(1, len(a) - 1)
    w = ((ls - a[i - 1]) / (a[i] - a[i - 1])).clamp(0.0, 1.0).view(-1, *[1] * (v.dim() - 1))
    return (1.0 - w) * v[i - 1] + w * v[i]
