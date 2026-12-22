"""Wiener-centred diffusion prior (B_W; spec 2026-12-22 wiener-centred-diffusion): model, training loss and guided sampler.

The stationary Gaussian field of data_loader/spatial_mmse.py ("W": a mean spectrum and one covariance S_b per spatial-frequency bin)
has a closed-form denoiser at every noise level. The network learns only what that denoiser misses:

    x_t = sqrt(ab) x + sqrt(1 - ab) eps,   s^2 = (1 - ab) / ab,
    c(x_t) = mu + S (S + s^2)^-1 (x_t / sqrt(ab) - mu)          the Gaussian denoiser, per frequency
    E(s)   = s^2 S (S + s^2)^-1                                 its error covariance, per frequency
    D(x_t) = c(x_t) + e(s) * net([x_t, c, e], t)                e: the error's SD per band, averaged over the frequencies

so the L2 loss on (x - c) / e is the mean squared error in units of W's own (1.0 = W), and an untrained network (zero output) is
the Gaussian field itself. The sampler conditions x_0 | x_t ~ N(D(x_t), rho E(s)) exactly on y = H x + b + noise at every step; with an
untrained network its draws are draws of W's posterior. rho (level x bin) is the trained denoiser's error energy over E's.
Cubes are [B, 64, H, W] on the trainer scale; the linear algebra is float64.
"""
import numpy as np
import torch

from data_loader.linear_estimate import expand_matrix
from data_loader.spatial_mmse import check_spatial
from model.posterior_draw import dct_matrix

UNCOND = {'sensor': None}


def _v(a, x):
    return a.view(-1, *([1] * (x.dim() - 1)))


class WienerField:
    """The Gaussian field of a spatial prior on the 64-band trainer scale. sigma arguments s are per cube, [B]."""

    def __init__(self, prior, device):
        check_spatial(prior)
        f = dict(device=device, dtype=torch.float64)
        A = torch.as_tensor(expand_matrix()).to(**f)
        self.mu = (A @ torch.as_tensor(np.asarray(prior['mu'], np.float64)).to(**f))[None, :, None, None]
        S = A @ torch.as_tensor(np.asarray(prior['C_bins'], np.float64)).to(**f) @ A.T
        w, self.V = torch.linalg.eigh(0.5 * (S + S.transpose(1, 2)))                     # S_b = V diag(w) V^T
        self.w = w.clamp(min=0.0)                                                        # [nb, C]
        bins = np.asarray(prior['bins']).astype(int)
        self.idx = torch.as_tensor(bins.reshape(-1)).to(device)                          # [HW]
        self.count = torch.bincount(self.idx).double()
        self.H, self.W, self.C, self.nb = *bins.shape, S.shape[1], len(S)
        self.Dh, self.Dw = (torch.as_tensor(dct_matrix(n)).to(**f) for n in bins.shape)
        self.V2 = self.V ** 2

    def dct(self, x):
        """[B, c, H, W] -> [B, c, HW]"""
        return torch.einsum('kp,bcpq,lq->bckl', self.Dh, x.double(), self.Dw).reshape(x.shape[0], x.shape[1], -1)

    def idct(self, c):
        return torch.einsum('kp,bckl,lq->bcpq', self.Dh, c.reshape(c.shape[0], c.shape[1], self.H, self.W), self.Dw)

    def spectral(self, z, g):
        """Apply V diag(g) V^T per bin to the coefficients z [B, C, HW]; g [B, nb, C]."""
        V = self.V[self.idx]                                                             # [HW, C, C]
        u = torch.einsum('kdc,bdk->bck', V, z) * g[:, self.idx].transpose(1, 2)
        return torch.einsum('kcd,bdk->bck', V, u)

    def error_eig(self, s):
        """Eigenvalues [B, nb, C] of E(s) in the basis V."""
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


class WienerDiffusionTrainer:
    """Training interface of DiffusionTrainer (get_loss) for --mode uncond_w. The noise level is log-uniform in s over the VP schedule; while
    training, every cube is flipped / transposed at random (the field is radially symmetric, so its denoiser commutes with that)."""

    prediction_type, loss_type = 'x0', 'l2'

    def __init__(self, field, device, alpha_bars, augment=True):
        self.field, self.device, self.augment = field, device, augment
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
        return c.double() + e.double() * r.double()

    @staticmethod
    def dihedral(x):
        """An independent random flip / flip / transpose per cube of [B, C, H, W] with H = W."""
        k = torch.randint(0, 2, (3, x.shape[0]), device=x.device).bool()
        x = torch.where(_v(k[0], x), x.flip(2), x)
        x = torch.where(_v(k[1], x), x.flip(3), x)
        return torch.where(_v(k[2], x), x.transpose(2, 3), x)

    def get_loss(self, model, x_0, cond=None, t=None, *, loss_in_fp32=True):
        x = x_0.float().to(self.device)
        if self.augment and getattr(model, 'training', False):
            x = self.dihedral(x)
        t = self.draw_t(x.shape[0]) if t is None else t
        ab = self.alpha_bars[t]
        x_t = (_v(torch.sqrt(ab), x) * x.double() + _v(torch.sqrt(1.0 - ab), x) * torch.randn_like(x).double()).float()
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            c, e = self.centre(x_t, t)
        r = model(x_t, dict(sensor=None, x0_hat=c, s_post=e), t).float()
        per = ((r - (x - c) / e) ** 2).mean((1, 2, 3))
        return per.mean(), dict(loss=per.mean().detach(), per_sample=per.detach(), t=t)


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

    def resid(self, x):
        return self.m(self.y - torch.einsum('oc,bchw->bohw', self.H, x))


def condition(field, meas, x0, g, tol=1e-6, max_iter=500):
    """The mean of N(x0, P) given the measurement, P = V diag(g) V^T per frequency (g [B, nb, C]). Every state of every pixel measured: one
    small system per frequency bin. Otherwise conjugate gradients on (M H P H^T M + sigma^2) a = r, preconditioned by the fully measured
    system scaled to the measured share."""
    H, s2, r = meas.H, meas.sigma2, meas.resid(x0)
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


@torch.no_grad()
def sample(model, trainer, meas, shape, n_steps, seed, rho=None, clamp=(-1.0, 1.0)):
    """One posterior draw per cube: the deterministic (DDIM) path with E[x0 | x_t, y] in place of E[x0 | x_t]. rho: None or the
    [T, nb] ratio of the trained denoiser's error energy to the Gaussian one's."""
    f, gen = trainer.field, torch.Generator(device='cpu').manual_seed(int(seed))
    ts = step_grid(trainer, n_steps)
    trainer.last_nfe = len(ts)
    x = torch.randn(shape, generator=gen, dtype=torch.float64).to(trainer.device)          # s(T - 1) >> the field's SD
    for i, step in enumerate(ts):
        t = torch.full((shape[0],), step, device=trainer.device, dtype=torch.long)
        g = f.error_eig(trainer.s[t])
        if rho is not None:
            g = g * rho[step].to(g)[None, :, None]
        x0 = condition(f, meas, trainer.denoise(model, x, t), g)
        if i + 1 == len(ts):
            return x0 if clamp is None else x0.clamp(*clamp)
        ab, prev = trainer.alpha_bars[step], trainer.alpha_bars[ts[i + 1]]
        eps = (x - torch.sqrt(ab) * x0) / torch.sqrt(1.0 - ab)
        x = torch.sqrt(prev) * x0 + torch.sqrt(1.0 - prev) * eps


def draws(model, trainer, meas, shape, K, n_steps, rho=None, clamp=(-1.0, 1.0)):
    return torch.stack([sample(model, trainer, meas, shape, n_steps, k, rho, clamp) for k in range(K)])


@torch.no_grad()
def error_ratio(model, trainer, batches, levels):
    """rho [T, nb] measured on held-out cubes: at each step of `levels`, the trained denoiser's error energy per frequency bin over the
    field's own prediction trace(E_b); interpolated in log s between the levels, constant outside them."""
    f, num, n = trainer.field, torch.zeros(len(levels), trainer.field.nb, device=trainer.device, dtype=torch.float64), 0
    for j, x in enumerate(batches):
        x = x.double().to(trainer.device); n += len(x)
        for i, step in enumerate(levels):
            g = torch.Generator(device='cpu').manual_seed(1000 * j + i)
            eps = torch.randn(x.shape, generator=g, dtype=torch.float64).to(x.device)
            t = torch.full((len(x),), step, device=x.device, dtype=torch.long); ab = trainer.alpha_bars[step]
            e2 = f.dct(trainer.denoise(model, torch.sqrt(ab) * x + torch.sqrt(1.0 - ab) * eps, t) - x) ** 2
            num[i].index_add_(0, f.idx, e2.sum((0, 1)))
    lv = torch.as_tensor(levels, device=trainer.device)
    rho = num / (n * f.count[None] * f.error_eig(trainer.s[lv]).sum(2)).clamp(min=1e-300)
    ls, lx = torch.log(trainer.s).cpu().numpy(), torch.log(trainer.s[lv]).cpu().numpy()
    o = np.argsort(lx); r = rho.cpu().numpy()[o]
    return torch.as_tensor(np.stack([np.interp(ls, lx[o], r[:, b]) for b in range(f.nb)], 1))
