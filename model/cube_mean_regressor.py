"""The cube-mean part of the regressors D_W, D_WA and D_WR (spec 2026-12-22 wiener-centred-diffusion, ruling 5): the opponent of
model/cube_mean.py.

B_W has small networks of its own for a cube's mean spectrum (frequency bin 0 of the DCT); without the same help a regressor could lose for that reason
alone. Here small networks regress the cube mean from W's estimate of the low coefficients (i, j < context), on the regressor's own sensors. Sequential
readings only: every pixel is read in every state, the DCT keeps white noise white, and each coefficient has its own reading z = H c + sigma eps (the
constants b and mu enter the coefficient (0, 0) alone and are subtracted), so training needs no images.

For a coefficient in a bin with S = V diag(w) V^T, c in the eigen-directions V: let M = V^T H^T H V and diag(w)^1/2 M diag(w)^1/2 = Q diag(lam) Q^T.
The reading matters only through t = Q^T diag(w)^1/2 V^T H^T z:

    t = Q^T diag(w)^1/2 M c + sigma sqrt(lam) eps,    a = Q t / (lam + sigma^2)         W's estimate over the prior SD
    P = diag(w)^1/2 Q diag(p) Q^T diag(w)^1/2,        p = sigma^2 / (lam + sigma^2)     W's error covariance
    c_0 = diag(w)^1/2 (a_0 + Q diag(p)^1/2 Q^T net(a of all low coefficients, log sqrt(diag(P_0) / w)))

The networks' output is in units of the symmetric root of the posterior covariance, not of the posterior SD of every direction: P is far from diagonal
in V, and the root has no sign or order to choose, so it is a smooth function of the sensor. The last layer starts at zero: untrained = W. The loss is
|c_0 - its estimate|^2 over trace(P_0), W's expected error energy: every noise level and sensor counts the same.

Only 22 flower classes (36 recording runs) are behind the 9,000 patches. Trained on them alone the networks learn the scenes by heart and lose to W
on left-out classes. Two things prevent it: a share FAR of the training items is drawn from W's own Gaussian field, for which W is exact, so W is left
alone where a reading does not look like the training scenes; and dropout (DROP) after every hidden layer. Both were chosen by leaving training classes
out. The minimiser of the loss is the conditional mean under that mixture of patches and field.
"""
import math
from collections import namedtuple

import torch

from model.cube_mean import DROP, FAR, CubeMean, check_datasets  # noqa: F401

Sensors = namedtuple('Sensors', 'T lam Q')       # per sensor and low bin: t's gain [m, l, r, r], lam [m, l, r], Q [m, l, r, r]


def draw_sigma(config, n, gen, device):
    """n noise SDs of the training family (sensor config; the rule of HFDSensorSim.draw_setting)."""
    u, q = torch.rand((2, n), device=device, dtype=torch.float64, generator=gen); f = config['family']
    snr = torch.where(q < f['p_floor'], torch.full_like(u, float(config['snr_floor_db'])), f['snr_low_db'] + (f['snr_high_db'] - f['snr_low_db']) * u)
    return torch.sqrt(config['P_y'] / 10.0 ** (snr / 10.0))


class CubeMeanRegressor(CubeMean):
    """The coordinates (coefficients, turned) and the size of the networks are CubeMean's."""

    def __init__(self, field, context=4, width=512, n_nets=4, drop=DROP, symmetry='square'):
        super().__init__(field, context, width, 0, drop, symmetry)
        self.bins, self.at = torch.unique(self.b, return_inverse=True)                   # the low bins (0 first), each coefficient's place in them
        self.V, self.sw = field.V[self.bins], torch.sqrt(field.w[self.bins])             # [l, C, r], [l, r]
        n, r = self.w.shape
        self.nets = [self._net(n * r + r, r).to(field.mu.device).eval() for _ in range(n_nets)]

    # ------------------------------------------------------------------------- W on the low coefficients
    def sensors(self, operators, block=256):
        """The matrices of the guidance operators H [O, 64] (O may differ), stacked."""
        out = []
        for a in range(0, len(operators), block):
            G = torch.stack([H.T @ H for H in (torch.as_tensor(H).to(self.V) for H in operators[a:a + block])])
            SM = torch.einsum('lr,lcr,mcd,lds->mlrs', self.sw, self.V, G, self.V)        # diag(w)^1/2 M
            B = SM * self.sw[None, :, None, :]; lam, Q = torch.linalg.eigh(0.5 * (B + B.transpose(2, 3)))
            out.append((Q.transpose(2, 3) @ SM, lam.clamp(min=0.0), Q))
        return Sensors(*(torch.cat(q) for q in zip(*out)))

    def simulate(self, S, i, c, sigma, eps):
        """t [B, n, r] of a reading of the coefficients c [B, n, r] by the sensors i [B] at the noise SDs sigma [B]; eps standard normal like c."""
        return torch.einsum('bnks,bns->bnk', S.T[i][:, self.at], c) + sigma[:, None, None] * torch.sqrt(S.lam[i][:, self.at]) * eps

    def wiener(self, S, i, t, sigma):
        """(a [B, n, r], p [B, r], Q_0 [B, r, r]): W's estimate over the prior SD, and its error covariance in bin 0."""
        s2 = sigma[:, None] ** 2
        a = torch.einsum('bnrk,bnk->bnr', S.Q[i][:, self.at], t / (S.lam[i][:, self.at] + s2[:, None]))
        return a, s2 / (S.lam[i, 0] + s2), S.Q[i, 0]

    def correction(self, net, a, p, Q):
        """What a network adds to W's estimate of bin 0, [B, r]."""
        var = torch.einsum('brk,bk->br', Q ** 2, p)
        v = net(torch.cat([a.flatten(1), torch.log(var.clamp(min=1e-12)) / 6.0], 1).float()).double()
        return self.sw[0] * torch.einsum('brk,bk,bsk,bs->br', Q, torch.sqrt(p), Q, v)

    # ------------------------------------------------------------------------- training
    def losses(self, net, S, i, c, sigma, eps):
        """(loss, loss of W) for the clean coefficients c."""
        a, p, Q = self.wiener(S, i, self.simulate(S, i, c, sigma, eps), sigma)
        e = c[:, 0] - self.sw[0] * a[:, 0]
        trace = torch.einsum('r,brk,bk->b', self.w[0], Q ** 2, p)
        return (((e - self.correction(net, a, p, Q)) ** 2).sum(1) / trace).mean(), ((e ** 2).sum(1) / trace).mean()

    def fit(self, c, monitor, operators, monitor_operators, config, seed, steps=8000, batch=1024, lr=1e-3, every=250, far=FAR, log=print,
            turns=None):
        """Train every network on the coefficients c [N, n, r]: random turns, every item with its own sensor (one of `operators`), noise level and noise;
        a share `far` of the items are draws of the field. The step with the lowest loss on `monitor` (16 fixed readings per cube by `monitor_operators`, no
        field draws) is kept. Returns the kept losses over W's. Several datasets (c a list with `turns`, monitor a list): as in CubeMean.fit."""
        check_datasets(c, turns)
        dev = self.w.device; S, Sm = self.sensors(operators), self.sensors(monitor_operators); out, sd = [], torch.sqrt(self.w)
        n = lambda x, g: torch.randn(x.shape, device=dev, dtype=torch.float64, generator=g)
        pick = lambda m, k, g: torch.randint(0, m, (k,), device=dev, generator=g)
        gv = torch.Generator(device=dev).manual_seed(0); several = isinstance(monitor, (list, tuple)); fixed = []
        for m in monitor if several else [monitor]:
            mc = m.repeat(16, 1, 1); fixed.append((pick(len(Sm.T), len(mc), gv), mc, draw_sigma(config, len(mc), gv, dev), n(mc, gv)))
        for k, net in enumerate(self.nets):
            g = torch.Generator(device=dev).manual_seed(1000 * int(seed) + k); torch.manual_seed(1000 * int(seed) + k)
            net.load_state_dict(self._net(net[0].in_features, net[-1].out_features).state_dict())
            opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            best = (float('inf'), None, 0, None)
            for j in range(steps + 1):
                if j % every == 0:
                    net.eval()
                    with torch.no_grad():
                        ratio = [float(a / b) for a, b in (self.losses(net, Sm, *m) for m in fixed)]
                    net.train()
                    if sum(ratio) / len(ratio) < best[0]:
                        best = (sum(ratio) / len(ratio), {q: v.detach().clone() for q, v in net.state_dict().items()}, j, ratio)
                x = self.items(c, turns, batch, j, g)
                x = torch.where(torch.rand((batch, 1, 1), device=dev, generator=g) < far, sd * n(x, g), x)
                loss, _ = self.losses(net, S, pick(len(S.T), batch, g), x, draw_sigma(config, batch, g, dev), n(x, g))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            net.load_state_dict(best[1]); net.eval(); out.append(best[3] if several else best[0])
            log(f"cube-mean regressor {k}: monitoring loss {best[0]:.3f} of W's at step {best[2]}")
        return out

    # ------------------------------------------------------------------------- use
    @torch.no_grad()
    def replace(self, xhat, meas):
        """xhat [B, 64, H, W] with its frequency bin 0 (the mean of every band) taken from the networks; meas: a sequential WD.FieldMeasurement of any
        sensor. Not clamped: a caller that clamps its estimates to [-1, 1] does it afterwards."""
        if meas.mask is not None:
            raise ValueError('the cube-mean regressor reads sequential measurements only (every pixel in every state)')
        f, B = self.field, len(xhat); S = self.sensors([meas.H]); i = torch.zeros(B, dtype=torch.long, device=meas.y.device)
        z = f.dct(meas.y - torch.einsum('oc,bchw->bohw', meas.H, f.mu))[:, :, self.lin]          # [B, O, n]
        t = torch.einsum('nrk,nr,ncr,oc,bon->bnk', S.Q[0][self.at], self.sw[self.at], self.V[self.at], meas.H, z)
        a, p, Q = self.wiener(S, i, t, meas.y.new_full((B,), math.sqrt(meas.sigma2)))
        c = self.sw[0] * a[:, 0] + sum(self.correction(net, a, p, Q) for net in self.nets) / len(self.nets)
        mean = f.mu[0, :, 0, 0] + torch.einsum('cr,br->bc', self.V[0], c) / (f.H * f.W) ** 0.5       # the basis function of bin 0 is 1 / sqrt(HW)
        return (xhat + (mean - xhat.double().mean((2, 3)))[:, :, None, None]).to(xhat.dtype)
