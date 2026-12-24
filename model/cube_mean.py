"""The cube-mean part of the Wiener-centred diffusion prior B_W (spec 2026-12-22 wiener-centred-diffusion, ruling 2).

A cube's mean spectrum is one DCT coefficient per band out of 4096, so the image network's loss does not teach it, yet it holds a fifth to a third of W's error. Here a small
fully connected network learns it: the same unconditional denoising problem restricted to frequency bin 0, in the eigen-directions of that bin, each scaled to its own size:

    z = V_0^T (coefficients of x - mu) + s eps,   D_0(z) = w / (w + s^2) z + e(s) * net(z / sqrt(w + s^2), log s),   e^2 = s^2 w / (w + s^2)

The loss is the mean over the live directions of ((z_clean - w / (w + s^2) z) / e - net)^2, 1.0 for the Gaussian field on field-distributed data. context > 1 also shows the network the
other noisy coefficients (i, j < context). Several networks (seeds) are averaged. No sensor is involved.

Only 22 flower classes (36 recording runs) are behind the 9,000 patches, and trained on them alone the networks learn those scenes by heart: on left-out classes they are worse than the field. So a share FAR of the
training items is drawn from the field itself, for which it is exact, and every hidden layer has dropout (DROP), as in the regressors' cube-mean part (model/cube_mean_regressor.py). The prior learned is that mixture.
"""
import torch
from torch import nn

from data_loader.random_sensor import SYMMETRIES
from model.wiener_diffusion import _v

FAR, DROP = 0.3, 0.2


def check_datasets(c, turns):
    """The training cubes of a fit: one tensor, or a list of them with as many symmetries."""
    if (turns is None) != torch.is_tensor(c) or (turns is not None and (len(turns) != len(c) or set(turns) - set(SYMMETRIES))):
        raise ValueError(f'training cubes of several datasets need a list of tensors and as many of the symmetries {SYMMETRIES}')


class CubeMean:
    def __init__(self, field, context=1, width=512, n_nets=4, drop=DROP, symmetry='square'):
        self.field, self.context, self.width, self.drop, self.symmetry = field, int(context), int(width), float(drop), symmetry
        self.low = [(i, j) for i in range(self.context) for j in range(self.context)]    # (0, 0) first
        dev = field.mu.device
        self.lin = torch.tensor([i * field.W + j for i, j in self.low], device=dev)
        self.b = field.idx[self.lin]
        self.w = field.w[self.b]                                                         # [n, r]
        self.live = self.w[0] > 1e-8 * self.w[0].max()
        self.sign = torch.tensor([[(-1.0) ** i, (-1.0) ** j] for i, j in self.low], device=dev)      # of a flip along H / W
        self.swap = torch.tensor([self.low.index((j, i)) for i, j in self.low], device=dev)
        n, r = self.w.shape
        self.nets = [self._net(n * r + 1, r).to(dev).eval() for _ in range(n_nets)]

    def _net(self, n_in, n_out):
        h, layers = self.width, []
        for a in (n_in, h, h):
            layers += [nn.Linear(a, h), nn.SiLU()] + ([nn.Dropout(self.drop)] if self.drop else [])
        m = nn.Sequential(*layers, nn.Linear(h, n_out))
        nn.init.zeros_(m[-1].weight); nn.init.zeros_(m[-1].bias)
        return m

    # ------------------------------------------------------------------------- coordinates
    def coefficients(self, x):
        """x [B, C, H, W] on the trainer scale -> [B, n, r] coefficients of x - mu in the eigen-directions of their bins."""
        z = self.field.dct(x - self.field.mu)[:, :, self.lin]
        return torch.einsum('ncr,bcn->bnr', self.field.V[self.b], z)

    def _forward(self, net, z, s):
        q = z / torch.sqrt(self.w[None] + s[:, None, None] ** 2)
        return net(torch.cat([q.flatten(1), torch.log(s)[:, None] / 3.0], 1).float()).double()

    def _split(self, z0, s):
        """(Gaussian estimate, error SD) of bin 0."""
        g = self.w[0] / (self.w[0] + s[:, None] ** 2)
        return g * z0, torch.sqrt(s[:, None] ** 2 * g)

    # ------------------------------------------------------------------------- training
    def turned(self, c, gen=None, square=None):
        """Coefficients of randomly turned cubes: 'square', flips along H and W and the transpose; 'mirror', the flip along W. square [B] (bool): each cube's own rule instead."""
        k = torch.randint(0, 2, (len(c), 3), device=c.device, generator=gen).bool()
        if square is not None:
            k[:, [0, 2]] &= square[:, None]
        elif self.symmetry == 'mirror':
            k[:, [0, 2]] = False
        f = torch.where(k[:, None, :2], self.sign[None], torch.ones_like(self.sign[None])).prod(2)
        c = c * f[:, :, None].to(c)
        return torch.where(k[:, 2, None, None], c[:, self.swap], c)

    def items(self, c, turns, n, step, gen):
        """n turned training cubes of one step. c: the coefficients [N, n, r] of one dataset, uniform draws. With `turns` (one part for several datasets, spec 2026-12-23, version P) c is a
        list with the coefficients of each dataset and turns their symmetries: every dataset gives the same number of cubes, to one cube per step and exactly over len(c) steps, turned by
        its own rule."""
        draw = lambda q, m: q[torch.randint(0, len(q), (m,), device=q.device, generator=gen)]
        if turns is None:
            return self.turned(draw(c, n), gen)
        dev = c[0].device; share = [(n + (step + d) % len(c)) // len(c) for d in range(len(c))]
        square = torch.tensor([t == 'square' for t in turns], device=dev).repeat_interleave(torch.tensor(share, device=dev))
        return self.turned(torch.cat([draw(q, m) for q, m in zip(c, share)]), gen, square)

    def losses(self, net, c, s, eps):
        """(loss, loss of the Gaussian field) for the clean coefficients c [B, n, r]."""
        z = c + s[:, None, None] * eps; g, e = self._split(z[:, 0], s)
        t = ((c[:, 0] - g) / e.clamp(min=1e-300))[:, self.live]
        return ((t - self._forward(net, z, s)[:, self.live]) ** 2).mean(), (t ** 2).mean()

    def fit(self, c, monitor, s_range, seed, steps=8000, batch=1024, lr=1e-3, every=250, far=FAR, log=print, turns=None):
        """Train every network on the coefficients c [N, n, r], a share `far` of the items being draws of the field; keep the step with the lowest loss on `monitor` (no field draws). Returns the kept losses over the
        field's. Several datasets (c a list with `turns`, see items; monitor a list): the kept step has the lowest mean of the datasets' (loss / the field's loss), and for every network the list of
        these ratios is returned."""
        check_datasets(c, turns)
        dev = self.w.device; sd = torch.sqrt(self.w); lo, hi = (float(torch.log(torch.as_tensor(v))) for v in s_range); out = []
        level = lambda n, g: torch.exp(lo + (hi - lo) * torch.rand(n, device=dev, dtype=torch.float64, generator=g))
        gv = torch.Generator(device=dev).manual_seed(0); several = isinstance(monitor, (list, tuple)); fixed = []
        for m in monitor if several else [monitor]:
            mc = m.repeat(16, 1, 1); fixed.append((mc, level(len(mc), gv), torch.randn(mc.shape, device=dev, dtype=torch.float64, generator=gv)))
        for k, net in enumerate(self.nets):
            g = torch.Generator(device=dev).manual_seed(1000 * int(seed) + k); torch.manual_seed(1000 * int(seed) + k)
            net.load_state_dict(self._net(net[0].in_features, net[-1].out_features).state_dict())
            opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); best = (float('inf'), None, 0, None)
            for i in range(steps + 1):
                if i % every == 0:
                    net.eval()
                    with torch.no_grad():
                        ratio = [float(a / b) for a, b in (self.losses(net, *m) for m in fixed)]
                    net.train()
                    if sum(ratio) / len(ratio) < best[0]:
                        best = (sum(ratio) / len(ratio), {q: v.detach().clone() for q, v in net.state_dict().items()}, i, ratio)
                x = self.items(c, turns, batch, i, g)
                if far:
                    x = torch.where(torch.rand((batch, 1, 1), device=dev, generator=g) < far, sd * torch.randn(x.shape, device=dev, dtype=torch.float64, generator=g), x)
                loss, _ = self.losses(net, x, level(batch, g), torch.randn(x.shape, device=dev, dtype=torch.float64, generator=g))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            net.load_state_dict(best[1]); net.eval(); out.append(best[3] if several else best[0]); log(f'cube-mean network {k}: monitoring loss {best[0]:.3f} of the Gaussian field at step {best[2]}')
        return out

    # ------------------------------------------------------------------------- use
    @torch.no_grad()
    def replace(self, trainer, D, x_t, t):
        """D(x_t) with its frequency bin 0 taken from the small networks."""
        s = trainer.s[t]; z = self.coefficients(x_t.double() / _v(torch.sqrt(trainer.alpha_bars[t]), x_t)); g, e = self._split(z[:, 0], s)
        c = g + e * self.live * sum(self._forward(net, z, s) for net in self.nets) / len(self.nets)
        d = torch.einsum('cr,br->bc', self.field.V[0], c) / (self.field.H * self.field.W) ** 0.5      # the bin-0 basis function is 1 / sqrt(HW)
        return D + (self.field.mu[0, :, 0, 0] + d - D.mean((2, 3)))[:, :, None, None]

    def state(self):
        return dict(context=self.context, width=self.width, drop=self.drop, symmetry=self.symmetry, nets=[{k: v.cpu() for k, v in n.state_dict().items()} for n in self.nets])

    @classmethod
    def load(cls, field, state):
        m = cls(field, state['context'], state['width'], len(state['nets']), state.get('drop', 0.0), state.get('symmetry', 'square'))       # the first files (names ending in 'plain') had none
        for n, sd in zip(m.nets, state['nets']):
            n.load_state_dict(sd); n.eval()
        return m
