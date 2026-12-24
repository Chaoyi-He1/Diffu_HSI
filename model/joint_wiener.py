"""The training loss of a joint diffusion prior B_S / B_P (Phase 6, spec 2026-12-23 one-model-three-datasets, section 3): one network, every cube in the world of its dataset."""
import torch

from model.wiener_diffusion import SpectralWienerTrainer, _v, load_field, turn


class JointSpectralTrainer:
    """get_loss of SpectralWienerTrainer for a batch of several datasets. trainers: one SpectralWienerTrainer per part, in the order of cond['dom'], the part index of every
    cube. A cube is turned by its part's rule, and its field, principal directions and sizes make the network's inputs, the target and the weights; the network is called once.
    The random numbers (turns, levels, noise) are drawn for the whole batch in the single trainer's order, so a batch of one dataset has exactly the loss and the gradient
    that dataset's own trainer gives it."""

    prediction_type, loss_type = 'x0', 'l2'

    def __init__(self, trainers):
        first = trainers[0]
        if any(not torch.equal(tr.alpha_bars, first.alpha_bars) or tr.augment != first.augment for tr in trainers):
            raise ValueError('the parts must share the noise schedule and the use of turns')
        self.trainers, self.device, self.alpha_bars, self.n_timesteps, self.last_nfe = list(trainers), first.device, first.alpha_bars, first.n_timesteps, 0

    def get_loss(self, model, x_0, cond, t=None, *, loss_in_fp32=True):
        x, first = x_0.float().to(self.device), self.trainers[0]
        part = [(tr, i) for j, tr in enumerate(self.trainers) for i in [(cond['dom'] == j).nonzero()[:, 0]] if len(i)]
        if sum(len(i) for _, i in part) != len(x):
            raise ValueError(f"cond['dom'] {cond['dom'].tolist()} does not name one of {len(self.trainers)} parts for each of {len(x)} cubes")
        back = torch.argsort(torch.cat([i for _, i in part])); whole = lambda v: torch.cat(v)[back]      # the pieces of the parts, in the order of the batch
        if first.augment and getattr(model, 'training', False):
            k = torch.randint(0, 2, (len(x), 3), device=x.device); x = turn(x, whole([tr.allowed(k[i]) for tr, i in part]))
        t = first.draw_t(x.shape[0]) if t is None else t
        ab = self.alpha_bars[t]
        x_t = _v(torch.sqrt(ab), x) * x.double() + _v(torch.sqrt(1.0 - ab), x) * torch.randn_like(x).double()
        with torch.no_grad(), torch.autocast(self.device.type, enabled=False):
            c, *inputs = zip(*(tr.inputs(x_t[i], t[i]) for tr, i in part)); a, b, l = map(whole, inputs)
            target = [(tr.coords(x[i].double() - q) / tr.e[t[i]][:, :, None, None]).float() for (tr, i), q in zip(part, c)]
        r = model(a, dict(sensor=None, x0_hat=b, s_post=l), t).float()
        per = whole([(tr.omega[t[i]].float() * ((r[i][:, :tr.K] - g) ** 2).mean((2, 3))).sum(1) for (tr, i), g in zip(part, target)])
        return per.mean(), dict(loss=per.mean().detach(), per_sample=per.detach(), t=t)


def joint_trainer(parts, device, alpha_bars):
    """The trainer of the parts of a joint json; parts with the same prior share its field."""
    fields = {f: load_field(f, device) for f in dict.fromkeys(p['prior'] for p in parts)}
    return JointSpectralTrainer([SpectralWienerTrainer(fields[p['prior']], device, alpha_bars, symmetry=p['symmetry']) for p in parts])
