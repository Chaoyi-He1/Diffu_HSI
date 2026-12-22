"""The cube-mean networks of B_W (model/cube_mean.py)."""
import numpy as np
import pytest
import torch

from data_loader import spatial_mmse as SM
from model import wiener_diffusion as WD
from model.cube_mean import CubeMean
from model.diffusion_trainer import DiffusionTrainer

N, L = 8, 31
CPU = torch.device('cpu')


@pytest.fixture(scope='module')
def world():
    bins = SM.radial_bins(N, N); nb = bins.max() + 1
    smooth = np.exp(-0.5 * ((np.arange(L)[:, None] - np.arange(L)[None]) / 6.0) ** 2)
    C = np.stack([(0.3 / (1 + b)) ** 2 * smooth + 1e-6 * np.eye(L) for b in range(nb)]); C[0] *= 20
    f = WD.WienerField(dict(kind=np.array(SM.KIND), mu=np.linspace(-0.4, 0.1, L), C_bins=C, bins=bins), CPU)
    return f, WD.WienerDiffusionTrainer(f, CPU, DiffusionTrainer(device=CPU, n_timesteps=1000).alpha_bars)


def cubes(f, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return f.mu + f.idct(f.spectral(torch.randn((n, 64, N * N), generator=g, dtype=torch.float64), torch.sqrt(f.w)[None].expand(n, -1, -1)))


@pytest.mark.parametrize('context', [1, 3])
def test_untrained_networks_are_the_field(world, context):
    f, tr = world; m = CubeMean(f, context, 16, 2); x = cubes(f, 4); t = torch.tensor([0, 100, 500, 999])
    ab = tr.alpha_bars[t][:, None, None, None]; x_t = torch.sqrt(ab) * x + torch.sqrt(1 - ab) * torch.randn_like(x)
    D = tr.denoise(WD.zero_net, x_t, t)
    torch.testing.assert_close(m.replace(tr, D + 0.3, x_t, t), D, atol=1e-7, rtol=0)      # only the mean of D is replaced


def test_turned_coefficients_are_those_of_turned_cubes(world):
    f, _ = world; m = CubeMean(f, 3, 8, 1); x = cubes(f, 1); c = m.coefficients(x)
    want = [m.coefficients(op(x)) for op in (lambda a: a, lambda a: a.flip(2), lambda a: a.flip(3), lambda a: a.flip(2).flip(3))]
    want += [m.coefficients(a.transpose(2, 3)) for a in (x, x.flip(2), x.flip(3), x.flip(2).flip(3))]
    got = m.turned(c.expand(200, -1, -1), torch.Generator().manual_seed(0)); hit = set()
    for g in got:
        d = [float((g - w[0]).abs().max()) for w in want]; hit.add(int(np.argmin(d)))
        assert min(d) < 1e-6
    assert hit == set(range(8))


def test_mirror_turns_along_the_rows_only(world):
    f, _ = world; m = CubeMean(f, 3, 8, 1, symmetry='mirror'); x = cubes(f, 1); a, b = m.coefficients(x), m.coefficients(x.flip(3))
    got = m.turned(a.expand(200, -1, -1), torch.Generator().manual_seed(0)); near = lambda w: (got - w).abs().amax((1, 2)) < 1e-6
    assert bool((near(a) | near(b)).all()) and 60 < int(near(b).sum()) < 140 and m.state()['symmetry'] == CubeMean.load(f, m.state()).symmetry == 'mirror'


def test_it_learns_a_two_cluster_mean(world):
    """Cube means from two narrow clusters: the exact conditional mean is known and the trained network comes close to it."""
    f, tr = world; torch.manual_seed(0); m = CubeMean(f, 1, 64, 1, drop=0); r = m.w.shape[1]; sd = torch.sqrt(m.w[0])
    on = torch.arange(r) >= r - 6
    a, tau = torch.where(on, 0.99 * sd, 0 * sd), torch.where(on, 0.14 * sd, sd)       # the mixture's variance along every direction is w
    draw = lambda n: ((torch.randint(0, 2, (n, 1)).double() * 2 - 1) * a + tau * torch.randn((n, r), dtype=torch.float64))[:, None]
    kept = m.fit(draw(4000), draw(200), (0.3 * float(sd[-6]), 3 * float(sd[-1])), seed=1, steps=1500, batch=512, far=0, log=lambda s: None)
    c = draw(4000); s = torch.full((4000,), 1.0 * float(sd[-1]), dtype=torch.float64); eps = torch.randn_like(c); z = c[:, 0] + s[:, None] * eps[:, 0]
    v = tau ** 2 + s[:, None] ** 2; ll = torch.stack([-0.5 * ((z - q * a) ** 2 / v).sum(1) for q in (-1, 1)], 1); p = torch.softmax(ll, 1)
    exact = sum(p[:, [i]] * (q * a + tau ** 2 / v * (z - q * a)) for i, q in enumerate((-1, 1)))
    g, e = m._split(z, s); net = g + e * m._forward(m.nets[0], z[:, None], s).detach(); err = lambda b: float(((b - c[:, 0])[:, on] ** 2).mean())
    assert kept[0] < 0.99 and err(exact) < 0.7 * err(g) and err(net) < err(exact) + 0.2 * (err(g) - err(exact))


def test_state_round_trip(world):
    f, tr = world; torch.manual_seed(1); m = CubeMean(f, 2, 16, 2)
    for n in m.nets:
        torch.nn.init.normal_(n[-1].weight, std=0.1)
    q = CubeMean.load(f, m.state()); x = cubes(f, 2); t = torch.tensor([50, 700]); D = torch.zeros_like(x)
    torch.testing.assert_close(q.replace(tr, D, x, t), m.replace(tr, D, x, t))


def test_field_draws_keep_the_network_at_the_field(world):
    """Four training cubes, learned by heart without field draws; with field draws alone (far = 1) nothing is learned from them."""
    f, tr = world; c = CubeMean(f, 1, 8, 1).coefficients(3 * cubes(f, 4)); big = CubeMean(f, 1, 8, 1).coefficients(cubes(f, 500, seed=9)); size = {}
    for far in (0.0, 1.0):
        m = CubeMean(f, 1, 64, 1); m.fit(c, c, (0.05, 3.0), seed=1, steps=400, batch=256, far=far, log=lambda s: None)
        s = torch.full((500,), 0.5, dtype=torch.float64); size[far] = float(m._forward(m.nets[0], big + 0.5 * torch.randn(big.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(3)), s).detach().pow(2).mean())
    assert size[1.0] < 0.02 and size[0.0] > 5 * size[1.0]


def test_dropout_is_off_in_use_and_files_without_it_still_load(world):
    f, tr = world; x = cubes(f, 2); t = torch.tensor([50, 700]); D = torch.zeros_like(x); out = {}
    for drop in (0.0, 0.2):
        m = CubeMean(f, 2, 16, 2, drop=drop); torch.manual_seed(1)
        for n in m.nets:
            torch.nn.init.normal_(n[-1].weight, std=0.1)
        st = m.state()
        if not drop:
            del st['drop']                                                               # as in the first files
        q = CubeMean.load(f, st); out[drop] = q; torch.testing.assert_close(q.replace(tr, D, x, t), m.replace(tr, D, x, t), rtol=0, atol=0)
        assert not any(n.training for n in m.nets + q.nets)
    assert len(out[0.2].nets[0]) == len(out[0.0].nets[0]) + 3
