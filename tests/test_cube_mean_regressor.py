"""The cube-mean networks of the regressors (model/cube_mean_regressor.py): untrained they are W, the simulated coefficient readings are those of real
images, training finds a known conditional mean, and field draws alone teach nothing."""
import numpy as np
import pytest
import torch

from data_loader import spatial_mmse as SM
from data_loader.linear_estimate import expand_matrix
from data_loader.random_sensor import draw_sensor
from data_loader.sensor_forward import guidance_operator
from data_loader.sensor_model import load_sensor
from model import wiener_diffusion as WD
from model.cube_mean_regressor import CubeMeanRegressor, draw_sigma
from scripts.sensor import p5_networks as P5
from scripts.sensor import train_cube_mean_regressor as TR

N, L = 8, 31
CPU, F64 = torch.device('cpu'), torch.float64
CONFIG = dict(P_y=30.0, snr_floor_db=60.0, family=dict(snr_low_db=20.0, snr_high_db=50.0, p_floor=0.1, p_snapshot=0.5))
ONE_STATE = dict(P_y=100.0, snr_floor_db=25.0, family=dict(snr_low_db=5.0, snr_high_db=25.0, p_floor=0.1))      # noise SD 0.6 to 5.6
quiet = lambda s: None
close = lambda a, b, atol, rtol=0: torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


def operator(S, width, seed=0):
    """(H, b) of S smooth random states."""
    rng = np.random.default_rng(seed); at = np.sort(rng.uniform(2, 28, S))
    R = np.exp(-0.5 * ((np.arange(L)[:, None] - at[None]) / width) ** 2) * rng.uniform(0.5, 1.5, S)
    return guidance_operator(R, expand_matrix())


@pytest.fixture(scope='module')
def field():
    bins = SM.radial_bins(N, N); nb = bins.max() + 1
    smooth = np.exp(-0.5 * ((np.arange(L)[:, None] - np.arange(L)[None]) / 6.0) ** 2)
    C = np.stack([(0.3 / (1 + b)) ** 2 * smooth + 1e-6 * np.eye(L) for b in range(nb)]); C[0] *= 20
    return WD.WienerField(dict(kind=np.array(SM.KIND), mu=np.linspace(-0.4, 0.1, L), C_bins=C, bins=bins), CPU)


def cubes(f, n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return f.mu + f.idct(f.spectral(torch.randn((n, 64, N * N), generator=g, dtype=F64), torch.sqrt(f.w)[None].expand(n, -1, -1)))


def reading(x, op, sigma, seed=2):
    """sigma: the noise SD the measurement states; seed None: the noise itself is left out."""
    y = torch.einsum('oc,bchw->bohw', torch.as_tensor(op[0]), x) + torch.as_tensor(op[1])[None, :, None, None]
    if seed is not None:
        y = y + sigma * torch.randn(y.shape, generator=torch.Generator().manual_seed(seed), dtype=F64)
    return WD.FieldMeasurement(*op, y, sigma)


def woken(m, seed=1):
    """Random last layers: networks that do something."""
    torch.manual_seed(seed)
    for net in m.nets:
        torch.nn.init.normal_(net[-1].weight, std=0.1)
    return m


@pytest.mark.parametrize('S, sigma', [(30, 0.03), (5, 0.3)])
def test_untrained_it_is_W(field, S, sigma):
    m = CubeMeanRegressor(field, 3, 16, 2); x = cubes(field, 3); meas = reading(x, operator(S, 3.0), sigma); W = WD.wiener(field, meas)
    given = W + torch.randn_like(x); got = m.replace(given, meas); rest = lambda v: v - v.mean((2, 3), keepdim=True)
    close(got.mean((2, 3)), W.mean((2, 3)), 1e-9)                                        # bin 0 is W's
    close(rest(got), rest(given), 1e-12)                                                 # the other bins are the given estimate's
    low = m.replace(W.float(), meas)
    assert low.dtype == torch.float32 and float((low - W).abs().max()) < 1e-5


@pytest.mark.parametrize('S, sigma', [(30, 0.03), (5, 0.3)])
def test_simulated_readings_are_those_of_images(field, S, sigma):
    """Without noise the coefficients' W estimate and the networks' output equal those of the image; the noise of t and W's error covariance are the
    dense ones."""
    m = woken(CubeMeanRegressor(field, 3, 16, 2)); ops = [operator(12, 4.0, 1), operator(S, 3.0)]; H = torch.as_tensor(ops[1][0])
    x = cubes(field, 4); c = m.coefficients(x); meas = reading(x, ops[1], sigma, None)
    Z = m.sensors([o[0] for o in ops]); i = torch.ones(4, dtype=torch.long); s = torch.full((4,), sigma, dtype=F64)
    a, p, Q = m.wiener(Z, i, m.simulate(Z, i, c, s, torch.zeros_like(c)), s)
    close(a * torch.sqrt(m.w), m.coefficients(WD.wiener(field, meas)), 1e-8)
    add = sum(m.correction(net, a, p, Q) for net in m.nets).detach() / 2
    close(m.sw[0] * a[:, 0] + add, m.coefficients(m.replace(x, meas))[:, 0], 1e-8)
    assert float(add.abs().max()) > 1e-3                                                 # the networks did something
    for k in (0, 1, 4):                                                                  # a coefficient of the bins 0, 1 and 1 (sqrt 2)
        l = int(m.at[k]); B = Z.Q[1, l].T @ torch.diag(m.sw[l]) @ (H @ field.V[m.b[k]]).T
        close(B @ B.T, torch.diag(Z.lam[1, l]), 1e-8, 1e-8)                              # white noise of SD sigma gives t the variances lam sigma^2
    G, w = H @ field.V[0], torch.diag(field.w[0]); root = torch.diag(m.sw[0]) @ Q[0]
    P = w - w @ G.T @ torch.linalg.solve(G @ w @ G.T + sigma ** 2 * torch.eye(S, dtype=F64), G @ w)
    close(root @ torch.diag(p[0]) @ root.T, P, 1e-8)


def test_each_item_reads_its_own_sensor(field):
    m = CubeMeanRegressor(field, 2, 8, 1); ops = [operator(30, 3.0)[0], operator(7, 5.0, 3)[0]]; Z = m.sensors(ops, block=1)
    c = m.coefficients(cubes(field, 2)); s = torch.tensor([0.05, 0.2], dtype=F64); i = torch.tensor([1, 0]); run = lambda Z, i, c, s: \
        m.wiener(Z, i, m.simulate(Z, i, c, s, torch.zeros_like(c)), s)
    a, p, _ = run(Z, i, c, s)
    for j, k in enumerate((1, 0)):
        b, q, _ = run(m.sensors([ops[k]]), torch.zeros(1, dtype=torch.long), c[[j]], s[[j]])
        close(p[[j]], q, 1e-9, 1e-9); close(a[[j]], b, 1e-8)


def test_a_masked_reading_is_refused(field):
    m = CubeMeanRegressor(field, 2, 8, 1); x = cubes(field, 1); H, b = operator(6, 4.0); mask = torch.ones(1, 6, N, N); mask[0, :, 0, 0] = 0
    with pytest.raises(ValueError, match='sequential'):
        m.replace(x, WD.FieldMeasurement(H, b, reading(x, (H, b), 0.1).y, 0.1, mask))


def test_noise_levels_of_the_family():
    s = draw_sigma(CONFIG, 20000, torch.Generator().manual_seed(0), CPU); snr = 10 * torch.log10(30.0 / s ** 2); floor = (snr - 60).abs() < 1e-6
    assert abs(float(floor.double().mean()) - 0.1) < 0.01
    rest = snr[~floor]
    assert rest.min() >= 20 and rest.max() <= 50 and abs(float(rest.mean()) - 35) < 0.3


def two_clusters(m, n):
    """Cube means around one of two points; every direction keeps the field's variance. (coefficients, one centre (the other is its mirror), SD)."""
    sd = torch.sqrt(m.w[0]); on = torch.arange(len(sd)) >= len(sd) - 3; centre, tau = torch.where(on, 0.99 * sd, 0 * sd), torch.where(on, 0.141 * sd, sd)
    return ((torch.randint(0, 2, (n, 1)).double() * 2 - 1) * centre + tau * torch.randn((n, len(sd)), dtype=F64))[:, None], centre, tau


def test_it_learns_a_two_cluster_mean(field):
    """The exact conditional mean of a two-cluster prior is known; the trained network comes close to it on readings of a one-state sensor (signal SD
    3.5, noise SD 2)."""
    torch.manual_seed(0); m = CubeMeanRegressor(field, 1, 64, 1); H = operator(1, 3.0)[0]
    kept = m.fit(two_clusters(m, 4000)[0], two_clusters(m, 200)[0], [H], [H], ONE_STATE, seed=1, steps=1500, batch=512, far=0.1, log=quiet)
    c, centre, tau = two_clusters(m, 4000); s = torch.full((4000,), 2.0, dtype=F64); Z = m.sensors([H]); i = torch.zeros(4000, dtype=torch.long)
    t = m.simulate(Z, i, c, s, torch.randn_like(c)); a, p, Q = m.wiener(Z, i, t, s)
    W = m.sw[0] * a[:, 0]; net = W + m.correction(m.nets[0], a, p, Q).detach()
    F, D = Z.T[0, 0], torch.diag(tau ** 2); inv = torch.linalg.inv(F @ D @ F.T + 4.0 * torch.diag(Z.lam[0, 0]) + 1e-9 * torch.eye(len(tau))); ll, mean = [], []
    for q in (-1, 1):
        r = t[:, 0] - q * F @ centre; ll.append(-0.5 * torch.einsum('bi,ij,bj->b', r, inv, r)); mean.append(q * centre + r @ inv @ F @ D)
    w = torch.softmax(torch.stack(ll, 1), 1); exact = w[:, [0]] * mean[0] + w[:, [1]] * mean[1]
    err = lambda b: float(((b - c[:, 0]) ** 2).sum(1).mean())
    assert err(exact) < 0.6 * err(W) and err(net) < err(exact) + 0.2 * (err(W) - err(exact)) and kept[0] < 0.8


def test_field_draws_alone_teach_nothing(field):
    """far = 1: W is the conditional mean of the training items, whatever the patches are, so the correction stays small."""
    torch.manual_seed(0); m = CubeMeanRegressor(field, 1, 32, 1); H = operator(1, 3.0)[0]; c = two_clusters(m, 500)[0]
    m.fit(c, torch.sqrt(m.w) * torch.randn_like(c), [H], [H], ONE_STATE, seed=1, steps=400, batch=512, far=1.0, every=400, log=quiet)
    s = torch.full((500,), 2.0, dtype=F64); Z = m.sensors([H]); i = torch.zeros(500, dtype=torch.long)
    a, p, Q = m.wiener(Z, i, m.simulate(Z, i, c, s, torch.randn_like(c)), s)
    add = m.correction(m.nets[0], a, p, Q).detach()
    assert float((add ** 2).sum(1).mean()) < 0.03 * float(((c[:, 0] - m.sw[0] * a[:, 0]) ** 2).sum(1).mean())


def test_state_round_trip(field):
    m = woken(CubeMeanRegressor(field, 2, 16, 3)); q = CubeMeanRegressor.load(field, m.state()); x = cubes(field, 2); meas = reading(x, operator(9, 4.0), 0.1)
    assert len(q.nets) == 3 and q.context == 2 and not any(n.training for n in q.nets + m.nets)                                # no dropout in use
    close(q.replace(x, meas), m.replace(x, meas), 0)


def test_operators_follow_the_random_sensor_rule(fake_sensor_root):
    R1, R2 = (load_sensor(k, fake_sensor_root)['R'] for k in ('device1', 'ph5')); A = expand_matrix(); rng = np.random.default_rng(5)
    one, got = TR.operators('device1', 99, 0, fake_sensor_root), TR.operators('random', 60, 5, fake_sensor_root)
    assert len(one) == 1 and np.array_equal(one[0], guidance_operator(R1, A)[0]) and len(got) == 60
    for H in got:
        d = draw_sensor(R1, R2, rng); np.testing.assert_array_equal(H, one[0] if d is None else guidance_operator(d[0], A)[0])
    assert 15 < sum(np.array_equal(H, one[0]) for H in got) < 45


@pytest.fixture
def trainers(field, tmp_path, monkeypatch):
    """Both trainers on synthetic coefficients, their official files and the manifest in tmp_path; the arguments of the regressors' one and of B_W's."""
    down = torch.linalg.pinv(torch.as_tensor(expand_matrix())); C = (down @ torch.einsum('bij,bj,bkj->bik', field.V, field.w, field.V) @ down.T).numpy()
    prior = str(tmp_path / 'prior.npz')
    np.savez(prior, kind=np.array(SM.KIND), mu=(down @ field.mu[0, :, 0, 0]).numpy(), C_bins=0.5 * (C + C.transpose(0, 2, 1)),
             bins=field.idx.reshape(N, N).numpy())
    for where, name, value in ((TR.N, 'spatial', lambda dom: ('config', prior)), (TR, 'load_config', lambda p: CONFIG), (TR, 'training_sha', lambda c: 'sha'),
                               (TR, 'N_SENSORS', 20), (TR, 'N_MONITOR', 10), (TR.DEV, 'clean_files', lambda dom, root: [f'P{i:03d}/{i}_1.mat' for i in range(200)]),
                               (TR.T, 'train_files', lambda dom, root: ['a'] * 300), (P5, 'SENSOR_DIR', str(tmp_path / 'sensor')),
                               (TR.T, 'coefficients', lambda m, files, dev: m.coefficients(cubes(field, len(files), len(files)))),
                               (TR, 'RESULTS_ROOT', str(tmp_path)), (TR.T, 'RESULTS_ROOT', str(tmp_path))):
        monkeypatch.setattr(where, name, value)
    return dict(random=['--dom', 'F', '--sensors', 'random', '--seed', '3'], b_w=['--dom', 'F', '--seed', '3'])


def test_the_script_writes_once(field, trainers, fake_sensor_root, tmp_path):
    """main() on synthetic coefficients: the file holds a loadable regressor, and a second run refuses to overwrite it."""
    out = str(tmp_path / 'r.pt'); args = trainers['random'] + ['--steps', '20', '--nets', '2', '--out', out, '--data_root', fake_sensor_root]; TR.main(args)
    st = torch.load(out, weights_only=False)
    assert len(st['nets']) == 2 and st['sensors'] == 'random' and st['random_sensor']['n_sensors'] == 20 and len(st['monitoring_loss']) == 2
    x = cubes(field, 1); assert CubeMeanRegressor.load(field, st).replace(x, reading(x, operator(8, 4.0), 0.1)).shape == x.shape
    with pytest.raises(FileExistsError):
        TR.main(args)


def test_the_official_file_is_the_official_recipe(trainers, fake_sensor_root, tmp_path, monkeypatch):
    """Without --out no option may differ; the file states the whole recipe; a frozen dataset trains nothing."""
    root = ['--data_root', fake_sensor_root]
    for main, args, other in ((TR.main, trainers['random'], ('steps', 'context', 'nets', 'far')), (TR.T.main, trainers['b_w'], ('context', 'nets'))):
        for k in other:
            with pytest.raises(ValueError, match=rf"\['{k}'\]: the part of section 4"):
                main(args + root + [f'--{k}', '1'])
    assert not (tmp_path / 'cube_mean').exists(); monkeypatch.setitem(P5.RECIPE, 'steps', 20); monkeypatch.setitem(P5.RECIPE, 'nets', 2)
    TR.main(trainers['random'] + root); TR.T.main(trainers['b_w'] + root)
    for path in (TR.regressor_file('F', 'random', 3), TR.T.mean_file('F', 3)):
        st = torch.load(path, weights_only=False); assert path.startswith(str(tmp_path)) and dict(st, nets=len(st['nets']), n_train=9000).items() >= P5.RECIPE.items()
    (tmp_path / 'sensor').mkdir(); (tmp_path / 'sensor' / 'p5_networks_F.json').write_text('{}')
    for main, args in ((TR.main, trainers['random']), (TR.T.main, trainers['b_w'])):
        with pytest.raises(FileExistsError, match='frozen for dataset F'):
            main(args + root + ['--seed', '4', '--out', str(tmp_path / 'other.pt')])
