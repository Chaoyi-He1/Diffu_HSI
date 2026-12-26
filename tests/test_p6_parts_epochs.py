"""Phase 6, part C: the default-off extensions of the cube-mean parts and factors, p6_parts.py, p6_select_epoch.py, p6_floor_pilot.py (spec 2026-12-23 one-model-three-datasets). Synthetic cubes and names."""
import glob
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data_loader import spatial_mmse as SM
from data_loader.sensor_config import default_training_fields, load_config, training_sha
from data_loader.warmstart_paths import file_sha256
from model import wiener_diffusion as WD
from model.cube_mean import CubeMean
from model.cube_mean_regressor import CubeMeanRegressor
from model.diffusion_trainer import DiffusionTrainer
from model.residual_wrapper import build_residual_model
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import make_spatial_prior as MS
from scripts.sensor import p6_domains as D6
from scripts.sensor import p6_floor_pilot as FP
from scripts.sensor import p6_parts as PP
from scripts.sensor import p6_select_epoch as PE

N, L, CPU, F64 = 8, 31, torch.device('cpu'), torch.float64
CONFIG = dict(P_y=30.0, snr_floor_db=60.0, family=dict(snr_low_db=20.0, snr_high_db=50.0, p_floor=0.1, p_snapshot=0.5))
quiet = lambda s: None


def spatial_prior(scale=1.0):
    bins = SM.radial_bins(N, N); smooth = np.exp(-0.5 * ((np.arange(L)[:, None] - np.arange(L)[None]) / 6.0) ** 2)
    C = np.stack([(0.3 * scale / (1 + b)) ** 2 * smooth + 1e-6 * np.eye(L) for b in range(bins.max() + 1)]); C[0] *= 20
    return dict(kind=np.array(SM.KIND), mu=np.linspace(-0.4, 0.1, L), C_bins=C, bins=bins)


@pytest.fixture(scope='module')
def field():
    return WD.WienerField(spatial_prior(), CPU)


def cubes(f, n, seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return f.mu + scale * f.idct(f.spectral(torch.randn((n, 64, N * N), generator=g, dtype=F64), torch.sqrt(f.w)[None].expand(n, -1, -1)))


# ------------------------------------------------------------------------------------------------ several datasets in one part
def fits(field, cls, symmetry):
    """(a fresh part, f(c, monitor, **options) -> kept losses) for both kinds, 30 steps."""
    torch.manual_seed(0); m = cls(field, 2, 16, 2, symmetry=symmetry); H = [np.random.default_rng(1).uniform(0, 0.2, (12, 64))]
    a = ((0.05, 3.0), 5) if cls is CubeMean else (H, H, CONFIG, 5)
    return m, lambda c, monitor, **k: m.fit(c, monitor, *a, steps=30, batch=32, lr=1e-2, every=10, far=0, log=quiet, **k)


@pytest.mark.parametrize('cls', [CubeMean, CubeMeanRegressor])
@pytest.mark.parametrize('symmetry', ['square', 'mirror'])
def test_a_list_of_one_dataset_is_that_dataset(field, cls, symmetry):
    x, mon = (cls(field, 2, 16, 1).coefficients(cubes(field, n, s, 4.0)) for n, s in ((40, 1), (10, 2))); (a, fa), (b, fb), (d, fd) = (fits(field, cls, symmetry) for _ in range(3))
    one, two, three = fa(x, mon), fb(x, [mon]), fd([x], [mon], turns=[symmetry]); assert two == three == [[v] for v in one] and min(one) < 1.0
    for net in (b, d):
        assert all(torch.equal(p, q) for m, n in zip(a.nets, net.nets) for p, q in zip(m.parameters(), n.parameters()))


@pytest.mark.parametrize('cls', [CubeMean, CubeMeanRegressor])
def test_the_kept_step_has_the_lowest_mean_of_the_datasets_ratios(field, cls, monkeypatch):
    """Scripted monitoring losses (field's 2.0 and 4.0): dataset 1 alone would keep step 10, dataset 2 step 0, the ratio of the sums step 10; the mean of the ratios is lowest at step 20."""
    m, fit = fits(field, cls, 'mirror'); x = m.coefficients(cubes(field, 40)); real = m.losses; base = {48: 2.0, 80: 4.0}; seen = []
    script = {48: [1.0, 0.5, 0.75, 1.0], 80: [0.9, 1.4, 0.95, 1.0]}

    def losses(net, *a):
        if torch.is_grad_enabled():
            return real(net, *a)
        n = len(a[-1]); k = sum(v == n for v in seen) % 4; seen.append(n); return torch.tensor(script[n][k] * base[n]), torch.tensor(base[n])
    monkeypatch.setattr(m, 'losses', losses); kept = fit([x, x], [x[:3], x[:5]], turns=['square', 'mirror']); np.testing.assert_allclose(kept, [[0.75, 0.95]] * 2)


def test_every_batch_holds_equal_shares_turned_by_their_own_rules(field):
    m = CubeMean(field, 3, 8, 1, symmetry='mirror'); one = m.coefficients(cubes(field, 1)); c = [one * (k + 1) for k in range(3)]; g = torch.Generator().manual_seed(0); total = np.zeros(3, int); turns = [set(), set(), set()]
    image = [(a, b, t) for a in (0, 1) for b in (0, 1) for t in (0, 1)]; ref = []
    for a, b, t in image:
        f = m.sign[:, 0] ** a * m.sign[:, 1] ** b; r = one[0] * f[:, None]; ref.append(r[m.swap] if t else r)
    for step in range(30):
        x = m.items(c, ['square', 'mirror', 'mirror'], 32, step, g); size = [int(round(float(q))) for q in x.flatten(1).norm(dim=1) / one.norm()]; n = np.bincount(size, minlength=4)[1:]; total += n
        assert len(x) == 32 and n.max() - n.min() <= 1
        for q, k in zip(x, size):
            turns[k - 1].add(image[int(np.argmin([float((q / k - r).abs().max()) for r in ref]))])
    assert total.tolist() == [320, 320, 320] and turns[0] == set(image) and turns[1] == turns[2] == {(0, 0, 0), (0, 1, 0)}


def test_datasets_and_turns_belong_together(field):
    m, fit = fits(field, CubeMean, 'mirror'); x = m.coefficients(cubes(field, 4))
    for c, turns in (([x, x], None), (x, ['square']), ([x, x], ['square']), ([x, x], ['square', 'none'])):
        with pytest.raises(ValueError, match='several datasets'):
            fit(c, x, turns=turns)


# ------------------------------------------------------------------------------------------------ weighted factors
def test_weights_count_a_cube_more_than_once(field):
    d, y = cubes(field, 5, 1) - field.mu, cubes(field, 5, 2) - field.mu; w = torch.tensor([1.0, 3.0, 2.0, 1.0, 4.0], dtype=F64); near = lambda a, b: torch.testing.assert_close(a, b, atol=0, rtol=1e-9)
    plain, ones, weighted, repeated = (WD.Factors(field) for _ in range(4)); plain.add(d, y); ones.add(d, y, torch.ones(5, dtype=F64)); weighted.add(d[:2], y[:2], w[:2]); weighted.add(d[2:], y[2:], w[2:])
    i = torch.repeat_interleave(torch.arange(5), w.long()); repeated.add(d[i], y[i]); assert repeated.n == weighted.n == 11 and plain.n == 5
    for a, b in ((plain, ones), (repeated, weighted)):
        near(a.alpha(), b.alpha()); near(a.error(a.alpha()), b.error(b.alpha()))


def test_weighted_calibration_gives_every_cube_the_weight_of_its_own_error(field):
    """Against the formulas written out per cube, for a denoiser that is not the field's; without `weighted` nothing changes."""
    tr = WD.WienerDiffusionTrainer(field, CPU, DiffusionTrainer(device=CPU, n_timesteps=1000).alpha_bars); x = torch.cat([cubes(field, 3, 5), cubes(field, 3, 6, scale=4.0)]); net = lambda a, c, t: 0.3 * torch.sin(5 * a)
    batches, at = [x[:4], x[4:]], [50, 400, 900]; al, rho = WD.calibrate(net, tr, batches, at, weighted=True); a0, r0 = WD.calibrate(net, tr, batches, at); a1, r1 = WD.calibrate(net, tr, batches, at, weighted=False)
    assert torch.equal(a0, a1) and torch.equal(r0, r1) and float((a0 - al).abs().max()) > 0.01
    for i, step in enumerate(at):
        s = tr.s[step]; ab = tr.alpha_bars[step]; num = den = err = 0.0; rows = []; tot = 0.0
        for j, b in enumerate(batches):
            eps = torch.randn(b.shape, generator=torch.Generator().manual_seed(1000 * j + i), dtype=F64)
            for k in range(len(b)):
                x_t = torch.sqrt(ab) * b[[k]] + torch.sqrt(1 - ab) * eps[[k]]; t = torch.tensor([step]); c = field.denoise(x_t / torch.sqrt(ab), s[None]); y, d = b[[k]] - c, tr.denoise(net, x_t, t) - c
                u, v = (torch.einsum('kdr,dk->kr', field.V[field.idx], field.dct(q)[0]) for q in (d, y)); w = 1.0 / float((y ** 2).sum()); rows.append((u, v, w)); tot += w
        bins = torch.nn.functional.one_hot(field.idx, field.nb).double().T; num = sum(w * bins @ (u * v) for u, v, w in rows); den = sum(w * bins @ (u * u) for u, v, w in rows); want = (num / den).clamp(0.0, 1.5)
        err = sum(w * bins @ ((v - want[field.idx] * u) ** 2) for u, v, w in rows).sum(1) / tot; torch.testing.assert_close(al[step], want, atol=1e-9, rtol=1e-6)
        torch.testing.assert_close(rho[step], err / (field.count * field.error_eig(s[None])[0].sum(1)), atol=1e-12, rtol=1e-6)


# ------------------------------------------------------------------------------------------------ p6_parts.py
@pytest.fixture
def parts(tmp_path, monkeypatch):
    """The script on synthetic coefficients of an oral and a pooled world; everything it reads and writes is in tmp_path. taken: the files whose coefficients were read."""
    f = WD.WienerField(spatial_prior(), CPU); prior, cfg, taken = str(tmp_path / 'w.npz'), str(tmp_path / 'c.json'), []; np.savez(prior, **spatial_prior()); WD.load_field(prior, CPU, first=True)
    (tmp_path / 'c.json').write_text(json.dumps(dict(default_training_fields(file_sha256(prior)), P_y=30.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='w.npz')))
    names = lambda s, what, n: [f'{s}{i % 2 if what == "stop" else 9}/{what}{i}_1.mat' for i in range(n)]; stop = {s: names(s, 'stop', 12) for s in ('F', 'V', 'O0')}      # two monitoring persons
    (tmp_path / 'lists_oral_f0.json').write_text(json.dumps(dict(name='oral_f0', train=names('O0', 'train', 60), val=stop['O0'], calibration=[], test=[])))
    for where, name, value in ((D6, 'ROOT6', str(tmp_path)), (D6, 'spatial', lambda w: (cfg, prior)), (D6, 'stop_files', lambda s, root=None: stop[s]), (D6, 'pooled_stop', lambda fold, root=None: {s: stop[s] for s in D6.members(fold)}),
                               (PP.T, 'train_files', lambda s, root: names(s, 'train', 60)), (PP.T, 'coefficients', lambda m, files, dev: (taken.append(files), m.coefficients(cubes(f, len(files), len(taken))))[1])):
        monkeypatch.setattr(where, name, value)
    for k, v in dict(steps=20, nets=2, width=16, n_train=60).items():
        monkeypatch.setitem(PP.RECIPE, k, v)
    for cls in (CubeMean, CubeMeanRegressor):    # smaller batches: a test takes seconds
        monkeypatch.setattr(cls, 'fit', lambda self, *a, _fit=cls.fit, **k: _fit(self, *a, batch=64, **k))
    return SimpleNamespace(tmp=tmp_path, field=f, prior=prior, cfg=cfg, taken=taken, stop=stop, run=lambda root, *a: PP.main([*a, '--device', 'cpu', '--data_root', root]))


def as_scored(parts, monkeypatch, kind, world, recipe):
    """The file through the check that the scoring uses (eval_wiener_diffusion.small_networks)."""
    monkeypatch.setattr(E, 'cube_mean_file', lambda dom, k, seed: D6.part_file(kind, dom, seed)); monkeypatch.setattr(E.N, 'SYMMETRY', dict(E.N.SYMMETRY, **{world: D6.symmetry(world)})); monkeypatch.setattr(E, 'RECIPE', recipe)
    w = SimpleNamespace(dom=world, field=parts.field, prior_sha=file_sha256(parts.prior), cfg=load_config(parts.cfg)); return E.small_networks(w, dict(B='B_W', D='D_WA')[kind], 42)


@pytest.mark.parametrize('kind', ['B', 'D'])
def test_a_part_is_trained_by_the_recipe_and_accepted_by_the_scoring(parts, fake_sensor_root, monkeypatch, kind):
    for world, sets, recipe in (('O0', ['O0'], dict(PP.RECIPE, stopping=D6.STOPPING['O'])), ('P0', ['F', 'V', 'O0'], dict(PP.RECIPE, steps=60, n_train=180, stopping=D6.STOPPING['P']))):
        parts.taken.clear(); parts.run(fake_sensor_root, '--kind', kind, '--world', world, '--seed', '42'); st = torch.load(D6.part_file(kind, world, 42), weights_only=False)
        assert dict(st, nets=len(st['nets'])).items() >= dict(recipe, world=world, dom=world, kind=kind, seed=42, symmetry='mirror', prior_sha256=file_sha256(parts.prior)).items() and list(st['sets']) == sets
        assert {s: q['symmetry'] for s, q in st['sets'].items()} == {s: 'square' if s == 'F' else 'mirror' for s in sets} and [len(q) for q in parts.taken] == [60] * len(sets) + [12] * len(sets)
        np.testing.assert_allclose(st['monitoring_loss'], np.mean([q['monitoring_loss'] for q in st['sets'].values()], 0)); np.testing.assert_allclose(st['monitoring_loss'], np.mean(st['monitoring_ratios'], 1))
        assert np.shape(st['monitoring_ratios']) == (2, 2 if world == 'O0' else 3); m, prov = as_scored(parts, monkeypatch, kind, world, recipe)
        assert len(m.nets) == 2 and prov['sha256'] == file_sha256(D6.part_file(kind, world, 42)) and st['sets']['O0']['file_lists_sha256'] == file_sha256(D6.lists('O0'))
        with pytest.raises(FileExistsError):
            parts.run(fake_sensor_root, '--kind', kind, '--world', world, '--seed', '42')


def test_the_pooled_part_gets_the_turns_and_steps_of_the_spec(parts, fake_sensor_root, monkeypatch):
    seen = {}; monkeypatch.setattr(CubeMean, 'fit', lambda self, c, monitor, s_range, seed, **k: (seen.update(k, n=[len(q) for q in c], m=[len(q) for q in monitor], own=self.symmetry), [[1.0, 1.0, 1.0]] * 2)[1])
    parts.run(fake_sensor_root, '--kind', 'B', '--world', 'P0', '--seed', '42'); assert seen == dict(steps=60, far=0.3, turns=['square', 'mirror', 'mirror'], n=[60] * 3, m=[12] * 3, own='mirror')


@pytest.mark.parametrize('kind,cls', [('B', CubeMean), ('D', CubeMeanRegressor)])
def test_an_oral_part_is_stopped_by_the_mean_of_its_two_persons(parts, fake_sensor_root, monkeypatch, kind, cls):
    """Ruling 8. The persons' patches alternate in the list; `fit` gets each person's own coefficients in one tensor, in the same rule for both methods."""
    seen = []; monkeypatch.setattr(cls, 'fit', lambda self, c, monitor, *a, **k: (seen.append((c, monitor, k)), [[0.4, 0.8], [0.5, 0.7]])[1]); parts.stop['O0'].append('O01/stop99_1.mat')
    parts.run(fake_sensor_root, '--kind', kind, '--world', 'O0', '--seed', '42'); (c, monitor, k), = seen; assert torch.is_tensor(c) and len(c) == 60 and 'turns' not in k and [len(q) for q in monitor] == [6, 7]
    m = cls(parts.field, PP.RECIPE['context'], 16, 2, symmetry='mirror'); every = m.coefficients(cubes(parts.field, 13, len(parts.taken)))
    assert torch.equal(monitor[0], every[[0, 2, 4, 6, 8, 10]]) and torch.equal(monitor[1], every[[1, 3, 5, 7, 9, 11, 12]])
    st = torch.load(D6.part_file(kind, 'O0', 42), weights_only=False); np.testing.assert_allclose(st['monitoring_loss'], [0.6, 0.6]); assert st['monitoring_ratios'] == [[0.4, 0.8], [0.5, 0.7]] and 'persons' in st['stopping']


def test_parts_that_nobody_uses_or_wrong_patches_are_refused(parts, fake_sensor_root, monkeypatch):
    for args in (('B', 'F', '42'), ('B', 'O0', '43'), ('D', 'P0', '45')):
        with pytest.raises(ValueError, match='no network of Phase 6'):
            parts.run(fake_sensor_root, *(v for p in zip(('--kind', '--world', '--seed'), args) for v in p))
    go = lambda: parts.run(fake_sensor_root, '--kind', 'B', '--world', 'P0', '--seed', '42'); monkeypatch.setitem(PP.RECIPE, 'n_train', 61)
    with pytest.raises(ValueError, match='expected 61'):
        go()
    monkeypatch.setitem(PP.RECIPE, 'n_train', 60); parts.stop['V'][3] = 'V9/train7_1.mat'
    with pytest.raises(ValueError, match='V: 60 training patches, 1 of them'):
        go()
    assert not (parts.tmp / 'cube_mean').exists()


# ------------------------------------------------------------------------------------------------ p6_select_epoch.py, p6_floor_pilot.py
@pytest.fixture(scope='module')
def data(fake_sensor_root, synthetic_prior, tmp_path_factory):
    """(data root, {world: (config, prior)}, {set: clean cubes}) of the small fake data set: the worlds F, V and O0 differ in their field, O0 also in its floor."""
    tmp = tmp_path_factory.mktemp('p6e'); np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7); out = {}
    (tmp / 'c.json').write_text(json.dumps(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='lin.npz')))
    MS.main(['--domain', 'flower', '--data_root', fake_sensor_root, '--base_config', str(tmp / 'c.json'), '--base_prior', str(tmp / 'lin.npz'), '--out', str(tmp / 'w.npz'), '--config_out', str(tmp / 'cw.json')])
    with np.load(tmp / 'w.npz') as z:
        base = {k: z[k] for k in z.files if not k.startswith('snap_')}
    for w, size, floor in (('F', 1.0, 0.01), ('V', 1.5, 0.01), ('O0', 0.7, 0.004), ('P0', 1.2, 0.004)):
        prior, cfg = str(tmp / f'{w}.npz'), str(tmp / f'{w}.json'); np.savez(prior, **dict(base, C_bins=size * base['C_bins'])); WD.load_field(prior, CPU, first=True); out[w] = cfg, prior
        with open(cfg, 'w') as f:
            json.dump(dict(load_config(str(tmp / 'cw.json')), prior_sha256=file_sha256(prior), s_floor01=floor), f)
    files = [os.path.relpath(f, fake_sensor_root) for f in sorted(glob.glob(os.path.join(fake_sensor_root, 'MatFlower60', 'Train', 'P0*', '*.mat')))]
    return fake_sensor_root, out, dict(F=files[:3], V=files[4:8], O0=files[8:10])


def network(mode, size):
    """Weights of a small network whose output is `size` everywhere."""
    torch.manual_seed(0); sd = build_residual_model(mode, 8).state_dict(); last = [k for k in sd if k.endswith('bias')][-1]
    return dict({k: torch.zeros_like(v) if k.startswith(last.rsplit('.', 1)[0]) else v for k, v in sd.items()}, **{last: torch.full_like(sd[last], size)})


@pytest.fixture
def runs(data, tmp_path, monkeypatch):
    """Runs of 3 epochs under tmp_path: add(group, sizes) writes the checkpoints of a network whose output has these constant sizes."""
    root, worlds, clean = data; monkeypatch.setattr(D6, 'ROOT6', str(tmp_path)); monkeypatch.setattr(D6, 'spatial', lambda w: worlds[w]); monkeypatch.setattr(D6, 'clean_files', lambda s, root=None: clean[s])
    monkeypatch.setattr(D6, 'lists', lambda s: None if s == 'F' else str(tmp_path / f'lists_{s}.json')); monkeypatch.setattr(D6, 'epochs_of', lambda g: 3); monkeypatch.setattr(PE, 'N_CANDIDATES', 3)
    monkeypatch.setattr(PE.SEL, 'run_dir', lambda run: str(tmp_path / run)); monkeypatch.setattr(D6, 'part_file', lambda kind, w, seed: str(tmp_path / f'part_{kind}_{w}_{seed}.pt'))
    real = torch.utils.data.DataLoader; monkeypatch.setattr(torch.utils.data, 'DataLoader', lambda ds, batch_size, num_workers, collate_fn: real(ds, batch_size=batch_size, collate_fn=collate_fn))
    for s in ('V', 'O0'):
        (tmp_path / f'lists_{s}.json').write_text(json.dumps([s]))
    for w in worlds:
        torch.save(dict(CubeMeanRegressor(WD.load_field(worlds[w][1], CPU), 2, 8, 1, symmetry=D6.symmetry(w)).state(), dom=w, seed=42, sensors='device1', prior_sha256=file_sha256(worlds[w][1]), stopping=D6.STOPPING.get(w[0])), tmp_path / f'part_D_{w}_42.pt')
    for v in 'SP':
        parts = [dict(set=s, world=s if v == 'S' else 'P0', symmetry=D6.symmetry(s), sha256=PE.files_of(s if v == 'S' else 'P0', s)) for s in ('F', 'V', 'O0')]
        (tmp_path / f'joint_{v}_f0.json').write_text(json.dumps(dict(version=v, fold=0, parts=parts)))

    def add(name, sizes, **other):
        g = D6.parse(name); want = PE.training_of(g); d = tmp_path / D6.run_name(g); d.mkdir(); reg = g.kind == 'D'; args = dict(seed=g.seed, num_epochs=3, loss_type='l1' if reg else 'l2')
        meta = dict(mode=want['mode'], base_channels=8, sensor_device='device1', args=args, prior_sha256=want['prior_sha256'], sensor_config_sha=want['sensor_config_sha'], **(dict(augment_cubes=True, sequential_only=True) if reg else {}))
        meta.update({} if g.version in 'SP' else dict(symmetry=want['symmetry'], file_lists=dict(name='x', sha256=want['file_lists'])), **other)
        for e, size in enumerate(sizes, 1):      # as main_2d_residual_fsdp.py --light_checkpoints leaves them: 'epoch' counts from 0, the newest still has the optimizer's state
            torch.save(dict(epoch=e - 1, model_state_dict=network(want['mode'], size), meta=meta, **(dict(optimizer_state_dict={}) if e == len(sizes) else {})), d / f'checkpoint_epoch_{e}.pth')
        return d
    return SimpleNamespace(tmp=tmp_path, add=add, clean=clean, worlds=worlds, root=root, main=lambda *a: PE.main(['--device', 'cpu', '--data_root', root, '--groups', *a]))


def read(path):
    with open(path) as f:
        return json.load(f)


def by_hand(runs, name, size):
    """{set: loss of a network with the constant output `size`}, by Phase 5's functions told about each world directly."""
    g = D6.parse(name); out = {}
    for s in ('F', 'V', 'O0'):
        w = 'P0' if g.version == 'P' else s; cfg, prior = runs.worlds[w]; old, PE.N.spatial = PE.N.spatial, lambda dom, p=(cfg, prior): p
        try:
            meta = dict(mode='uncond_w3' if g.kind == 'B' else 'regress_fam', sensor_device='device1', sequential_only=True, sensor_config_sha=training_sha(load_config(cfg)), args=dict(loss_type='l1'))
            if g.kind == 'B':
                f = PE.SEL.diffusion_loss(meta, 'any', runs.clean[s], CPU, runs.root)
            else:
                f = PE.SEL.regressor_loss(meta, 'any', runs.clean[s], CPU, runs.root, CubeMeanRegressor.load(WD.load_field(prior, CPU), torch.load(runs.tmp / f'part_D_{w}_42.pt', weights_only=False)))
            out[s] = f(lambda x, c, t: torch.full_like(x, size))
        finally:
            PE.N.spatial = old
    return out


@pytest.mark.parametrize('name', ['B_S_f0_s42', 'D_S_f0_s42', 'B_P_f0_s42', 'D_P_f0_s42'])
def test_the_epoch_of_a_joint_network_is_the_lowest_mean_of_the_datasets_ratios(runs, name):
    before = PE.N.spatial; d = runs.add(name, (0.5, 0.0625, 0.75)); runs.main(name); r = read(d / 'epoch_p6.json'); start = by_hand(runs, name, 0.0); assert PE.N.spatial is before
    assert list(r['loss']) == ['1', '2', '3'] and r['epoch'] == PE.selected(name) == PE.selected(D6.parse(name)) == 2 and r['start'] == pytest.approx(start, rel=1e-6) and len(set(start.values())) == 3
    for e, size in (('1', 0.5), ('3', 0.75)):
        loss = by_hand(runs, name, size); assert r['loss'][e] == pytest.approx({s: loss[s] / start[s] for s in start}, rel=1e-5) and r['mean'][e] == pytest.approx(np.mean(list(r['loss'][e].values())))
    worlds = {'B': [], 'DS': ['F', 'V', 'O0'], 'DP': ['P0']}['B' if name[0] == 'B' else 'D' + name[2]]; assert list(r['part']) == worlds and r['files_sha256']['V'] == E.list_sha(runs.clean['V'])
    assert r['checkpoint_sha256'] == file_sha256(str(d / 'checkpoint_epoch_2.pth'))
    with pytest.raises(FileExistsError):
        runs.main(name)
    if worlds:
        with open(runs.tmp / f'part_D_{worlds[0]}_42.pt', 'ab') as f:
            f.write(b'x')
        with pytest.raises(ValueError, match='not with those in use'):
            PE.selected(name)


def test_a_specialist_is_chosen_on_its_own_dataset(runs):
    d = runs.add('D_1_O0_s42', (0.8, 0.4, 0.1)); runs.main('D_1_O0_s42'); r = read(d / 'epoch_p6.json'); assert r['epoch'] == 3 and list(r['start']) == list(r['part']) == ['O0'] and r['n_files'] == dict(O0=2)
    (runs.tmp / D6.run_name(D6.parse('D_1_O1_s43'))).mkdir(); os.link(d / 'epoch_p6.json', PE.epoch_file(D6.parse('D_1_O1_s43')))
    with pytest.raises(ValueError, match='belongs to D_1_O0_s42'):
        PE.selected('D_1_O1_s43')


def test_does_it_learn(runs, monkeypatch):
    """One checkpoint of a run that is still training. A network that makes a dataset worse is recorded, and the exit code says so."""
    d = runs.add('B_S_f0_s42', (3.0,)); bad = r'do not learn: \[.B_S_f0_s42.\]'
    with pytest.raises(ValueError, match=r'no checkpoint of the epochs \[2, 3\]'):
        runs.main('B_S_f0_s42')
    with pytest.raises(SystemExit, match=bad):
        runs.main('B_S_f0_s42', '--check_epoch', '1')
    r = read(d / 'check_epoch1.json'); assert r['checkpoint_sha256'] == file_sha256(str(d / 'checkpoint_epoch_1.pth')) and not r['learns'] and all(v > 1 for v in r['loss']['1'].values()) and not (d / 'epoch_p6.json').exists()
    e = runs.add('B_P_f0_s42', (1.0, 1.0, 1.0)); real = PE.SEL.diffusion_loss; value = [None]
    monkeypatch.setattr(PE.SEL, 'diffusion_loss', lambda meta, s, *a: lambda net: 2.0 if net is WD.zero_net else value[0][s]); value[0] = dict(F=1.0, V=1.9, O0=1.0); runs.main('B_P_f0_s42', '--check_epoch', '2')
    r = read(e / 'check_epoch2.json'); assert r['learns'] and r['loss']['2'] == dict(F=0.5, V=0.95, O0=0.5) and real is not PE.SEL.diffusion_loss
    value[0] = dict(F=1.0, V=2.1, O0=1.0)        # one dataset above the start is enough, whatever the mean
    with pytest.raises(SystemExit):
        runs.main('B_P_f0_s42', '--check_epoch', '1')
    value[0] = dict(F=1.0, V=float('nan'), O0=1.0)
    with pytest.raises(SystemExit):
        runs.main('B_P_f0_s42', '--check_epoch', '3')
    with pytest.raises(ValueError, match='not finite'):
        runs.main('B_P_f0_s42')
    assert not (e / 'epoch_p6.json').exists()


def test_runs_of_another_training_are_refused(runs, monkeypatch):
    with pytest.raises(ValueError, match='network of Phase 5'):
        runs.main('B_1_F_s42')
    for name, other, what in (('B_S_f0_s42', dict(prior_sha256='x'), 'prior_sha256'), ('B_P_f0_s42', dict(args=dict(seed=43, num_epochs=3, loss_type='l2')), 'seed: 43'),
                              ('D_1_O0_s42', dict(sequential_only=False), 'sequential_only'), ('B_1_O0_s42', dict(symmetry='square'), 'symmetry'), ('D_P_f0_s42', dict(random_sensor=dict(p=1)), 'not of the training')):
        d = runs.add(name, (0.1, 0.1, 0.1), **other)
        with pytest.raises(ValueError, match=what):
            runs.main(name)
        assert not (d / 'epoch_p6.json').exists()
    runs.add('D_S_f0_s42', (0.1, 0.1, 0.1)); st = torch.load(runs.tmp / 'part_D_V_42.pt', weights_only=False); torch.save(dict(st, seed=43), runs.tmp / 'part_D_V_42.pt')
    with pytest.raises(ValueError, match='does not belong to D_S_f0_s42 in the world V'):
        runs.main('D_S_f0_s42')
    good = dict(st); torch.save(good, runs.tmp / 'part_D_V_42.pt'); st = torch.load(runs.tmp / 'part_D_O0_42.pt', weights_only=False); torch.save(dict(st, stopping=None), runs.tmp / 'part_D_O0_42.pt')
    with pytest.raises(ValueError, match='does not belong to D_S_f0_s42 in the world O0'):       # stopped by the rule before ruling 8
        runs.main('D_S_f0_s42')
    j = read(runs.tmp / 'joint_S_f0.json'); j['parts'][1]['sha256']['basis'] = 'x'; (runs.tmp / 'joint_S_f0.json').write_text(json.dumps(j))
    with pytest.raises(ValueError, match='does not describe version S of fold 0'):
        runs.main('D_S_f0_s42')


def test_every_run_has_100_candidates():
    new = [g for g in D6.groups() if D6.is_new(g)]; assert len(new) == 34 and {len(PE.candidates(g)) for g in new} == {100} and {tuple(PE.candidates(g))[-1] for g in new if g.version != 'L'} == {100}
    control = PE.candidates(D6.parse('B_L_F_s42')); assert (control[0], control[1], control[-1]) == (3, 6, 300)


def test_the_floor_with_the_lower_error_wins_once(data, runs, monkeypatch):
    """Both pilots return a constant output: 0 is W itself, so the other one, of a size that hurts, loses."""
    root, worlds, clean = data; monkeypatch.setattr(FP, 'N_CUBES', 2); monkeypatch.setattr(FP.E, 'WORKERS', 0); args = ['--device', 'cpu', '--data_root', root]
    for q, size in ((0.01, 2.0), (0.004, 0.0)):
        with open(D6.pilot_config(0, q), 'w') as f:
            json.dump(dict(load_config(worlds['P0'][0]), s_floor01=q), f)
        parts = [dict(set=s, world='P0', symmetry=D6.symmetry(s), sha256=PE.files_of('P0', s, D6.pilot_config(0, q))) for s in ('F', 'V', 'O0')]
        (runs.tmp / f'joint_P_f0_floor{q:g}.json').write_text(json.dumps(dict(version='P', fold=0, parts=parts))); sha = file_sha256(D6.joint_file('P', 0, q)); d = runs.tmp / FP.pilot_run(q); d.mkdir()
        meta = dict(mode='regress_fam', base_channels=8, sensor_device='device1', args=dict(seed=42, num_epochs=5, loss_type='l1'), prior_sha256=sha, sensor_config_sha=sha, augment_cubes=True, sequential_only=True)
        torch.save(dict(epoch=4, model_state_dict=network('regress_fam', size), meta=meta), d / 'checkpoint_epoch_5.pth')
    path = runs.tmp / 'config_spatial_pooled_f0_floor0.01.json'; good = path.read_text()
    for change, what in ((dict(P_y=51.0), 'more than the floor differs'), (dict(created='later'), 'floor0.01.json does not describe version P')):        # the second: not the file the run was started with
        path.write_text(json.dumps(dict(json.loads(good), **change)))
        with pytest.raises(ValueError, match=what):
            FP.main(args)
    path.write_text(good)
    FP.main(args); r = read(runs.tmp / 'floor_pilot.json'); assert r['winner'] == 0.004 and r['mean_log_rmse']['0.004'] < r['mean_log_rmse']['0.01']
    ds = FP.HFDSensorSim(root, 'test', load_config(D6.pilot_config(0, 0.004)), setting=dict(mode='sequential', snr_db=30.0), prior_path=worlds['P0'][1]); ds.img_list = [os.path.join(root, f) for f in D6.some(clean['V'], 2)]
    W = [ds[i] for i in range(2)]; want = np.exp(np.mean([np.log(50 * np.sqrt(np.mean((np.clip(b['x0_hat'], -1, 1) - b['x']) ** 2))) for b in W])); assert r['rmse_pct']['0.004']['V']['device1_30'] == pytest.approx(want, rel=1e-5)
    with pytest.raises(FileExistsError):
        FP.main(args)


def test_a_checked_run_is_confirmed_after_its_checkpoints_were_made_light(runs, monkeypatch):
    """The check reads the newest checkpoint, which still has the optimizer's state; the training then rewrites that file without it. Other weights at that epoch are still found."""
    from main_2d_residual_fsdp import lighten_checkpoints
    g = D6.parse('B_S_f0_s42'); d = runs.add('B_S_f0_s42', (0.5, 0.25, 0.125)); monkeypatch.setattr(PE, 'check_at', lambda g: 3); p = d / 'checkpoint_epoch_3.pth'
    size = lambda net: max(float(x.abs().max()) for k, x in net.state_dict().items() if k == last); last = [k for k in network('uncond_w3', 1.0) if k.endswith('bias')][-1]
    monkeypatch.setattr(PE.SEL, 'diffusion_loss', lambda meta, s, *a: lambda net: 2.0 if net is WD.zero_net else 1.0 + size(net)); runs.main('B_S_f0_s42', '--check_epoch', '3')
    before = file_sha256(str(p)); ck = torch.load(p, weights_only=False); torch.save(dict(ck, epoch=3), d / 'checkpoint_epoch_4.pth'); lighten_checkpoints(str(d)); runs.main('B_S_f0_s42')
    r = read(d / 'epoch_p6.json'); of = lambda: dict(epoch=3, sha256=file_sha256(str(p))); assert read(d / 'check_epoch3.json')['checkpoint_sha256'] == before != r['checkpoint_sha256'] and r['epoch'] == 3
    PE.confirm(g, of())
    with pytest.raises(ValueError, match='not the ones on which it was checked'):
        PE.confirm(g, dict(of(), sha256=before))
    os.remove(d / 'epoch_p6.json'); ck['model_state_dict'][last] += 1e-6; del ck['optimizer_state_dict']; torch.save(ck, p); runs.main('B_S_f0_s42')
    with pytest.raises(ValueError, match='not the ones on which it was checked'):
        PE.confirm(g, of())
