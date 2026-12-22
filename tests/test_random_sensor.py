"""--augment_cubes and --random_sensor (data_loader/random_sensor.py): the turned cube and the drawn response matrix against independent
computations, the posterior against the dense Gaussian one, and everything without the two options bit for bit as it was before them."""
import collections
import json
import math
import os
import shutil
import subprocess
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io as sio
import torch
from scipy.fft import dctn

import main_2d_residual_fsdp as TR
from data_loader import hfd_sensor_sim as DS
from data_loader import random_sensor as RS
from data_loader import spatial_mmse as SM
from data_loader.linear_estimate import expand_matrix, load_prior
from data_loader.sensor_config import default_training_fields, load_config
from data_loader.sensor_forward import mosaic_mask, sigma_from_snr
from data_loader.sensor_model import load_sensor
from data_loader.warmstart_paths import file_sha256
from model.residual_wrapper import W_MODES
from scripts.sensor import check_run_args as CA
from scripts.sensor import make_spatial_prior as MS
from scripts.sensor import sd_eval as SE
from scripts.sensor.scenarios_3b import SCENARIOS

A = expand_matrix(np.linspace(451, 855, 31), 64)
CPU = torch.device('cpu')
BASE = '51228d7'                                 # the last commit without the two options
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def before(path):
    """The module `path` as it was at BASE."""
    r = subprocess.run(['git', '-C', REPO, 'show', f'{BASE}:{path}'], capture_output=True, text=True)
    if r.returncode:
        pytest.skip(f'git cannot show {BASE}:{path}')
    m = types.ModuleType('before_' + os.path.basename(path)[:-3]); m.__file__ = os.path.join(REPO, path)
    exec(compile(r.stdout, f'{BASE}:{path}', 'exec'), m.__dict__)
    return m


# ----------------------------------------------------------------------------- the 8 symmetries, the drawn matrix
def symmetries(x):
    """The dihedral group from rotations and one mirror image (turn makes it from two flips and a transpose)."""
    return [np.rot90(m, k, (0, 1)) for m in (x, x[:, ::-1]) for k in range(4)]


def test_turn_is_uniform_over_the_eight_symmetries():
    x = np.random.default_rng(0).random((5, 5, 3)); group = symmetries(x); rng = np.random.default_rng(1)
    hits = collections.Counter()
    for _ in range(4000):
        t = RS.turn(x, rng); same = [i for i, g in enumerate(group) if np.array_equal(t, g)]
        assert len(same) == 1 and t.flags['C_CONTIGUOUS']
        hits[same[0]] += 1
    assert set(hits) == set(range(8)) and max(abs(v - 500) for v in hits.values()) < 5 * math.sqrt(4000 * 7 / 64)
    with pytest.raises(ValueError, match='square'):
        RS.turn(np.zeros((4, 5, 3)), rng)


def test_mirror_turns_left_and_right_only(built):
    x = np.random.default_rng(0).random((5, 5, 3)); rng = np.random.default_rng(1); turned = [RS.turn(x, rng, 'mirror') for _ in range(1000)]
    same, mirrored = (sum(np.array_equal(t, g) for t in turned) for g in (x, x[:, ::-1])); assert same + mirrored == 1000 and abs(same - 500) < 80
    a, b = (sim(built, augment_cubes=True, symmetry=s) for s in ('square', 'mirror')); up = lambda ds: [float(ds._cube(i)[:, :, 0].sum(1)[0]) for i in range(len(ds))]; plain = up(sim(built))
    assert up(b) == plain and up(a) != plain                                             # the rows stay in their order
    assert b.checkpoint_extra()['symmetry'] == 'mirror' and 'symmetry' not in a.checkpoint_extra()
    for bad in (dict(symmetry='mirror'), dict(augment_cubes=True, symmetry='x')):
        with pytest.raises(ValueError, match='symmetry'):
            sim(built, **bad)


def reference_draw(R1, R2, rng):
    """draw_sensor written out element by element from the rule in the module's text."""
    if rng.uniform() < 0.5:
        return None
    a, d = rng.uniform(0, 1), rng.uniform(-4, 4)
    g = [math.exp(0.3 * z) for z in rng.standard_normal(30)]
    S = rng.integers(5, 31); kept = sorted(rng.choice(30, S, replace=False).tolist())
    out = np.empty((31, S))
    for i in range(31):
        p = min(max(i - d, 0.0), 30.0); lo = min(int(p), 29); w = p - lo      # the band read at row i; the ends are held
        for j, k in enumerate(kept):
            lower, upper = ((1 - a) * R1[r, k] + a * R2[r, k] for r in (lo, lo + 1))
            out[i, j] = g[k] * ((1 - w) * lower + w * upper)
    return out, kept


def test_draw_sensor_is_the_written_rule(fake_sensor_root):
    R1, R5 = (load_sensor(d, fake_sensor_root)['R'] for d in ('device1', 'ph5'))
    n = 0
    for s in range(60):
        got, want = RS.draw_sensor(R1, R5, np.random.default_rng(s)), reference_draw(R1, R5, np.random.default_rng(s))
        assert (got is None) == (want is None)
        if got is not None:
            n += 1; np.testing.assert_allclose(got[0], want[0], atol=1e-13); assert got[1].tolist() == want[1]
    assert 15 < n < 45


def test_the_parts_have_the_stated_distributions(monkeypatch):
    one, ramp, rng = np.ones((31, 30)), np.repeat(np.arange(31.0)[:, None], 30, 1), np.random.default_rng(2)
    draws = [RS.draw_sensor(one, one, rng) for _ in range(6000)]              # blend and shift leave ones alone: R is the gains
    got = [d for d in draws if d is not None]
    assert abs(len(got) / 6000 - 0.5) < 0.03
    logg, sizes = np.concatenate([np.log(R[0]) for R, _ in got]), np.array([len(k) for _, k in got])
    assert abs(logg.mean()) < 0.01 and abs(logg.std() - 0.3) < 0.01
    assert set(sizes) == set(range(5, 31)) and abs(sizes.mean() - 17.5) < 0.6
    use = np.bincount(np.concatenate([k for _, k in got]), minlength=30) / len(got)
    assert np.abs(use - 17.5 / 30).max() < 0.05 and all((np.diff(k) > 0).all() for _, k in got)
    monkeypatch.setitem(RS.RULE, 'gain_sd', 0.0); monkeypatch.setitem(RS.RULE, 'p_base', 0.0)
    a = np.array([RS.draw_sensor(0 * one, one, rng)[0][0, 0] for _ in range(4000)])
    d = np.array([15.0 - RS.draw_sensor(ramp, ramp, rng)[0][15, 0] for _ in range(4000)])
    for v, lo, hi in ((a, 0, 1), (d, -4, 4)):                                 # uniform: the empirical distribution function against the line
        u = (np.sort(v) - lo) / (hi - lo)
        assert 0 <= u[0] and u[-1] <= 1 and np.abs(u - np.arange(4000) / 4000).max() < 1.63 / math.sqrt(4000)


# ----------------------------------------------------------------------------- the posterior of a drawn matrix
@pytest.fixture(scope='module')
def small():
    """A 5 x 4 patch with 31 bands: a prior and its dense covariance over all 620 unknowns (x01 scale, pixel-major)."""
    H, W, L = 5, 4, 31; rng = np.random.default_rng(3); bins = SM.radial_bins(H, W)
    C = np.stack([(lambda q: q @ q.T * 2 / (1 + b) ** 2)(rng.normal(size=(L, 8)) * 0.1) for b in range(bins.max() + 1)])
    prior = dict(kind=np.array(SM.KIND), mu=rng.uniform(-0.5, 0.5, L), C_bins=C, bins=bins)
    f = np.stack([dctn(np.eye(H * W)[p].reshape(H, W), norm='ortho').ravel() for p in range(H * W)], 1)
    return prior, sum(np.kron(f[bins.ravel() == b].T @ f[bins.ravel() == b], C[b] / 4) for b in range(len(C)))


@pytest.mark.parametrize('sigma', [0.3, 0.01])
def test_posterior_of_a_drawn_matrix_is_exact(small, fake_sensor_root, sigma, monkeypatch):
    monkeypatch.setitem(RS.RULE, 'p_base', 0.0)
    prior, K = small; R1, R5 = (load_sensor(d, fake_sensor_root)['R'] for d in ('device1', 'ph5'))
    base = SM.SpatialPosterior(prior, R1, A); base.use_tables('of device 1'); base._chol = 'of device 1'      # neither may be passed on
    keep = {k: np.copy(v) for k, v in vars(base).items() if isinstance(v, np.ndarray)}
    mu, lift = np.tile((prior['mu'] + 1) / 2, 20), np.kron(np.eye(20), A)
    for s in range(4):
        rng = np.random.default_rng(s); R, kept = RS.draw_sensor(R1, R5, rng)
        y = rng.uniform(0, 3, (5, 4, len(kept)))
        q, full = RS.posterior_of(base, R), SM.SpatialPosterior(prior, R, A)
        assert set(vars(q)) == set(vars(full))                                # nothing the constructor makes is missing
        for k, v in vars(full).items():
            assert np.array_equal(getattr(q, k), v) if isinstance(v, np.ndarray) else getattr(q, k) == v, k
        x, std = q.sequential(y, sigma)
        G = np.kron(np.eye(20), R.T); gain = K @ G.T @ np.linalg.inv(G @ K @ G.T + sigma ** 2 * np.eye(len(G)))
        P = K - gain @ G @ K
        np.testing.assert_allclose(x, (2 * lift @ (mu + gain @ (y.ravel() - G @ mu)) - 1).reshape(5, 4, 64), atol=2e-5)
        np.testing.assert_allclose(std, 2 * np.sqrt(np.einsum('ij,jk,ik->i', lift, P, lift)).reshape(5, 4, 64), atol=2e-5)
        assert q.phi2 is base.phi2 and q.var0 is base.var0
    assert all(np.array_equal(getattr(base, k), v) for k, v in keep.items())  # device 1's posterior is untouched


# ----------------------------------------------------------------------------- the dataset
@pytest.fixture(scope='module')
def built(fake_sensor_root, synthetic_prior, tmp_path_factory):
    """The fake root with a linear prior, a spatial prior (with device 1's snapshot tables) and their configs."""
    tmp = tmp_path_factory.mktemp('random_sensor')
    np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    (tmp / 'c.json').write_text(json.dumps(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={},
                                                e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='lin.npz')))
    MS.main(['--domain', 'flower', '--data_root', fake_sensor_root, '--base_config', str(tmp / 'c.json'), '--base_prior', str(tmp / 'lin.npz'),
             '--out', str(tmp / 'w.npz'), '--config_out', str(tmp / 'cw.json')])
    return SimpleNamespace(root=fake_sensor_root, tmp=tmp, prior=str(tmp / 'w.npz'), cfg_path=str(tmp / 'cw.json'),
                           cfg=load_config(str(tmp / 'cw.json')), lin=str(tmp / 'lin.npz'), lin_cfg=load_config(str(tmp / 'c.json')))


def sim(b, split='train', module=DS, root=None, **kw):
    return module.HFDSensorSim(root or b.root, split, b.cfg, prior_path=b.prior, **kw)


def same_bits(a, b):
    raw = lambda v: (np.asarray(v).dtype, np.asarray(v).shape, np.asarray(v).tobytes())
    return set(a) == set(b) and all(raw(a[k]) == raw(b[k]) for k in a)


def test_without_the_options_every_item_is_bit_for_bit_as_before(built):
    old = before('data_loader/hfd_sensor_sim.py')
    px = SCENARIOS['stride_4_30']; seq = dict(mode='sequential', snr_db=30.0); n = 0
    cases = [dict(), dict(setting=seq), dict(setting=dict(mode='snapshot', snr_db=20.0)), dict(device='device2', setting=seq), dict(split='test'),
             dict(setting=seq, scenario=px['scenario']), dict(setting=seq, scenario=SCENARIOS['blend_050']['scenario'])]
    for spatial in (True, False):
        b = built if spatial else SimpleNamespace(root=built.root, cfg=built.lin_cfg, prior=built.lin)
        for kw in cases + ([] if spatial else [dict(setting=seq, scenario=px['scenario'], centre='interp')]):
            new, ref = sim(b, **kw), sim(b, module=old, **kw)
            assert repr(new.checkpoint_extra()) == repr(ref.checkpoint_extra())
            for e in (0, 3):
                new.set_epoch(e); ref.set_epoch(e)
                for i in range(0, len(new), 2):
                    assert new.draw_setting(i) == ref.draw_setting(i) and same_bits(new[i], ref[i]); n += 1
    assert n > 100


def test_a_turned_item_is_the_item_of_the_turned_file(built, tmp_path):
    """Write the turned cubes to disk under the same relative paths and measure them without the option: settings, noise and mosaic are the same."""
    aug, off = sim(built, augment_cubes=True), sim(built)
    shutil.copytree(built.root, tmp_path / 'turned'); turned, seen = sim(built, root=str(tmp_path / 'turned')), set()
    for e in range(4):
        for d in (aug, off, turned):
            d.set_epoch(e)
        for i in range(len(aug)):
            a, cube = aug[i], sio.loadmat(off.img_list[i])['truth']
            (g,) = [g for g, x in enumerate(symmetries(off[i]['x'])) if np.allclose(x, a['x'], atol=1e-6)]
            seen.add(g)
            sio.savemat(turned.img_list[i], {'truth': np.ascontiguousarray(symmetries(cube)[g])})
            b = turned[i]
            assert set(a) == set(b) and a['sigma'] == b['sigma'] and a['snapshot'] == b['snapshot'] and np.array_equal(a['mask'], b['mask'])
            for k in ('x', 'y', 'x0_hat', 's_post', 's_raw'):
                np.testing.assert_allclose(a[k], b[k], atol=2e-5, err_msg=k)
            if a['snapshot']:                                                 # the mosaic did not turn with the cube
                assert np.array_equal(a['mask'], mosaic_mask(16, 16))
    assert len(seen) >= 6 and same_bits(aug[1], aug[1])
    px = dict(setting=dict(mode='sequential', snr_db=30.0), scenario=SCENARIOS['stride_4_30']['scenario'])
    p, q = sim(built, augment_cubes=True, **px), sim(built, **px)              # a --pixel_scenario item turns its cube too, not its pixels
    assert any(not np.allclose(p[i]['x'], q[i]['x']) for i in range(len(p))) and np.array_equal(p[0]['measured'], q[0]['measured'])


def test_random_sensor_items(built, monkeypatch):
    read = []
    monkeypatch.setattr(DS, 'load_sensor', lambda d, *a, **k: (read.append(d), load_sensor(d, *a, **k))[1])
    ds, off, prior = sim(built, random_sensor=True), sim(built), load_prior(built.prior)
    assert set(read) == {'device1', 'ph5'}                                    # device 2 stays an unseen sensor
    R1, R5, kinds, sizes = ds.R, load_sensor('ph5', built.root)['R'], collections.Counter(), set()
    for e in range(12):
        ds.set_epoch(e); off.set_epoch(e)
        for i in range(0, len(ds), 3):
            it, base = ds[i], off[i]; mode, snr = off.draw_setting(i)
            want = reference_draw(R1, R5, np.random.default_rng([built.cfg['seed'] + 3, e, ds.file_key(i)])) if mode == 'sequential' else None
            kinds[mode, want is not None] += 1
            if want is None:                                                  # snapshot, or read by device 1: the item as it always was
                assert same_bits(it, base); continue
            R, kept = want; sizes.add(len(kept)); gone = sorted(set(range(30)) - set(kept)); sigma = sigma_from_snr(snr, built.cfg['P_y'])
            assert np.array_equal(it['x'], base['x']) and it['sigma'] == base['sigma'] and it['snapshot'] == 0
            assert it['y'].shape == it['mask'].shape == (16, 16, 30)
            assert np.all(it['mask'][..., kept] == 1) and np.all(it['mask'][..., gone] == 0) and np.all(it['y'][..., gone] == 0)
            noise = np.random.default_rng([built.cfg['seed'] + 1, e, ds.file_key(i)]).standard_normal((16, 16, len(kept)))
            np.testing.assert_allclose(it['y'][..., kept], DS.load_cube01(ds.img_list[i]) @ R + sigma * noise, atol=1e-5)
            x, s = SM.SpatialPosterior(prior, R, A).sequential(it['y'][..., kept], sigma)
            np.testing.assert_allclose(it['x0_hat'], x, atol=1e-5); np.testing.assert_allclose(it['s_raw'], s, atol=1e-5)
            assert np.array_equal(it['s_post'], np.maximum(it['s_raw'], ds.s_floor_tr))
    assert kinds['snapshot', False] > 10 and min(kinds['sequential', False], kinds['sequential', True]) > 5 and len(sizes) > 5
    both = sim(built, random_sensor=True, augment_cubes=True); both.set_epoch(11)
    b = DS.sensor_collate_fn([both[i] for i in range(len(both))])             # one shape whatever the number of states
    assert b['y'].shape == b['mask'].shape == (len(both), 30, 16, 16) and torch.isfinite(b['x0_hat']).all() and b['s_post'].min() >= ds.s_floor_tr
    for i in range(len(both)):                                                # the two options do not share an rng
        m = both.draw_setting(i)[0]; p, q = both.draw_matrix(i, m), ds.draw_matrix(i, m)
        assert (p is None and q is None) or (np.array_equal(p[0], q[0]) and np.array_equal(p[1], q[1]))


def test_refusals_and_the_record_in_the_checkpoint(built):
    for kw in (dict(augment_cubes=True), dict(random_sensor=True)):
        with pytest.raises(ValueError, match='training split only'):
            sim(built, 'test', **kw)
    with pytest.raises(ValueError, match='needs a spatial prior'):
        DS.HFDSensorSim(built.root, 'train', built.lin_cfg, prior_path=built.lin, random_sensor=True)
    for kw in (dict(device='device2'), dict(R_override=np.ones((31, 30))),
               dict(setting=dict(mode='sequential', snr_db=30.0), scenario=SCENARIOS['shift_1']['scenario'])):
        with pytest.raises(ValueError, match='around device1'):
            sim(built, random_sensor=True, **kw)
    off, on = sim(built).checkpoint_extra(), sim(built, augment_cubes=True, random_sensor=True).checkpoint_extra()
    assert {k: v for k, v in on.items() if k not in off} == dict(
        augment_cubes=True, random_sensor=dict(RS.RULE, partner_sha256=load_sensor('ph5', built.root)['sha256']))
    assert all(on[k] == v for k, v in off.items())                            # so sd_eval sees a device-1 checkpoint


# ----------------------------------------------------------------------------- the trainer and the evaluation
def train_args(b, *extra, parser=TR.get_parser, save='run', mode=('regress_fam', 'direct', 'l1')):
    return parser().parse_args(['--mode', mode[0], '--prediction_type', mode[1], '--loss_type', mode[2], '--ds', '1', '--sensor_config', b.cfg_path,
                                '--data_root', b.root, '--prior', b.prior, '--device', 'cpu', '--base_channels', '16', '--batch_size', '5',
                                '--num_workers', '0', '--num_epochs', '1', '--save_every', '1', '--val_every', '1',
                                '--save_dir', str(b.tmp / save), *extra])


def test_arguments_and_meta_without_the_options_are_as_before(built, monkeypatch):
    old = before('main_2d_residual_fsdp.py'); a, o = train_args(built), train_args(built, parser=old.get_parser)
    for k in set(vars(a)) - set(vars(o)) - {'augment_cubes', 'random_sensor'}:  # an argument added after these two is not their business
        delattr(a, k)
    assert json.dumps(vars(a)) == json.dumps(vars(o))                         # args.json; the meta stores vars(args) too
    ds = sim(built)
    for m in (TR, old):
        monkeypatch.setattr(m, 'git_head', lambda: 'h')
    new, ref = (m.checkpoint_meta(x, ds.sigma_d, ds.prior['s'], 'p', extra=ds.checkpoint_extra()) for m, x in ((TR, a), (old, o)))
    assert repr(new) == repr(ref) and not {'augment_cubes', 'random_sensor'} & (set(new) | set(new['args']))


def test_only_the_regressor_takes_the_options(built):
    for o in ('--augment_cubes', '--random_sensor'):
        TR.check_mode_args(train_args(built, o))
        for mode in [(m, 'x0', 'l2') for m in W_MODES] + [('uncond', 'x0', 'l1'), ('cond_fam', 'v', 'l1'), ('varhead_fam', 'direct', 'nll')]:
            TR.check_mode_args(train_args(built, mode=mode))
            with pytest.raises(ValueError, match='need --mode regress_fam'):
                TR.check_mode_args(train_args(built, o, mode=mode))
    px = ('--pixel_scenario', 'stride_4_30', '--s_table', 't.json')
    TR.check_mode_args(train_args(built, '--augment_cubes', *px))
    with pytest.raises(ValueError, match='does not go with --pixel_scenario'):
        TR.check_mode_args(train_args(built, '--random_sensor', *px))


def test_sequential_only(built, monkeypatch):
    """The snapshot items become sequential ones at the same noise level; the others are bit for bit what they were; monitoring too."""
    monkeypatch.setattr(TR, 'exclude_gate', lambda val, root: None); old, new = sim(built, augment_cubes=True), sim(built, augment_cubes=True, sequential_only=True); changed = 0
    for e in range(3):
        old.set_epoch(e); new.set_epoch(e)
        for i in range(len(old)):
            (m, snr), n = old.draw_setting(i), new.draw_setting(i); assert n == ('sequential', snr)
            if i % 4 == 0:
                a, b = old[i], new[i]; changed += m == 'snapshot'; assert same_bits(a, b) == (m == 'sequential') and b['snapshot'] == 0 and np.all(b['mask'] == 1) and np.array_equal(a['x'], b['x'])
    assert changed > 3 and new.checkpoint_extra()['sequential_only'] is True and 'sequential_only' not in old.checkpoint_extra()
    args = train_args(built, '--augment_cubes', '--random_sensor', '--sequential_only'); tr, val = TR.make_datasets(args); assert tr.sequential_only and tr.random_sensor and val.sequential_only and not val.random_sensor
    assert 'sequential_only' not in vars(train_args(built)) and not TR.make_datasets(train_args(built))[1].sequential_only
    with pytest.raises(ValueError, match='need --mode regress_fam'):
        TR.check_mode_args(train_args(built, '--sequential_only', mode=('uncond_w3', 'x0', 'l2')))
    ck = dict(meta=tr.checkpoint_extra())
    with pytest.raises(ValueError, match='sequential_only'):
        TR.check_resume_scenario(ck, sim(built, augment_cubes=True, random_sensor=True))


def test_symmetry_of_a_run(built):
    aug, prior = '--augment_cubes', ('uncond_w3', 'x0', 'l2'); mirror = ('--symmetry', 'mirror')
    with pytest.raises(ValueError, match='--symmetry goes with'):
        TR.check_mode_args(train_args(built, *mirror))
    assert TR.training_options(train_args(built, aug, *mirror)) == dict(augment_cubes=True, symmetry='mirror') and 'symmetry' not in vars(train_args(built))
    for extra, want in (((), 'square'), (mirror, 'mirror')):
        args = train_args(built, *extra, mode=prior); assert TR.make_trainer(args, CPU).symmetry == want
        meta = TR.checkpoint_meta(args, 0.02, 1.0, 'p'); assert meta.get('symmetry', 'square') == want
        other = train_args(built, *(() if extra else mirror), mode=prior); ck = dict(meta=meta, scheduler_state_dict=dict(T_max=1)); assert TR.check_resume_meta(ck, args, 0.02, 'p')
        with pytest.raises(ValueError, match='symmetry'):
            TR.check_resume_meta(ck, other, 0.02, 'p')


def test_training_resume_guard_and_evaluation_end_to_end(built, monkeypatch):
    monkeypatch.setattr(TR, 'exclude_gate', lambda val, root: None)           # the fake root has no gate cubes
    both, save = ('--augment_cubes', '--random_sensor'), lambda n: str(built.tmp / n / 'checkpoint_epoch_1.pth')
    for name, opts in (('both', both), ('aug', both[:1]), ('off', ())):
        args = train_args(built, *opts, save=name); parts = TR.build_everything(args, TR.NO_DIST, CPU)
        assert (parts.train_ds.augment_cubes, parts.train_ds.random_sensor) == (bool(opts), len(opts) == 2)
        ref = sim(built, 'test')                                              # the monitoring set is the old one
        assert not parts.val_ds.augment_cubes and not parts.val_ds.random_sensor and all(same_bits(parts.val_ds[i], ref[i]) for i in range(len(ref)))
        os.makedirs(args.save_dir); json.dump(vars(args), open(os.path.join(args.save_dir, 'args.json'), 'w'))
        TR.run_epochs(args, parts, TR.NO_DIST, CPU)
        log = json.loads(open(os.path.join(args.save_dir, 'train_log.jsonl')).readline())
        assert math.isfinite(log['loss']) and math.isfinite(log['val_loss']) and log['skipped_nonfinite'] == 0
    meta = torch.load(save('both'), weights_only=False)['meta']
    assert meta['augment_cubes'] is True and meta['random_sensor']['n_states'] == [5, 30] and meta['sensor_device'] == 'device1'

    # resuming: only with the same options, and only under the same rule
    go = lambda name, *o: TR.build_everything(train_args(built, *o, '--resume', save(name), '--num_epochs', '2', save=name), TR.NO_DIST, CPU)
    assert go('both', *both).start_epoch == go('aug', both[0]).start_epoch == go('off').start_epoch == 1
    for name, o, key in (('both', both[:1], 'random_sensor'), ('both', both[1:], 'augment_cubes'), ('both', (), 'augment_cubes'),
                         ('off', both[:1], 'augment_cubes'), ('off', both[1:], 'random_sensor'), ('aug', both, 'random_sensor')):
        with pytest.raises(ValueError, match=f"'{key}'.*differ"):
            go(name, *o)
    with monkeypatch.context() as m:
        m.setitem(RS.RULE, 'gain_sd', 0.5)
        with pytest.raises(ValueError, match="'random_sensor'.*differ"):
            go('both', *both)

    # sd_eval loads it and scores it on device 1, device 2, the mosaic and a changed sensor (the fake root's cubes)
    for dev, mode, scen in (('device1', 'sequential', None), ('device2', 'sequential', None), ('device1', 'snapshot', None),
                            ('device1', 'sequential', 'states_5_20')):
        ev = SE.get_parser().parse_args(['--name', 't', '--sensor_device', dev, '--mode', mode, '--methods', 'L', 'D', '--regress', save('both'),
                                         '--sensor_config', built.cfg_path, '--data_root', built.root, '--prior', built.prior, '--device', 'cpu',
                                         '--K', '1'] + (['--scenario', scen] if scen else ['--snr_db', '30']))
        SE.apply_scenario_args(ev); models, prov = SE.check_models(ev, built.cfg, CPU)
        ds = sim(built, 'test', device=dev, setting=dict(mode=mode, snr_db=ev.snr_db), **(dict(scenario=SE.scenario_of(ev)) if scen else {}))
        SE.check_mixture_methods(ds, ev.methods)
        rec = SE.run_eval(models, ds, torch.utils.data.DataLoader(ds, batch_size=2, collate_fn=ds.collate_fn), ev, built.cfg, prov, CPU)
        assert set(rec['per_cube']) == {'L', 'D'} and np.isfinite(rec['per_cube']['D']['rmse_pct']).all()

    # check_run_args names the options as differences unless they are allowed; it needs no change
    load = lambda n: json.load(open(built.tmp / n / 'args.json'))
    assert set(CA.differences(load('both'), load('off'), ['save_dir'])) == {'augment_cubes', 'random_sensor'}
    assert CA.differences(load('both'), load('off'), ['save_dir', 'augment_cubes', 'random_sensor']) == {}


@pytest.mark.dataset
def test_real_matrices_draw_a_sane_sensor(data_root):
    R1, R5, R2 = (load_sensor(d, data_root)['R'] for d in ('device1', 'ph5', 'device2'))
    for s in range(200):
        d = RS.draw_sensor(R1, R5, np.random.default_rng(s))
        if d is not None:
            assert np.isfinite(d[0]).all() and d[0].min() >= 0 and d[0].shape == (31, len(d[1]))
            assert np.linalg.norm(d[0] - R2[:, d[1]]) > 0.3 * np.linalg.norm(R2[:, d[1]])     # never close to device 2
