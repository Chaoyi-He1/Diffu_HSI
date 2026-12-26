"""The scoring of Phase 6 (scripts/sensor/p6_eval.py): its numbers are Phase 5's, a cube's draws follow its place in the full list, the pooled world weighs its cubes, and nothing but the
frozen files scores a test cube. Synthetic cubes and small untrained networks; no name of a real oral file."""
import glob
import json
import os
import shutil

import numpy as np
import pytest
import torch

from data_loader.field_mixture import FieldMixture, as_mixture
from data_loader.hfd_sensor_sim import load_cube01
from data_loader.linear_estimate import expand_matrix
from data_loader.sensor_config import default_training_fields, training_sha
from data_loader.warmstart_paths import file_sha256
from model import wiener_diffusion as WD
from model.cube_mean import CubeMean
from model.cube_mean_regressor import CubeMeanRegressor
from model.residual_wrapper import build_residual_model
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import make_fresh_test_cubes as MF
from scripts.sensor import make_spatial_prior as MS
from scripts.sensor import p5_networks as P5
from scripts.sensor import p6_domains as D6
from scripts.sensor import p6_eval as P
from scripts.sensor import p6_make_test_cubes as MT
from scripts.sensor import p6_select_epoch as SEL6
from scripts.sensor import select_epoch_clean as SEL
from scripts.sensor import spatial_records as N

CPU, WORLDS = torch.device('cpu'), ('F', 'V', 'O0', 'P0')
RECIPE = dict(P5.RECIPE, width=16)               # small cube-mean parts
LEVELS = P.DEV.rho_steps


# ------------------------------------------------------------------------------------------------ what is scored
def test_every_record_of_the_report_is_in_one_task():
    """The split leaves nothing out, scores nothing twice, and measures no network's factors twice for the same set and world."""
    want = [P.record_name(d, s, w, g) for d in D6.SETS for w in D6.WORLDS for s in D6.SETTINGS for g in P.wanted(d, s, w)]; got, seen = [], []
    T = P.tasks(); stage = [c.split()[2] for _, c in T]; assert stage[:5] == ['--pick'] * 5 and stage[-5:] == ['--picked'] * 5 and set(stage[5:-5]) == {'--set'}
    for t, c in T[5:-5]:
        a = P.get_parser().parse_args(c.split()[2:]); todo = P.plan(a.set, a.world, a.settings, a.groups); assert t < 3700 and a.clean is None
        got += [P.record_name(a.set, s, a.world, g) for s, q in todo.items() for g in q]; seen += [(a.set, a.world, g) for g in {g for q in todo.values() for g in q}]
    assert sorted(got) == sorted(want) and len(set(want)) == len(want) == 592 and len(set(seen)) == len(seen)
    assert [t for t, _ in T[5:-5]] == sorted((t for t, _ in T[5:-5]), reverse=True)
    a = P.get_parser().parse_args(P.tasks(' --clean 4 --out_dir x', 4)[-6][1].split()[2:]); assert (a.clean, a.out_dir) == (4, 'x')


def test_which_groups_a_set_meets_in_a_world():
    both = lambda *n: [f'{k}_{q}' for q in n for k in 'BD']
    assert P.wanted('F', 'device2_30', 'F') == ['classical'] + both(*(f'1_F_s{s}' for s in range(42, 47)), 'S_f0_s42', 'S_f0_s45', 'S_f1_s43', 'S_f1_s46', 'S_f2_s44', 'S_f2_s47', 'L_F_s42')
    assert P.wanted('O1', 'device1_60', 'O1') == ['classical'] + both('1_O1_s43', '1_O1_s46', 'S_f1_s43', 'S_f1_s46') and P.wanted('V', 'device1_20', 'P2') == ['classical'] + both('P_f2_s44')
    assert P.wanted('O1', D6.CROSS, 'V') == both('1_V_s42', '1_V_s43', '1_V_s44') and P.wanted('V', D6.CROSS, 'O2') == both('1_O2_s44', '1_O2_s47')
    assert not any(P.wanted(*q) for q in (('O1', D6.CROSS, 'O2'), ('O1', D6.CROSS, 'P0'), ('F', 'device1_60', 'V'), ('V', 'device2_30', 'O0')))
    assert list(P.plan('F', 'V', None, ['all'])) == [D6.CROSS] and P.plan('F', 'F', ['device1_60'], ['classical']) == {'device1_60': {'classical': None}}
    for bad in (('F', 'V', ['device1_60'], ['all']), ('F', 'F', None, ['B_1_V_s42']), ('O1', 'O2', None, ['all']), ('F', 'F', ['device1_60'] * 2, ['all'])):
        with pytest.raises(ValueError, match='not scored|twice'):
            P.plan(*bad)


def test_the_networks_concerned_by_a_wrong_pick():
    """Version S of the fold whose mixture misled and the specialists of the dataset that was picked, once for all folds; never version P or the control."""
    got = P.concerned('F', D6.CROSS, {'0': ['F', 'V', 'O0'], '1': ['V', 'V', 'F'], '2': ['F'] * 3}); V, O = got['V'], got['O0']; assert set(got) == {'V', 'O0'}
    assert V['B_S_f0_s42'] == V['D_S_f0_s45'] == [1] and V['B_S_f1_s43'] == V['B_1_V_s42'] == V['D_1_V_s46'] == [0, 1] and 'B_S_f2_s44' not in V and len(V) == 2 * (2 + 2 + 5)
    assert O == {f'{k}_{n}': [2] for k in 'BD' for n in ('1_O0_s42', '1_O0_s45', 'S_f0_s42', 'S_f0_s45')}
    assert P.concerned('O2', D6.CROSS, {'2': ['O2', 'O2']}) == {}


# ------------------------------------------------------------------------------------------------ a small Phase 6
def field_files(tmp, base, w, change):
    """A world's own field, config and basis, made from the flower ones."""
    cfg, prior = str(tmp / f'config_{w}.json'), str(tmp / f'prior_{w}.npz'); q = {k: base[0][k] for k in ('kind', 'mu', 'C_bins', 'bins', 'R', 's')}
    q.update(mu=q['mu'] + change, C_bins=q['C_bins'] * (1 + change)); np.savez(prior, **q)
    with open(cfg, 'w') as f:
        json.dump(dict(base[1], prior_sha256=file_sha256(prior), s_floor01=0.004 if w == 'O0' else 0.01), f)
    WD.load_field(prior, CPU, first=True); return cfg, prior


def part_state(kind, w, seed, cfg, prior, **change):
    f = WD.load_field(prior, CPU); torch.manual_seed(seed); m = (CubeMean if kind == 'B' else CubeMeanRegressor)(f, 4, RECIPE['width'], symmetry=D6.symmetry(w))
    how = P.RECIPES.get(w[0], RECIPE)
    with open(cfg) as c:
        sensor = dict(sensors='device1', sensor_config_sha=training_sha(json.load(c))) if kind == 'D' else {}
    return dict(m.state(), dom=w, seed=seed, prior_sha256=file_sha256(prior), monitoring_loss=[0.5] * 4, **{k: how[k] for k in ('steps', 'far', 'n_train', 'stopping') if k in how}, **sensor, **change)


@pytest.fixture(scope='module')
def files(fake_sensor_root, synthetic_prior, tmp_path_factory):
    """Fields, mixtures, lists, cube-mean parts, joint jsons and networks of one fold and one seed."""
    tmp = tmp_path_factory.mktemp('p6'); np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7)
    (tmp / 'c.json').write_text(json.dumps(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='lin.npz')))
    MS.main(['--domain', 'flower', '--data_root', fake_sensor_root, '--base_config', str(tmp / 'c.json'), '--base_prior', str(tmp / 'lin.npz'), '--out', str(tmp / 'w.npz'), '--config_out',
             str(tmp / 'cw.json'), '--no_snapshot'])
    base = dict(np.load(tmp / 'w.npz')), json.loads((tmp / 'cw.json').read_text()); spatial = {w: field_files(tmp, base, w, c) for w, c in zip(WORLDS, (0.0, 0.1, 0.2, 0.05))}
    cubes = [os.path.relpath(f, fake_sensor_root) for f in sorted(glob.glob(f'{fake_sensor_root}/MatFlower60/Train/P02[234]/*.mat'))]
    own = dict(F=cubes[:4], V=cubes[4:8], O0=cubes[8:])      # one class each
    sha = lambda fs: [file_sha256(os.path.join(fake_sensor_root, f)) for f in fs]
    (tmp / 'oral.json').write_text(json.dumps(dict(name='o', val=own['O0'], test=own['O0'], cluster=['P024'] * 4, test_sha256=sha(own['O0'])))); (tmp / 'drive.json').write_text('{}')
    block = lambda d: dict(test=own[d], cluster=[D6.person(f) for f in own[d]], sha256=sha(own[d]))
    (tmp / 'test2.json').write_text(json.dumps(dict(flower=block('F'), drive=block('V'), list_sha256=MF.list_sha(own['F'] + own['V']))))
    return dict(tmp=tmp, root=fake_sensor_root, spatial=spatial, own=own)


def layout(m, s, home):
    """p6_domains, Phase 5 and p6_eval on the files s, with everything else in the folder home."""
    run = lambda name: str(home / 'runs' / name); lists = dict(F=None, V=str(s['tmp'] / 'drive.json'), O0=str(s['tmp'] / 'oral.json')); spatial = dict(s['spatial'])
    part = lambda kind, w, seed: str(home / f'part_{kind}_{w}_s{seed}.pt'); fold0 = lambda name, root=None: s['own'][name][:3]
    for where, name, value in (
            (N, 'spatial', lambda d: spatial[d]), (D6, 'spatial', lambda w: spatial[w]), (D6, 'mixture', lambda d: str(home / f'mix_{d}.npz')), (D6, 'lists', lambda d: lists[d]),
            (D6, 'part_file', part), (E, 'cube_mean_file', lambda d, kind, seed: part(kind[0], d, seed)), (D6, 'joint_file', lambda v, f, floor=None: str(home / f'joint_{v}.json')),
            (D6, 'clean_files', lambda name, root=None: s['own'][name]), (D6, 'factor_files', fold0), (D6, 'pooled_factors', lambda f, root=None: {d: fold0(d)[:2] for d in D6.members(f)}),
            (D6, 'TEST2', str(s['tmp'] / 'test2.json')), (D6, 'ROOT6', str(home / 'p6')), (D6, 'SETS', ('F', 'V', 'O0')), (D6, 'WORLDS', WORLDS), (D6, 'FOLDS', (0,)), (D6, 'FOLD_SEEDS', {0: (42,)}),
            (D6, 'POOLED_SEEDS', {0: (42,)}), (E, 'SEEDS', dict.fromkeys('FV', (42,))), (E, 'KINDS', dict.fromkeys('FV', ('D_WA',))), (E, 'K', 3), (E, 'STEPS', 2), (E, 'FACTOR_SNRS', (60.0, 20.0)),
            (E, 'WORKERS', 0), (E, 'RECIPE', RECIPE), (P, 'RECIPE', RECIPE), (P, 'RECIPES', {k: dict(r, width=RECIPE['width']) for k, r in P.RECIPES.items()}), (E, 'run_dir', run), (SEL, 'run_dir', run),
            (P5, 'SENSOR_DIR', str(home)), (P, 'SENSOR_DIR', str(home)), (P, 'DATA_ROOT', s['root']), (P, 'RESULTS_ROOT', str(home)), (E, 'RESULTS_ROOT', str(home)),
            (E.SE, 'EVAL_DIR', str(home / 'eval')), (E, 'check_tree', lambda: None), (P.DEV, 'rho_steps', lambda tr: LEVELS(tr, 4))):
        m.setattr(where, name, value)
    D6.groups.cache_clear(); P.sha.cache_clear(); return dict(s, dir=home, run=run, part=part, spatial=spatial, lists=lists)


@pytest.fixture(autouse=True)
def no_old_answers():
    yield
    D6.groups.cache_clear(); P.sha.cache_clear()


@pytest.fixture
def small(files, tmp_path, monkeypatch):
    return layout(monkeypatch, files, tmp_path)


def network(s, g, epoch, mode, **change):
    """A checkpoint of an untrained network (its output is not zero), with the meta of the training that the spec asks for."""
    torch.manual_seed(100 * g.seed + sum(map(ord, D6.name_of(g))) + epoch); net = build_residual_model(mode, 8)
    meta = dict(mode=mode, base_channels=8, args=dict(seed=g.seed), sensor_device='device1', **(dict(augment_cubes=True, sequential_only=True) if g.kind == 'D' else {}))
    if g.version in 'SP':
        j = file_sha256(D6.joint_file(g.version, 0)); meta.update(prior_sha256=j, sensor_config_sha=j)
    else:
        cfg, prior = D6.spatial(g.where); meta.update(prior_sha256=file_sha256(prior), sensor_config_sha=training_sha(json.load(open(cfg))))
        meta.update(**({} if g.where == 'F' else dict(symmetry='mirror', file_lists=dict(name='x', sha256=file_sha256(D6.lists(g.where))))))
    d = s['run'](D6.run_name(g)); os.makedirs(d, exist_ok=True); torch.save(dict(meta=dict(meta, **change), model_state_dict=net.state_dict()), f'{d}/checkpoint_epoch_{epoch}.pth')


def chosen(s, g, epoch):
    """The epoch file of a network: that of Phase 6, or Phase 5's for its specialists."""
    d, run = s['run'](D6.run_name(g)), D6.run_name(g); shas = {w: dict(sha256=file_sha256(D6.part_file(g.kind, w, 42))) for w in D6.worlds_of(g)} if g.kind == 'D' else {}
    if D6.is_new(g):
        at = SEL6.check_at(g); of = dict(group=D6.name_of(g), run=run, part=shas, loss={str(at): dict(x=0.5 + g.seed / 1000)}, start=dict(x=1.0), files_sha256=dict(x='y'), prior_sha256='z')
        put = lambda path, r: open(path, 'w').write(json.dumps(r)); put(SEL6.check_file(g), dict(of, epoch=at, learns=True, checkpoint_sha256='of the file with the state of the optimizer'))
        return put(f'{d}/epoch_p6.json', dict(of, epoch=epoch, checkpoint_sha256=file_sha256(f'{d}/checkpoint_epoch_{epoch}.pth')))
    json.dump(dict(run=run, epoch=epoch), open(f'{d}/epoch_clean.json', 'w'))
    if g.kind == 'D':                            # the epoch that the bare network was given is another one, and not the one that Phase 6 uses
        json.dump(dict(run=run, epoch=epoch + 1), open(f'{d}/epoch_clean.json', 'w'))
        json.dump(dict(run=run, epoch=epoch, cube_mean=shas[g.where]), open(f'{d}/epoch_clean_cm.json', 'w'))


@pytest.fixture(scope='module')
def built(files, tmp_path_factory):
    """Everything that --freeze wants, Phase 5's manifests included (made by Phase 5's code)."""
    with pytest.MonkeyPatch.context() as m:
        yield build(layout(m, files, tmp_path_factory.mktemp('built')))['dir']


@pytest.fixture
def phase6(built, small):
    """A copy of it that the test may change."""
    shutil.copytree(built, small['dir'], dirs_exist_ok=True); return small


def build(s):
    tmp = s['dir']
    for w in WORLDS:
        for kind in 'BD':
            torch.save(part_state(kind, w, 42, *D6.spatial(w)), s['part'](kind, w, 42))
    for d in D6.SETS:
        with np.load(D6.spatial(d)[1]) as z:
            np.savez(D6.mixture(d), **as_mixture({k: z[k] for k in z.files}))
    for v in 'SP':
        rows = [dict(set=d, world=d if v == 'S' else 'P0', symmetry=D6.symmetry(d), sha256=dict({k: q['sha256'] for k, q in P.world_files(d if v == 'S' else 'P0').items()},
                                                                                             file_lists=D6.lists(d) and file_sha256(D6.lists(d)))) for d in D6.members(0)]
        (tmp / f'joint_{v}.json').write_text(json.dumps(dict(name=f'joint{v}_f0', version=v, fold=0, parts=rows)))
    P.sha.cache_clear()
    for g in D6.groups():
        for e in (7, 8) if g.kind == 'D' and not D6.is_new(g) else (7,):
            network(s, g, e, 'uncond_w3' if g.kind == 'B' else 'regress_fam')
        chosen(s, g, 7)
    for d in 'FV':
        w = P.World6(d, 'cpu', s['root']); groups = {g: {r: p for r, (_, p) in E.group_files(w, g).items()} for g in ('classical', 'B_W_s42', 'D_WA_s42')}
        (tmp / f'p5_networks_{d}.json').write_text(json.dumps(dict(dom=d, **E.fixed(w), groups=groups)))
    return s


def read(path):
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ the numbers are Phase 5's
def test_the_scores_are_those_of_phase5(phase6):
    """A specialist's estimate and draws, W and W_mix: Phase 5's own classes on the same cubes give the same scores."""
    s = phase6; fs = [os.path.join(s['root'], f) for f in s['own']['V']]; w = P.World6('V', 'cpu', s['root']); old = E.World('V', 'cpu', s['root'], mixture=D6.mixture('V'))
    rho = D6.factor_files('V')
    assert N.SYMMETRY == dict(F='square', V='mirror') and all(torch.equal(getattr(w.trainers['uncond_w3'], k), getattr(old.trainers['uncond_w3'], k)) for k in ('U', 'e', 'd'))
    st, st_old = P.Setting6(w, 'device1_30', 'V', fs), E.Setting(old, 'device1_30'); names = ('classical', 'B_1_V_s42', 'D_1_V_s42'); new = {}
    for a, sec in E.score(st, fs, [P.make(w, g, 'V') for g in names], {}):
        assert set(a) == set(sec); new.update(a)
    want = {}
    for g in ('classical', 'B_W_s42', 'D_WA_s42'):
        want.update(E.score(st_old, fs, [E.make_group(old, g, None, rho, 3, 2)], {})[0][0])
    assert set(new) == {'W', 'W_mix', 'W_mix3_f0', 'B', 'D'}
    for m, o in dict(W='W', W_mix='W_mix', B='B_W', D='D_WA+cm').items():
        assert set(new[m]) == {'rmse_pct', 'rmse31_pct', 'energy'} | ({'crps', 'cov90'} if m != 'D' else set())
        for q in set(new[m]) - {'rmse31_pct', 'energy'}:
            np.testing.assert_allclose(new[m][q], want[o][q], rtol=1e-6, err_msg=f'{m} {q}')
        np.testing.assert_allclose(new[m]['energy']['bin 0'], want[o]['energy']['bin 0'], rtol=1e-5)
    assert all(np.max(np.abs(np.array(new[m]['rmse_pct']) / new['W']['rmse_pct'] - 1)) > 1e-4 for m in 'BD')           # the networks do something


def test_the_error_on_the_31_bands(small):
    """An estimate that comes from 31 bands: the error on those bands. One that does not: its least-squares part."""
    w = P.World6('F', 'cpu', small['root']); A = torch.as_tensor(expand_matrix()); g = torch.Generator().manual_seed(0)
    x, d = (torch.randn((2, 31, 16, 16), generator=g, dtype=torch.float64) for _ in range(2))
    up = lambda v: torch.einsum('dc,bchw->bdhw', A, v); out = torch.linalg.svd(A)[0][:, 31:] @ torch.randn((33, 2 * 256), generator=g, dtype=torch.float64)
    r = P.point(w, up(x + 0.1 * d) + out.reshape(64, 2, 16, 16).transpose(0, 1), up(x))
    np.testing.assert_allclose(r['rmse31_pct'], 5 * torch.sqrt((d ** 2).mean((1, 2, 3))).numpy(), rtol=1e-9)
    assert (r['rmse_pct'] > r['rmse31_pct']).all()


def test_the_union_of_mixtures_weighs_their_posteriors_by_evidence(small):
    """W_mix over three datasets, against the three posteriors combined by hand."""
    fields = [dict(np.load(D6.spatial(d)[1])) for d in D6.SETS]
    two = [dict(as_mixture(f), pi=np.array([0.3, 0.7]), mu=np.stack([f['mu'], f['mu'] + 0.03]), C_bins=np.stack([f['C_bins'], f['C_bins'] * 1.5])) for f in fields]
    w = P.World6('F', 'cpu', small['root']); fs = [os.path.join(small['root'], f) for f in small['own']['F']]; st = P.Setting6(w, 'device1_20', 'F', fs); b = next(iter(st.batches(fs)))
    y = 0.05 * (b.meas.y + torch.as_tensor(st.b)[None, :, None, None]) + 0.95 * torch.as_tensor(st.b)[None, :, None, None]
    sigma = 40 * st.sigma             # a reading that tells little: no weight is 0 or 1
    one = [FieldMixture(m, CPU).posterior(st.H, st.b, y, sigma) for m in two]; e = torch.stack([p.log_evidence for p in one]); q = torch.softmax(e, 0)
    got = FieldMixture(P.union(two), CPU).posterior(st.H, st.b, y, sigma)
    assert 1e-3 < float(q.min(0).values.max()) and got.w.shape == (4, 6)
    torch.testing.assert_close(got.mean(), sum(v[:, None, None, None] * p.mean() for v, p in zip(q, one)), rtol=0, atol=1e-10)
    torch.testing.assert_close(got.log_evidence, torch.logsumexp(e, 0) - np.log(3.0), rtol=1e-10, atol=0)
    torch.testing.assert_close(got.w, torch.cat([v[:, None] * p.w for v, p in zip(q, one)], 1), rtol=0, atol=1e-9)


# ------------------------------------------------------------------------------------------------ readings and places
def test_a_reading_is_the_same_in_every_world(small, tmp_path):
    fs = [os.path.join(small['root'], f) for f in small['own']['O0']]; shas = set()
    for w in WORLDS:
        st = P.Setting6(P.World6(w, 'cpu', small['root']), 'device2_30', 'O0', fs); assert [b.j for b in st.batches(fs)] == [[0, 1, 2, 3]]; shas.add(st.sha)
    assert len(shas) == 1
    w = P.World6('V', 'cpu', small['root']); w.cfg = dict(w.cfg, P_y=w.cfg['P_y'] * 1.0001)
    with pytest.raises(ValueError, match='would be read in another way in the world V: P_y'):
        P.Setting6(w, 'device1_30', 'O0', fs)
    w = P.World6('V', 'cpu', small['root']); real = P.HFDSensorSim.__getitem__; seen = []

    def other(self, i):                          # the same config, another reading: code that depends on something else
        r = real(self, i); seen.append(1); return dict(r, y=r['y'] + 1e-6 * (len(seen) == 2))
    with pytest.MonkeyPatch.context() as m, pytest.raises(ValueError, match='the reading of a cube of O0 is not the same'):
        m.setattr(P.HFDSensorSim, '__getitem__', other); P.Setting6(w, 'device1_30', 'O0', fs)


def test_a_cube_scored_alone_keeps_its_noise(phase6):
    s = phase6; w = P.World6('O0', 'cpu', s['root']); fs = [os.path.join(s['root'], f) for f in s['own']['O0']]; st = P.Setting6(w, 'device1_30', 'O0', fs)
    g = [P.make(w, n, 'O0') for n in ('classical', 'B_S_f0_s42')]
    every, alone = (E.score(st, f, g, {}) for f in (fs, [fs[3], fs[1]]))
    for (a, _), (b, _) in zip(every, alone):
        for m in a:
            for q in ('rmse_pct', 'crps'):
                np.testing.assert_allclose(np.array(a[m][q])[[3, 1]], b[m][q], rtol=1e-5)
    wrong = E.score(P.Setting6(w, 'device1_30', 'O0', [fs[3], fs[1]]), [fs[3], fs[1]], g[1:], {})[0][0]
    assert abs(wrong['B']['crps'][0] / every[1][0]['B']['crps'][3] - 1) > 1e-4      # other places, other draws


# ------------------------------------------------------------------------------------------------ the factors
@pytest.mark.parametrize('world,version', [('P0', 'P_f0'), ('O0', 'S_f0'), ('O0', '1_O0')])
@torch.no_grad()
def test_the_factors_of_the_pooled_and_oral_worlds_are_weighted(phase6, world, version):
    """Against least squares by hand: a cube counts by 1 / its own error energy under W, in the regressor's factors and in alpha and rho."""
    s = phase6; w = P.World6(world, 'cpu', s['root']); f = w.field; d, b = P.make(w, f'D_{version}_s42', 'O0'), P.make(w, f'B_{version}_s42', 'O0'); fs = P.factor_files(world); m = len(fs)
    assert m == (6 if world == 'P0' else 3) and len(d.turns) == 2
    ds = P.HFDSensorSim(s['root'], 'test', w.cfg, setting=dict(mode='sequential', snr_db=20.0), prior_path=w.prior_path)
    ds.img_list = [os.path.normpath(os.path.join(s['root'], q)) for q in fs]; ds.set_epoch(2)
    B = ds.collate_fn([ds[i] for i in range(m)]); W, y = B['x0_hat'].double(), B['x'].double() - B['x0_hat'].double()
    axes = lambda e: torch.einsum('kdc,bdk->bck', f.V[f.idx], f.dct(e))
    e = d.averaged(B['x0_hat'], B['s_post']); e = e + (E.part_means(d.cm, ds, 0, B, CPU) - e.mean((2, 3)))[:, :, None, None] - W; u, v = axes(e), axes(y)
    r = 1 / torch.sqrt((y ** 2).sum((1, 2, 3)))[:, None]
    for n, c in ((0, -1), (2, -2), (5, 3)):
        on = f.idx == n; fit = lambda r: float(np.clip(np.linalg.lstsq((r * u[:, c, on]).reshape(-1, 1).numpy(), (r * v[:, c, on]).reshape(-1).numpy(), rcond=None)[0][0], 0, 1.5))
        assert float(d.alpha[1, n, c]) == pytest.approx(fit(r), rel=1e-4, abs=1e-7)
    A = torch.as_tensor(expand_matrix()); x = [torch.einsum('dc,hwc->dhw', A, torch.as_tensor(2 * load_cube01(os.path.join(s['root'], q)) - 1)) for q in fs]
    tr = w.trainers['uncond_w3']; steps = P.DEV.rho_steps(tr)
    alpha, rho = WD.calibrate(WD.amp(b.net.net, b.net.cube_mean), tr, [torch.stack(x)], steps, weighted=True)
    plain, _ = WD.calibrate(WD.amp(b.net.net, b.net.cube_mean), tr, [torch.stack(x)], steps)
    torch.testing.assert_close(b.net.alpha, alpha); torch.testing.assert_close(b.rho, rho); assert float((alpha - plain).abs().max()) > 1e-3
    assert WD.calibrate.__name__ == 'calibrate' and WD.Factors is not P.OwnErrorFactors    # given back
    assert [P.weighted(P.World6(v, 'cpu', s['root'])) for v in 'FV'] == [False, False]      # Phase 5's own factors there


# ------------------------------------------------------------------------------------------------ the manifest
def test_the_manifest(phase6):
    s = phase6; P.main(['--freeze']); m = read(P.manifest_path()); assert set(m['groups']) == set(map(D6.name_of, D6.groups())) and len(m['groups']) == 14
    for g in D6.groups():
        q = m['groups'][D6.name_of(g)]; path = f"{s['run'](D6.run_name(g))}/checkpoint_epoch_7.pth"
        assert (q['checkpoint']['run'], q['checkpoint']['epoch'], q['checkpoint']['sha256']) == (D6.run_name(g), 7, file_sha256(path)) and os.path.join(s['dir'], q['checkpoint']['path']) == path
        assert {w: p['sha256'] for w, p in q['parts'].items()} == {w: file_sha256(s['part'](g.kind, w, 42)) for w in D6.worlds_of(g)}
    for w in WORLDS:
        cfg, prior = D6.spatial(w)
        assert {k: q['sha256'] for k, q in m['worlds'][w].items()} == dict(config=file_sha256(cfg), prior=file_sha256(prior), basis=file_sha256(WD.basis_file(prior)))
    assert {k: q['sha256'] for k, q in m['joint'].items()} == {f'{v}_f0': file_sha256(D6.joint_file(v, 0)) for v in 'SP'} and m['lists']['V']['sha256'] == m['lists']['F']['sha256'] == file_sha256(D6.TEST2)
    assert m['lists']['O0']['sha256'] == file_sha256(D6.lists('O0')) and m['mixtures']['O0']['sha256'] == file_sha256(D6.mixture('O0')) and not any(os.path.basename(f) in json.dumps(m) for f in s['own']['O0'])
    with pytest.raises(FileExistsError, match='are frozen'):
        P.main(['--freeze'])


G = lambda name: D6.parse(name)


@pytest.mark.parametrize('what,match', [
    ('another seed', 'does not fit this evaluation: seed'), ('another joint', 'does not fit this evaluation: .*prior_sha256'), ('another list', 'another file list'), ('no turns', 'augment_cubes'),
    ('a joint of other fields', "does not describe version S of fold 0 .*V: .'prior'"), ('part changed', 'was chosen with the cube-mean'), ('part of another recipe', 'steps: 8000, required 24000'),
    ('Phase 5 changed', r'D_1_F_s42 \(Phase 5\), checkpoint is not what was frozen'), ('a copy', 'one checkpoint stands for several networks'), ('no epoch', 'epoch_p6.json'),
    ('part stopped by another rule', 'stopping: None, required .mean of the ratios of the two persons'), ('does not learn', 'did not pass the check at epoch 21'), ('not checked', 'check_epoch20.json'),
    ('trained again', 'not the ones on which it was checked'), ('early epochs of another training', 'not the ones on which it was checked')])
def test_what_is_not_frozen(phase6, what, match):
    s = phase6; again = lambda name, **k: network(s, G(name), 7, dict(B='uncond_w3', D='regress_fam')[name[0]], **k); dir_of = lambda name: s['run'](D6.run_name(G(name)))
    if what == 'another seed':
        again('B_L_F_s42', args=dict(seed=43))
    elif what == 'another joint':
        again('D_S_f0_s42', prior_sha256=file_sha256(D6.joint_file('P', 0)))
    elif what == 'another list':
        again('B_1_O0_s42', file_lists=dict(name='x', sha256='y'))
    elif what == 'no turns':
        again('D_P_f0_s42', augment_cubes=False)
    elif what == 'a joint of other fields':
        p = D6.joint_file('S', 0); j = read(p); j['parts'][1]['sha256']['prior'] = 'x'; open(p, 'w').write(json.dumps(j))
    elif what == 'part changed':
        torch.save(part_state('D', 'O0', 42, *D6.spatial('O0'), more=1), s['part']('D', 'O0', 42))
    elif what == 'part of another recipe':
        torch.save(dict(part_state('B', 'P0', 42, *D6.spatial('P0')), steps=8000), s['part']('B', 'P0', 42))
    elif what == 'Phase 5 changed':
        chosen(s, G('D_1_F_s42'), 8)
    elif what == 'a copy':                       # the specialist's file under the name of the 300-epoch control: its meta says what it should
        a, b = (torch.load(f'{dir_of(n)}/checkpoint_epoch_7.pth', weights_only=False) for n in ('B_L_F_s42', 'B_1_F_s42')); assert a['meta'] == b['meta']
        q = f"{dir_of('B_L_F_s42')}/checkpoint_epoch_7.pth"; os.remove(q); os.link(f"{dir_of('B_1_F_s42')}/checkpoint_epoch_7.pth", q); chosen(s, G('B_L_F_s42'), 7)
    elif what == 'part stopped by another rule':
        st = part_state('D', 'O0', 42, *D6.spatial('O0')); del st['stopping']; torch.save(st, s['part']('D', 'O0', 42)); [chosen(s, G(n), 7) for n in ('D_1_O0_s42', 'D_S_f0_s42')]
    elif what == 'does not learn':
        p = SEL6.check_file(G('D_L_V_s42')); r = dict(read(p), learns=False); open(p, 'w').write(json.dumps(r))
    elif what == 'not checked':
        os.remove(SEL6.check_file(G('B_S_f0_s42')))
    elif what == 'trained again':                # the same training in the same folder, with other weights; its epoch file is the old one
        p = f"{dir_of('B_S_f0_s42')}/checkpoint_epoch_7.pth"; ck = torch.load(p, weights_only=False); k = next(iter(ck['model_state_dict'])); ck['model_state_dict'][k] += 1; torch.save(ck, p)
    elif what == 'early epochs of another training':
        p = SEL6.check_file(G('D_1_O0_s42')); r = read(p); r['loss']['20']['x'] = np.nextafter(r['loss']['20']['x'], 1.0); open(p, 'w').write(json.dumps(r))
    else:
        os.remove(f"{dir_of('B_P_f0_s42')}/epoch_p6.json")
    P.sha.cache_clear()
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        P.main(['--freeze'])
    assert not os.path.exists(P.manifest_path())


# ------------------------------------------------------------------------------------------------ the run on test cubes
ARGS = ['--device', 'cpu', '--settings', 'device1_30']


def test_a_run_on_test_cubes(phase6):
    """Freeze, picks, scores, wrong picks: the records, their places and their provenance."""
    s, tmp = phase6, phase6['dir']; ev, oral = tmp / 'eval', tmp / 'p6' / 'eval'
    with pytest.raises(ValueError, match='before the networks are frozen'):
        P.main(['--set', 'F', *ARGS])
    P.main(['--freeze'])
    with pytest.raises(FileNotFoundError, match='p6_picks_O0'):
        P.main(['--picked', '--set', 'O0', *ARGS])
    P.main(['--pick', '--set', 'O0', *ARGS]); P.main(['--pick', '--set', 'F', *ARGS])
    assert os.listdir(oral) == ['p6_picks_O0_device1_30.json'] and os.listdir(ev) == ['p6_picks_F_device1_30.json']
    p = read(oral / 'p6_picks_O0_device1_30.json'); w = P.World6('O0', 'cpu', s['root']); fs = [os.path.join(s['root'], f) for f in s['own']['O0']]
    st = P.Setting6(w, 'device1_30', 'O0', fs); b = next(iter(st.batches(fs)))
    y = b.meas.y + torch.as_tensor(st.b)[None, :, None, None]
    e = torch.stack([FieldMixture(E.load_field_mixture(D6.mixture(d)), CPU).log_evidence(st.H, st.b, y, st.sigma) for d in ('F', 'V', 'O0')], 1)
    np.testing.assert_allclose(p['evidence']['0'], e.numpy(), rtol=1e-9)
    assert p['pick']['0'] == [('F', 'V', 'O0')[i] for i in e.argmax(1)] and p['files'] == s['own']['O0'] and p['clusters'] == ['P024'] * 4
    P.main(['--set', 'O0', *ARGS]); P.main(['--set', 'O0', '--world', 'P0', *ARGS]); P.main(['--set', 'O0', '--world', 'F', *ARGS])
    P.main(['--set', 'F', *ARGS, '--groups', 'classical'])
    name = lambda d, w, g, end='': f'p6_{d}_device1_30_{w}_{g}{end}.json'; both = lambda *n: [f'{k}_{q}_s42' for q in n for k in 'BD']
    want = [name('O0', 'O0', g) for g in ('classical', *both('1_O0', 'S_f0'))] + [name('O0', 'P0', g) for g in ('classical', *both('P_f0'))] + [name('O0', 'F', g) for g in both('1_F')]
    assert sorted(os.listdir(oral)) == sorted(want + ['p6_picks_O0_device1_30.json']) and sorted(os.listdir(ev)) == sorted([name('F', 'F', 'classical'), 'p6_picks_F_device1_30.json'])
    m, sha = P.frozen(); shas = set()
    for q in want:
        r = read(oral / q); v = r['provenance']; g = r['group']; shas.add(v['readings_sha256']); assert list(r) == [
            'name', 'phase', 'set', 'setting', 'world', 'group', 'n', 'files', 'clusters', 'K', 'steps', 'per_cube', 'means', 'network_calls', 'seconds_per_cube', 'provenance']
        assert (r['name'] + '.json', r['phase'], r['set'], r['n'], r['files'], r['clusters'], r['K'], r['steps'], r['setting']['name']) == (q, 'p6', 'O0', 4, s['own']['O0'], ['P024'] * 4, 3, 2, 'device1_30')
        assert v['networks_sha256'] == sha and v['spatial_prior_sha256'] == m['worlds'][r['world']]['prior']['sha256'] and v['cubes'] == 'test' and 'scripts/sensor/p6_eval.py' in v['code_sha256']
        if g == 'classical':
            assert set(r['per_cube']) == ({'W', 'W_mix', 'W_mix3'} if r['world'] == 'O0' else {'W'}) and r['network_calls']['W'] == 0
        else:
            assert v['checkpoint']['sha256'] == m['groups'][g]['checkpoint']['sha256'] and v['cube_mean']['sha256'] == m['groups'][g]['parts'][r['world']]['sha256']
            assert r['network_calls'] == ({'B': 6} if g[0] == 'B' else {'D': 8 if r['world'] == 'F' else 2}) and v['n_factor_files'] == (6 if r['world'] == 'P0' else 3)
        assert all(len(d[k]) == 4 and r['means'][x][k] == pytest.approx(np.mean(d[k])) for x, d in r['per_cube'].items() for k in d if k != 'energy')
    assert len(shas) == 1 and set(read(ev / name('F', 'F', 'classical'))['per_cube']) == {'W', 'W_mix', 'W_mix3_f0'}
    with pytest.raises(FileExistsError, match='never overwritten'):
        P.main(['--set', 'O0', *ARGS])
    P.main(['--set', 'O0', *ARGS, '--missing'])

    # the reading of the cubes 1 and 3 tells flowers
    os.remove(oral / 'p6_picks_O0_device1_30.json'); p['pick']['0'] = ['O0', 'F', 'O0', 'F']; json.dump(p, open(oral / 'p6_picks_O0_device1_30.json', 'w'))
    P.main(['--picked', '--set', 'O0', *ARGS])
    got = set(os.listdir(oral)) - set(want) - {'p6_picks_O0_device1_30.json'}; assert got == {name('O0', 'F', g, '_picked') for g in both('1_F', 'S_f0')}
    for k in 'BD':                               # the specialist has scored all cubes in that world already: the same draws, the same numbers
        a, b = (read(oral / name('O0', 'F', f'{k}_1_F_s42', end)) for end in ('', '_picked'))
        assert b['n'] == 2 and b['files'] == [s['own']['O0'][i] for i in (1, 3)] and b['clusters'] == ['P024'] * 2
        np.testing.assert_allclose(np.array(a['per_cube'][k]['rmse_pct'])[[1, 3]], b['per_cube'][k]['rmse_pct'], rtol=1e-5)
    p['pick']['0'] = ['O0'] * 4; os.remove(oral / 'p6_picks_O0_device1_30.json'); json.dump(p, open(oral / 'p6_picks_O0_device1_30.json', 'w')); n = len(os.listdir(oral))
    P.main(['--picked', '--set', 'O0', *ARGS]); assert len(os.listdir(oral)) == n
    p['provenance']['networks_sha256'] = 'x'; json.dump(p, open(oral / 'p6_picks_O0_device1_30.json', 'w'))
    with pytest.raises(ValueError, match='other frozen networks'):
        P.main(['--picked', '--set', 'O0', *ARGS])


@pytest.mark.parametrize('what', ['epoch', 'checkpoint', 'part', 'mixture', 'config', 'joint', 'list'])
def test_only_frozen_files_score_test_cubes(phase6, monkeypatch, what):
    s = phase6; P.main(['--freeze']); name = 'classical' if what in ('mixture', 'config', 'list') else 'D_S_f0_s42'; run = s['run'](D6.run_name(G('D_S_f0_s42')))
    if what == 'epoch':
        network(s, G(name), 8, 'regress_fam'); chosen(s, G(name), 8)
    elif what == 'checkpoint':
        torch.save(dict(torch.load(f'{run}/checkpoint_epoch_7.pth', weights_only=False), more=1), f'{run}/checkpoint_epoch_7.pth')
    elif what == 'part':
        torch.save(part_state('D', 'O0', 42, *D6.spatial('O0'), more=1), s['part']('D', 'O0', 42)); chosen(s, G(name), 7)
    elif what == 'mixture':
        q = dict(np.load(D6.mixture('F'))); np.savez(D6.mixture('F'), more=1, **q)
    elif what == 'config':
        cfg, prior = D6.spatial('O0'); other = str(s['dir'] / 'other.json'); open(other, 'w').write(json.dumps(dict(read(cfg), created='later'))); s['spatial']['O0'] = other, prior
    elif what == 'joint':
        p = D6.joint_file('S', 0); open(p, 'a').write(' '); network(s, G(name), 7, 'regress_fam')
    else:
        q = str(s['dir'] / 'oral.json'); open(q, 'w').write(json.dumps(dict(read(D6.lists('O0')), more=1))); s['lists']['O0'] = q
    P.sha.cache_clear()
    if what != 'list':                           # which is compared after it was read
        monkeypatch.setattr(P, 'test_files', lambda *a: pytest.fail('a test cube was asked for'))
    with pytest.raises(ValueError, match='is not what was frozen'):
        P.main(['--set', 'O0', *ARGS, '--groups', name])
    assert os.listdir(s['dir'] / 'p6' / 'eval') == []                                    # nothing scored, claims given back


def test_how_test_cubes_and_monitoring_cubes_are_kept_apart(phase6, monkeypatch, capsys):
    s = phase6; out = str(s['dir'] / 'clean')
    for bad in (['--set', 'F', '--out_dir', out], ['--set', 'F', '--clean', '2'], ['--set', 'F', '--clean', '2', '--out_dir', E.SE.EVAL_DIR], ['--set', 'O0', '--clean', '0', '--out_dir', out],
                ['--set', 'O0', '--clean', '2', '--out_dir', str(s['dir'] / 'p6' / 'eval')], ['--pick', '--set', 'F', '--world', 'F'], ['--picked', '--set', 'F', '--groups', 'B_1_F_s42'],
                ['--freeze', '--set', 'F'], ['--tasks', '--device', 'cpu'], ['--pick'], ['--set', 'F', '--settings', 'device1_30', 'device1_30', '--clean', '2', '--out_dir', out]):
        with pytest.raises(ValueError):
            P.main(bad)
    monkeypatch.setattr(P, 'test_files', lambda *a: pytest.fail('a test cube was asked for')); tail = ['--clean', '2', '--out_dir', out, *ARGS]
    P.main(['--pick', '--set', 'V', *tail]); P.main(['--set', 'V', *tail, '--groups', 'classical']); r = read(f'{out}/p6_V_device1_30_V_classical.json')
    assert r['provenance']['cubes'] == 'clean' and r['provenance']['networks_sha256'] is None and r['files'] == read(f'{out}/p6_picks_V_device1_30.json')['files'] and r['clusters'] == ['P023'] * 2
    assert len(P.clean_cubes('V', 1)) == 1 and P.clean_cubes('V', 1)[0] not in D6.factor_files('V') and set(P.clean_cubes('V', 4)) == set(s['own']['V'])       # apart from the factor cubes if there are enough

    def dirty():
        raise ValueError('tree asked')
    P.main(['--freeze']); monkeypatch.setattr(E, 'check_tree', dirty)
    with pytest.raises(ValueError, match='tree asked'):
        P.main(['--set', 'F', *ARGS])
    P.main(['--tasks']); assert capsys.readouterr().out.count('p6_eval.py --pick --set') == 3


def test_the_modules_that_the_scoring_rests_on():
    assert P.test_files is MT.test_files and P.SEL6 is SEL6 and P.TURNS == dict(F='square', V='mirror', **dict.fromkeys(('O0', 'O1', 'O2', 'P0', 'P1', 'P2'), 'mirror'))
