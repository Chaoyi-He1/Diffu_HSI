"""Phase 6, part B: the oral build (p6_make_oral.py), the new test cubes (p6_make_test_cubes.py) and the fields (p6_make_fields.py), on made-up data. All names are invented."""
import collections
import functools
import hashlib
import json
import os

import numpy as np
import pytest
import scipy.io as sio
import torch

from data_loader.field_mixture import FieldMixture, load_field_mixture
from data_loader.hfd_sensor_sim import HFDSensorSim
from data_loader.linear_estimate import load_prior
from data_loader.sensor_config import check_prior_file, default_training_fields, load_config, load_file_lists
from data_loader.sensor_forward import guidance_operator
from data_loader.sensor_model import load_sensor
from data_loader.spatial_mmse import fit_moments
from data_loader.warmstart_paths import file_sha256
from model import wiener_diffusion as WD
from scripts.fit_linear_prior import load_cube
from scripts.sensor import make_field_mixture as MF
from scripts.sensor import make_oral_domain as MO
from scripts.sensor import p6_domains as D6
from scripts.sensor import p6_make_fields as PF
from scripts.sensor import p6_make_oral as PO
from scripts.sensor import p6_make_test_cubes as PT

COUNTS = dict(train=50, val=12, calibration=4, test=12)
WL = np.linspace(397, 1004, 204)


@functools.lru_cache(None)
def pixels(size):
    """[position, 4096]: the pixels of every patch of an image, from make_oral_domain.patches itself (each pixel carries its own number)."""
    ids = np.arange(size[0] * size[1], dtype=np.float32).reshape(1, *size)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(MO, 'keep', lambda raw, p: True); got, n = MO.patches(ids, np.ones((31, 1)))
    assert [p for p, _ in got] == list(range(n))
    return np.stack([x[:, :, 0].astype(int).ravel() for _, x in got])


def shares(size, ps):
    """The positions whose patch shares a pixel with one of the patches at ps."""
    px = pixels(size); own = np.zeros(size[0] * size[1], bool); own[px[sorted(ps)].ravel()] = True
    return set(np.flatnonzero(own[px].any(1)).tolist())


class Serial:
    """Stands in for the pool of processes, whose start takes seconds."""
    def __init__(self, *a, **k): self.map = map
    def __enter__(self): return self
    def __exit__(self, *a): pass


# ----------------------------------------------------------------------------- the oral draw
@pytest.mark.parametrize('size', [(512, 512), (141, 434), (100, 130), (64, 200)])
def test_barred_positions_are_the_ones_that_share_a_pixel(size):
    N = len(pixels(size)); rng = np.random.default_rng(0)
    for ps in [{p} for p in range(N)] + [set(rng.integers(0, N, 3).tolist()) for _ in range(20)]:
        got = PO.barred(ps, size); assert got == shares(size, ps) and ps <= got


def folder(n_images=(3, 4, 2, 3, 5, 2, 3), n=40):
    """(kept, sizes) of an invented build: person k has n_images[k] images with up to n of their positions."""
    rng = np.random.default_rng(3); kept, sizes = {}, {}
    for k, m in enumerate(n_images):
        kept[k] = {}
        for i in range(m):
            tag, size = f'{k}{i}abcdef-front-{i + 1}', ((512, 512), (300, 450))[i % 2]; N = len(MO.positions(size[0])) * len(MO.positions(size[1])); sizes[f'G{k:02d}', tag] = size
            kept[k][tag] = [f'../O/G{k:02d}/G{k:02d}_{tag}-p{p:03d}.mat' for p in sorted(rng.permutation(N)[:n].tolist())]
    return kept, sizes


def test_without_cap_and_exclusion_it_is_the_draw_of_the_first_build(monkeypatch):
    """The reference is the draw of make_oral_domain.main, written out."""
    monkeypatch.setattr(MO, 'COUNTS', COUNTS); monkeypatch.setattr(PO, 'CAP', 10 ** 9); kept, sizes = folder(); got = PO.draw(kept, sizes, [], seed=5)
    rng = np.random.default_rng(5); folds = MO.make_folds([len(kept[k]) for k in kept], rng)

    def take(ks, n):
        files = [f for k in ks for fs in kept[k].values() for f in fs]; return [files[i] for i in rng.permutation(len(files))[:n]]
    for sp, d in zip(folds, got):
        mon = take(sp['monitor'], 16); train = take(sp['train'], 50); test = PO.cycle_pick({k: kept[k] for k in sp['test']}, 12, rng)
        assert (d['split'], d['val'], d['calibration'], d['train'], d['test'], d['barred']) == (sp, sorted(mon[:12]), sorted(mon[12:]), sorted(train), sorted(test), 0)


def test_cap_and_exclusion(monkeypatch):
    monkeypatch.setattr(MO, 'COUNTS', COUNTS); monkeypatch.setattr(PO, 'CAP', 28); kept, sizes = folder(); rng = np.random.default_rng(0)
    every = [os.path.basename(f)[:-4] for im in kept.values() for fs in im.values() for f in fs]; ex = [every[i] for i in rng.permutation(len(every))[:40]]
    folds = PO.draw(kept, sizes, ex); assert folds == PO.draw(kept, sizes, ex) and folds != PO.draw(kept, sizes, []); old = collections.defaultdict(set)
    for n in ex:
        old[PO.key(n)[:2]].add(PO.key(n)[2])
    hit = lambda f: PO.key(f)[:2] in old and PO.key(f)[2] in shares(sizes[PO.key(f)[:2]], old[PO.key(f)[:2]])
    assert not any(hit(f) for d in folds for f in d['test']) and any(hit(f) for d in PO.draw(kept, sizes, []) for f in d['test'])
    assert len({f for d in folds for f in d['test']}) == 36 and any(set(map(PO.key, d['train'])) & set(map(PO.key, ex)) for d in folds)         # only the test draw avoids them
    for d in folds:
        who = {w: collections.Counter(map(D6.person, d[w])) for w in COUNTS}
        assert {w: sum(c.values()) for w, c in who.items()} == COUNTS and max(who['train'].values()) <= 28 and who['test'].keys() == {f'G{k:02d}' for k in d['split']['test']}
        assert not who['test'].keys() & (who['train'].keys() | who['val'].keys() | who['calibration'].keys()) and not who['train'].keys() & (who['val'].keys() | who['calibration'].keys())
    monkeypatch.setattr(PO, 'CAP', 5)
    with pytest.raises(ValueError, match='of 50 patches available'):
        PO.draw(kept, sizes, [])


def test_a_name_that_matches_nothing_stops_the_draw(monkeypatch):
    monkeypatch.setattr(MO, 'COUNTS', COUNTS); kept, sizes = folder(); good = os.path.basename(kept[2]['20abcdef-front-1'][0])[:-4]
    for bad in ('G02_20abcdef-front-9-p001', 'G03_' + good[4:], good[:-3] + '999'):                                     # another image, another person, another position
        with pytest.raises(ValueError, match='1 that match no patch'):
            PO.draw(kept, sizes, [good, bad])
    with pytest.raises(ValueError, match='1 repeated names'):
        PO.draw(kept, sizes, [good, good])
    with pytest.raises(ValueError, match='no name of an oral patch'):
        PO.draw(kept, sizes, ['front-1-p003'])


def test_the_lists_are_checked_themselves(monkeypatch):
    monkeypatch.setattr(MO, 'COUNTS', COUNTS); kept, sizes = folder(); folds = PO.draw(kept, sizes, []); PO.check(folds, sizes, [])
    with pytest.raises(ValueError, match='was scored before'):
        PO.check(folds, sizes, [PO.key(folds[1]['test'][3])])
    for w, v, m in (('val', folds[0]['train'][:12], 'two of training'), ('train', [folds[0]['train'][0]] * 50, 'wrong number'), ('test', [folds[0]['test'][0]] * 12, 'two test lists')):
        with pytest.raises(ValueError, match=m):
            PO.check([dict(folds[0], **{w: v})] + folds[1:], sizes, [])
    one = [f for f in folds[0]['test'] if D6.person(f) == D6.person(folds[0]['test'][0])]
    with pytest.raises(ValueError, match='without a test patch'):
        PO.check([dict(folds[0], test=one)], sizes, [])


# ----------------------------------------------------------------------------- the oral build
@pytest.fixture(scope='module')
def odsi(tmp_path_factory):
    """7 persons with 2 images each of two sizes, an image of another camera, a fisheye image and the duplicate (their files do not exist)."""
    import tifffile
    root = tmp_path_factory.mktemp('odsi') / 'ODSI-DB'; (root / 'specim').mkdir(parents=True); (root / 'download').mkdir(); rng = np.random.default_rng(1)
    rec = lambda day, k, wl=WL, lens='<fixed>': {MO.DATE: f'2018/01/{day:02d}', MO.VITALS[0]: f'12{k}/80, 60', MO.VITALS[1]: '', MO.VITALS[2]: f'11{k}/80, 61', MO.VITALS[3]: '',
                                                 'Center wavelengths': ' '.join(f'{w:.3f}' for w in wl), 'Objective lens': lens}
    meta = {}
    for g in range(7):
        for i, (h, w) in enumerate(((100, 130), (130, 70))):
            n = f'{g}{i}abcdef_front_{i + 1}.tif'; meta[n] = rec(g + 1, g); ramp = np.linspace(0.1, 0.8, h)[None, :, None] * (1 + 0.3 * np.sin(np.arange(204) / (20 + g)))[:, None, None]
            x = np.clip(ramp * np.ones((1, 1, w)) + rng.normal(0, 0.001, (204, h, w)), 0, 0.99)
            with tifffile.TiffWriter(root / 'specim' / n) as t:
                t.write(np.zeros((h, w, 3), np.uint8), photometric='rgb')
                for b in range(204):
                    t.write((x[b] * 65535).astype(np.uint16), photometric='minisblack', contiguous=False, extratags=[(65000, 'f', 204, [float(v) for v in WL], True)] if b == 0 else [])
    meta.update({'nn_face_1.tif': rec(1, 0, np.linspace(450, 950, 51)), 'ff_wide_1.tif': rec(2, 1, lens='fisheye lens'), MO.DUPLICATES[0]: rec(3, 2)})
    (root / 'download' / 'dataset-metadatas.txt').write_text(''.join(f'{n}:\n' + ''.join(f'\t{k}: {v}\n' for k, v in r.items()) for n, r in meta.items()))
    return root


def test_the_oral_build_end_to_end(odsi, tmp_path, monkeypatch, capsys):
    data = odsi.parent / 'HFD'; data.mkdir(); monkeypatch.setattr(D6, 'ROOT6', str(tmp_path / 'p6')); monkeypatch.setattr(MO, 'COUNTS', dict(train=22, val=12, calibration=3, test=9)); monkeypatch.setattr(PO, 'CAP', 12)
    names = ['G02_20abcdef-front-1-p005', 'G05_51abcdef-front-2-p000', 'G05_50abcdef-front-1-p011']; (tmp_path / 'ex.json').write_text(json.dumps(names)); out = tmp_path / 'patches'
    args = ['--data_root', str(data), '--odsi_root', str(odsi), '--patch_root', str(out), '--workers', '2', '--exclude']
    (tmp_path / 'bad.json').write_text(json.dumps(['G02_nosuch-front-1-p005']))
    with pytest.raises(ValueError, match='does not have'):                                                              # an unknown image: before anything is cut
        PO.main(args + [str(tmp_path / 'bad.json')])
    assert not out.exists() and not (tmp_path / 'p6').exists()
    folds = PO.main(args + [str(tmp_path / 'ex.json')]); rows = 3 * 4 + 4 * 2                                           # the positions of the two sizes
    assert f'patches kept {7 * rows} of {7 * rows}' in capsys.readouterr().out and len(list(out.rglob('*.mat'))) == 7 * rows
    assert sorted(os.listdir(tmp_path / 'p6')) == [f'lists_oral_f{f}.json' for f in range(3)] + [PO.EXCLUDED] and json.load(open(tmp_path / 'p6' / PO.EXCLUDED)) == names
    text = ''.join(open(tmp_path / 'p6' / n).read() for n in os.listdir(tmp_path / 'p6'))
    for f in range(3):
        d = D6.read_lists(f'O{f}'); L, info = load_file_lists(D6.lists(f'O{f}'), str(data)); assert info['name'] == d['name'] == f'oral_f{f}' and all(map(os.path.exists, sum(L.values(), [])))
        assert all(d[w] == folds[f][w] for w in MO.COUNTS) and d['cluster'] == [os.path.basename(p)[:3] for p in d['test']] and d['exclude']['sha256'] == file_sha256(str(tmp_path / 'ex.json'))
        assert {g['group'] for g in d['groups']['test']} == set(d['cluster']) and all(g['images'] == 2 for w in d['groups'].values() for g in w) and d['rule']['max_training_patches_per_person'] == 2000
        files, who = PT.test_files(f'O{f}', str(data)); assert files == L['test'] and who == d['cluster']; text = text.replace(d['created'], '')
    assert '2018' not in text and '/80' not in text                                                                     # no date, no recorded value
    x = sio.loadmat(files[0])['truth']; assert x.shape == (64, 64, 31) and x.dtype == np.float32
    assert PO.main(args + [str(tmp_path / 'ex.json'), '--names_from', str(out)]) == folds                               # by name: the same lists
    sio.savemat(files[4], {'truth': x})
    with pytest.raises(ValueError, match='1 files changed since the draw'):
        PT.test_files('O2', str(data))
    with pytest.raises(FileExistsError):
        PO.main(args + [str(tmp_path / 'ex.json')])


def test_an_exclusion_that_matches_no_patch_leaves_no_list(odsi, tmp_path, monkeypatch):
    monkeypatch.setattr(D6, 'ROOT6', str(tmp_path / 'p6')); monkeypatch.setattr(PO, 'ProcessPoolExecutor', Serial); (tmp_path / 'ex.json').write_text(json.dumps(['G02_20abcdef-front-1-p012']))        # the image has positions 0 to 11
    with pytest.raises(ValueError, match='1 that match no patch'):
        PO.main(['--data_root', str(odsi.parent / 'HFD'), '--odsi_root', str(odsi), '--patch_root', str(tmp_path / 'patches'), '--workers', '2', '--exclude', str(tmp_path / 'ex.json')])
    assert not (tmp_path / 'p6').exists()


# ----------------------------------------------------------------------------- the test cubes of flowers and HSI-Drive
V = '../HSI-Drive/patches31/'


@pytest.fixture
def cubes(fake_sensor_root, tmp_path, monkeypatch):
    """A data root with the loader's classes P022-P024, three fresh classes (P027: the Phase 5 list closes one of its three images), three test runs and a training run."""
    import shutil
    root = tmp_path / 'data' / 'HFD'; shutil.copytree(fake_sensor_root, root); rng = np.random.default_rng(0)

    class Capped(PT.M.HFD_data):                 # as in test_fresh_test_cubes.py: the real loader's cap of 10,000 files ends in P024
        def __init__(self, *a, **k):
            super().__init__(*a, **k); self.img_list = [f for f in self.img_list if f.split('/')[-2] < 'P025']
    monkeypatch.setattr(PT.M, 'HFD_data', Capped); monkeypatch.setattr(D6, 'TEST2', str(tmp_path / 'test2.json'))

    def cube(path):
        f = root / path; f.parent.mkdir(parents=True, exist_ok=True); sio.savemat(f, {'truth': rng.uniform(size=(64, 64, 31)).astype(np.float32)})
    for c in ('P025', 'P026', 'P027'):
        for i in (1, 2, 3):
            for s, k in (('Train', 1), ('Test', 2)):
                cube(f'MatFlower60/{s}/{c}/{i}_{k}.mat')
    drive = [V + f'S{r:02d}/S{r:02d}_nf{r}-{i:03d}-p{p:02d}.mat' for r in (3, 5) for i in (1, 2) for p in (0, 1, 20, 48, 97)] + [V + 'S08/S08_nf8-001-p00.mat']
    for f in drive:
        cube(f)
    for s in ('Train', 'Test'):
        (root / 'MatScenes60' / s).mkdir(parents=True)
    empty = dict(val=[], calibration=[]); js = dict(drive=dict(name='drive', train=[drive[-1]], test=[drive[0]], n_patches_kept=len(drive), runs=dict(test=[dict(run='S03'), dict(run='S05')]), **empty),
                                                   both=dict(name='both', train=[], test=[], **empty), gate=dict(files=[], ddpm1000_subset=[]), warm=dict(primary=[], secondary=[]))
    old = dict(flower=['MatFlower60/Train/P027/2_1.mat'], drive=[V + 'S05/S05_nf5-002-p48.mat'])
    js['fresh'] = dict(list_sha256=PT.M.list_sha(old['flower'] + old['drive']), **{k: dict(test=v, cluster=[], sha256=[]) for k, v in old.items()})
    for k, d in js.items():
        (tmp_path / f'{k}.json').write_text(json.dumps(d))
    P = lambda k: str(tmp_path / f'{k}.json')
    return root, P, ['--data_root', str(root), '--n_drive', '6', '--lists', P('drive'), P('both'), '--subset', P('gate'), '--warm_start', P('warm'), '--fresh', P('fresh')]


def test_the_new_test_cubes(cubes, monkeypatch, capsys):
    root, P, args = cubes
    with monkeypatch.context() as m:             # the dry run opens no cube and writes nothing
        for f in ('check_cube', 'duplicates', 'body_sha', 'file_sha256'):
            m.setattr(PT.M, f, lambda *a: pytest.fail('a cube was opened'))
        m.setattr(PT, 'file_sha256', lambda *a: pytest.fail('a cube was opened')); PT.main(args + ['--dry_run'])
    said = json.loads(capsys.readouterr().out.split('max 1.0\n')[-1]); assert said['counts']['flower']['cubes'] == 6 and said['listed']['fresh_test'] == 2 and not os.path.exists(D6.TEST2)
    PT.main(args); d = json.load(open(D6.TEST2)); assert d['name'] == 'fresh_test2' and d['counts'] == said['counts'] and d['list_sha256'] == PT.M.list_sha(d['flower']['test'] + d['drive']['test'])
    F, W = d['flower'], d['drive']; image = [f.split('/')[2] + '/' + f.split('/')[3].split('_')[0] for f in F['test']]
    assert F['cluster'] == ['P025', 'P025', 'P026', 'P026', 'P027', 'P027'] and len(set(image)) == 6 and set(image[4:]) == {'P027/1', 'P027/3'}         # image 2 of P027 was scored
    assert collections.Counter(W['cluster']) == dict(S03=3, S05=3) and not {V + 'S05/S05_nf5-002-p48.mat', drive0 := V + 'S03/S03_nf3-001-p00.mat', drive0.replace('p00', 'p01')} & set(W['test'])
    r, c = (np.linspace(0, n - 64, g).round().astype(int) for n, g in ((216, 7), (409, 14))); cover = collections.defaultdict(lambda: np.zeros((216, 409), int))
    for f in W['test'] + [drive0, V + 'S05/S05_nf5-002-p48.mat']:
        im, p = f[:-4].rsplit('-p', 1); i, j = divmod(int(p), 14); cover[im][r[i]:r[i] + 64, c[j]:c[j] + 64] += 1
    assert max(x.max() for x in cover.values()) == 1
    for s, b in (('F', F), ('V', W)):
        files, who = PT.test_files(s, str(root)); assert who == b['cluster'] and [hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in files] == b['sha256']
    with pytest.raises(FileExistsError, match='drawn once'):
        PT.main(args)
    sio.savemat(files[0], {'truth': np.ones((64, 64, 31))})
    with pytest.raises(ValueError, match='1 files changed'):
        PT.test_files('V', str(root))


def test_what_stops_the_new_draw(cubes):
    root, P, args = cubes; d = json.load(open(P('fresh')))
    open(P('fresh'), 'w').write(json.dumps(dict(d, drive=dict(d['drive'], test=[V + 'S05/S05_nf5-002-p97.mat']))))
    with pytest.raises(ValueError, match='list_sha256'):
        PT.main(args)
    more = d['flower']['test'] + ['MatFlower60/Test/P027/3_2.mat']; open(P('fresh'), 'w').write(json.dumps(dict(d, flower=dict(d['flower'], test=more), list_sha256=PT.M.list_sha(more + d['drive']['test']))))
    with pytest.raises(ValueError, match='fewer than 2 source images'):
        PT.main(args)
    open(P('fresh'), 'w').write(json.dumps(d))
    for f in (root / V / 'S05').glob('*.mat'):                                                                          # any three patches of the run now have the same content
        sio.savemat(f, {'truth': np.ones((64, 64, 31))})
    with pytest.raises(ValueError, match='content of another file'):
        PT.main(args)
    assert not os.path.exists(D6.TEST2)


# ----------------------------------------------------------------------------- the fields
def write_cubes(folder, n, seed, scale):
    """n cubes [16, 16, 31] with their own mean spectrum and smoothness."""
    rng = np.random.default_rng(seed); basis = np.cumsum(rng.normal(size=(8, 31)), 1); os.makedirs(folder); out = []
    for i in range(n):
        c = rng.normal(size=(16, 16, 8)) + scale * np.cumsum(rng.normal(size=(16, 1, 8)), 0); out.append(f'{folder}/G{i % 3:02d}_{seed}{i}ab-p{i:03d}.mat'); sio.savemat(out[-1], {'truth': (c @ basis).astype(np.float32)})
    return out


def test_the_pooled_prior_is_the_fit_of_the_union(tmp_path):
    files = [write_cubes(str(tmp_path / str(s)), 6, s, s) for s in (1, 2, 3)]; f = dict(kind=np.array('spatial_dct'), bins=PF.SM.radial_bins(16, 16), R=np.eye(31), s=3e-7, n_fit_files=6, seed=0)
    one = [dict(f, **dict(zip(('mu', 'C_bins'), fit_moments(map(load_cube, x), 16, 16, 31)))) for x in files]; p = PF.pool(one); mu, C = fit_moments(map(load_cube, sum(files, [])), 16, 16, 31)
    np.testing.assert_allclose(p['mu'], mu, atol=1e-13); np.testing.assert_allclose(p['C_bins'], C, atol=1e-11 * np.abs(C).max()); assert p['n_fit_files'] == 18
    assert np.abs(np.mean([q['C_bins'][0] for q in one], 0) - C[0]).max() > 1e-3 * np.abs(C[0]).max()                    # the spread of the mean spectra matters in bin 0
    for bad in (dict(n_fit_files=5), dict(s=1e-6), dict(R=np.eye(31)[::-1])):
        with pytest.raises(ValueError, match='differ'):
            PF.pool(one[:2] + [dict(one[2], **bad)])


@pytest.fixture
def world(fake_sensor_root, synthetic_prior, tmp_path, monkeypatch):
    """A small Phase 5 (flowers: the loader's cubes; HSI-Drive: a list) and the lists of fold 0. All fits with 8 of 10 cubes, two components."""
    root = fake_sensor_root; tmp = tmp_path; p6 = tmp / 'p6'; p6.mkdir(); R = load_sensor('device1', root)['R']; rel = lambda fs: [os.path.relpath(f, root) for f in fs]
    np.savez(tmp / 'lin.npz', mu=synthetic_prior['mu'], C=synthetic_prior['C'], s=3e-7, R=R)
    (tmp / 'config.json').write_text(json.dumps(dict(default_training_fields(file_sha256(str(tmp / 'lin.npz'))), P_y=50.0, devices={}, e2_demosaic=[0.0] * 30, n_files_P_y=1, created='now', prior_path='lin.npz')))
    for k, v in dict(CONFIG_PATH=str(tmp / 'config.json'), PRIOR=str(tmp / 'lin.npz'), N_FIT=8, K_MIX=2, RESTARTS=2).items():
        monkeypatch.setattr(PF, k, v)
    monkeypatch.setattr(PF, 'moments', lambda files, workers: tuple(map(np.stack, zip(*map(MF._moments, files)))))      # Phase 5's, without its pool of processes
    flowers = PF.training_files('F', root); n = len(flowers); monkeypatch.setattr(PF, 'N_TRAIN', n)
    sets = {s: write_cubes(str(tmp / s), n + 3, i, i) for i, s in enumerate(('V', 'O0'), 1)}
    lists = {s: dict(name=s, train=rel(f[:n]), val=rel(f[n:n + 1]), calibration=rel(f[n + 1:n + 2]), test=rel(f[n + 2:])) for s, f in sets.items()}
    (tmp / 'lists_V.json').write_text(json.dumps(lists['V'])); (p6 / 'lists_oral_f0.json').write_text(json.dumps(lists['O0']))
    monkeypatch.setattr(D6, 'ROOT6', str(p6)); monkeypatch.setattr(D6, 'RESULTS_ROOT', str(tmp)); monkeypatch.setitem(PF.N.LISTS, 'V', str(tmp / 'lists_V.json'))
    monkeypatch.setattr(PF.N, 'spatial', lambda d: (str(tmp / f'config_{d}.json'), str(tmp / f'prior_{d}.npz')))
    for s, files in (('F', flowers), ('V', sets['V'][:n])):
        np.savez(tmp / f'prior_{s}.npz', **PF.fit_spatial(files, root)); PF.write_config(str(tmp / f'config_{s}.json'), s, 0.01); WD.load_field(str(tmp / f'prior_{s}.npz'), 'cpu', first=True)
        np.savez(D6.mixture(s), train_list_sha256=PF.list_sha(files, root))
    return root, tmp, p6, lambda *a: PF.main([*a, '--fold', '0', '--data_root', root, '--device', 'cpu', '--workers', '1'])


def test_fields_and_joint_descriptions(world):
    root, tmp, p6, run = world; floor = lambda path: load_config(str(path))['s_floor01']; read = lambda version, q=None: json.load(open(D6.joint_file(version, 0, q)))
    with pytest.raises(FileNotFoundError):
        run('--what', 'joint', '--version', 'S')
    run('--what', 'oral'); run('--what', 'pooled'); assert floor(D6.spatial('O0')[0]) == 0.004 and [floor(D6.pilot_config(0, q)) for q in (0.01, 0.004)] == [0.01, 0.004] and not os.path.exists(D6.spatial('P0')[0])
    for what in ('oral', 'pooled'):
        with pytest.raises(FileExistsError):
            run('--what', what)
    # every file is accepted by what reads it, and the data set's estimate is the field's
    mix = FieldMixture(load_field_mixture(D6.mixture('O0')), 'cpu'); assert 1 <= mix.K <= 2 and load_prior(D6.spatial('P0')[1])['n_fit_files'] == 24
    train = D6.read_lists('O0')['train']; assert str(load_field_mixture(D6.mixture('O0'))['train_list_sha256']) == hashlib.sha256('\n'.join(train).encode()).hexdigest()
    base = load_config(str(tmp / 'config.json'))
    for w, cfg in (('O0', D6.spatial('O0')[0]), ('P0', D6.pilot_config(0, 0.004))):
        c = load_config(cfg); prior = D6.spatial(w)[1]; check_prior_file(c, prior); assert all(c[k] == base[k] for k in base if k not in ('prior_sha256', 'prior_path', 's_floor01', 'created')) and c['domain'] == D6.tag(w)
        ds = HFDSensorSim(root, 'test', c, setting=dict(mode='sequential', snr_db=30.0), prior_path=prior); ds.img_list = [os.path.join(root, f) for f in train[:2]]; b = ds.collate_fn([ds[0], ds[1]])
        H, off = guidance_operator(ds.R, ds.A); W = WD.wiener(WD.load_field(prior, 'cpu'), WD.FieldMeasurement(H, off, b['y'].double(), float(b['sigma'][0])))
        np.testing.assert_allclose(W.numpy(), b['x0_hat'].numpy(), atol=2e-6); assert float(b['s_post'].min()) >= 0.008 * (1 - 1e-6) and 'snap_U' not in load_prior(prior)
    # the joint descriptions
    run('--what', 'joint', '--version', 'S'); run('--what', 'joint', '--version', 'pilot'); S = read('S'); assert (S['name'], S['version'], S['fold']) == ('jointS_f0', 'S', 0)
    assert [(p['set'], p['world'], p['symmetry'], p['n_train'], floor(p['config'])) for p in S['parts']] == [('F', 'F', 'square', PF.N_TRAIN, .01), ('V', 'V', 'mirror', PF.N_TRAIN, .01), ('O0', 'O0', 'mirror', PF.N_TRAIN, .004)]
    for q in D6.PILOT_FLOORS:
        J = read('P', q); assert J['name'] == f'jointP_f0_floor{q:g}' and J['version'] == 'P' and [p['set'] for p in J['parts']] == ['F', 'V', 'O0'] and {floor(p['config']) for p in J['parts']} == {q}
        assert {(p['world'], p['config'], p['prior']) for p in J['parts']} == {('P0', D6.pilot_config(0, q), D6.spatial('P0')[1])} and [p['symmetry'] for p in J['parts']] == ['square', 'mirror', 'mirror']
    for p in S['parts'] + J['parts']:
        assert p['sha256'] == dict(config=file_sha256(p['config']), prior=file_sha256(p['prior']), basis=file_sha256(WD.basis_file(p['prior'])), file_lists=p['file_lists'] and file_sha256(p['file_lists']))
        assert (p['file_lists'] is None) == (p['set'] == 'F') and os.path.isabs(p['config'])
    # the final pooled config waits for the pilot's winner, and version P for the config
    for args in (('--what', 'pooled_config'), ('--what', 'joint', '--version', 'P')):
        with pytest.raises(FileNotFoundError):
            run(*args)
    (p6 / 'floor_pilot.json').write_text('{"winner": 0.02}')
    with pytest.raises(ValueError, match='the winner 0.02 is none of'):
        run('--what', 'pooled_config')
    (p6 / 'floor_pilot.json').write_text('{"winner": 0.004}'); run('--what', 'pooled_config'); run('--what', 'joint', '--version', 'P'); J = read('P'); assert J['name'] == 'jointP_f0'
    assert {p['config'] for p in J['parts']} == {D6.spatial('P0')[0]} and floor(D6.spatial('P0')[0]) == 0.004
    with pytest.raises(FileExistsError):
        run('--what', 'joint', '--version', 'P')


def test_what_stops_a_joint_description(world):
    root, tmp, p6, run = world; run('--what', 'oral'); cfg, prior = D6.spatial('O0'); good = open(cfg).read(); S = D6.joint_file('S', 0)

    def refused(match):
        with pytest.raises(ValueError, match=match):
            run('--what', 'joint', '--version', 'S')
        assert not os.path.exists(S)
    open(cfg, 'w').write(json.dumps(dict(json.loads(good), s_floor01=0.01))); refused('floor 0.01, expected 0.004'); open(cfg, 'w').write(good)
    d = json.load(open(D6.lists('O0'))); open(D6.lists('O0'), 'w').write(json.dumps(dict(d, train=d['train'][::-1]))); refused('fitted on other patches')
    open(D6.lists('O0'), 'w').write(json.dumps(dict(d, train=d['train'][1:]))); refused('training patches, expected'); open(D6.lists('O0'), 'w').write(json.dumps(d))
    b = dict(np.load(WD.basis_file(prior))); np.savez(WD.basis_file(prior), **dict(b, prior_sha256='x')); refused('belongs to another prior')
    with pytest.raises(SystemExit):
        run('--what', 'joint')
    with pytest.raises(SystemExit):
        run('--what', 'oral', '--version', 'S')


def test_the_basis_is_written_once(world, monkeypatch):
    root, tmp, p6, run = world; run('--what', 'oral'); prior = D6.spatial('O0')[1]; before = open(WD.basis_file(prior), 'rb').read(); f = WD.load_field(prior, 'cpu', first=True)
    assert open(WD.basis_file(prior), 'rb').read() == before and torch.equal(f.U, WD.load_field(prior, 'cpu').U)
