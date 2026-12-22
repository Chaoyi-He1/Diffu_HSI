"""Phase 5: the draw of the fresh test cubes (scripts/sensor/make_fresh_test_cubes.py) and the committed list."""
import collections
import hashlib
import json
import os
import shutil

import numpy as np
import pytest
import scipy.io as sio

from data_loader.warmstart_paths import SUBSET
from scripts.paired_stats import source_image
from scripts.sensor import make_drive_domain as MD
from scripts.sensor import make_fresh_test_cubes as M

needs_list = pytest.mark.skipif(not os.path.exists(M.FRESH), reason='the list has not been drawn')


def pixel_masks():
    """[98, 216 * 409]: the pixels of every grid position, read off a cube whose pixel values are their own numbers."""
    ids = np.arange(216 * 409, dtype=np.float64).reshape(1, 216, 409)
    out = np.zeros((98, 216 * 409), np.float32)
    for pos, p in MD.patches(ids / 25):              # / 25: below the clipping level
        out[pos, np.rint(p * 25).astype(int).ravel()] = 1
    assert (out.sum(1) == 64 * 64).all()
    return out


def test_overlap_is_shared_pixels():
    m = pixel_masks(); shared = m @ m.T > 0
    assert 98 < shared.sum() < 98 ** 2
    np.testing.assert_array_equal([[M.overlap(p, q) for q in range(98)] for p in range(98)], shared)


def test_flower_draw_is_uniform_over_images_then_patches_and_leaves_listed_images_out():
    """Class P030 has one image with 1 patch and one with 9, spread over Train and Test; image 7 has a listed file, so its sibling may not be drawn either."""
    files = ['MatFlower60/Train/P030/1_1.mat'] + [f'MatFlower60/{"Test" if k % 3 else "Train"}/P030/2_{k}.mat' for k in range(1, 10)]
    files += ['MatFlower60/Train/P030/7_1.mat', 'MatFlower60/Test/P030/7_2.mat', 'MatFlower60/Test/P031/7_2.mat']
    n = 4000; got = collections.Counter()
    for s in range(n):
        a, b = M.draw_flowers(files, {'MatFlower60/Train/P030/7_1.mat'}, np.random.default_rng(s)); got[a] += 1
        assert b == 'MatFlower60/Test/P031/7_2.mat'                   # the same image number in another class is another image
    sd = lambda p: 5 * np.sqrt(n * p * (1 - p))
    assert abs(got[files[0]] - n / 2) < sd(.5) and all(abs(got[f] - n / 18) < sd(1 / 18) for f in files[1:10]) and len(got) == 10


def test_drive_draw_is_even_and_shares_no_pixel():
    """Independent of overlap(): the pixels of all listed and drawn patches of an image are added up and none is covered twice."""
    name = 'S{:02d}/S{:02d}_nf1-{:03d}-p{:02d}.mat'; pre = '../HSI-Drive/patches31/'; m = pixel_masks()
    n_img = {0: 2, 1: 5, 2: 11}; files = [pre + name.format(r, r, i, p) for r in n_img for i in range(n_img[r]) for p in range(98) if (p + i) % 7]
    listed = {pre + name.format(0, 0, 0, 5), pre + name.format(0, 0, 0, 40), pre + name.format(1, 1, 3, 50), 'MatFlower60/Train/P001/1_1.mat'}
    extra = collections.Counter()
    for seed in range(20):
        got = M.draw_drive(files, listed, 25, np.random.default_rng(seed)); assert got == M.draw_drive(files, listed, 25, np.random.default_rng(seed))
        assert len(set(got)) == 25 and set(got) <= set(files) - listed
        per_run = collections.Counter(M.drive_key(f)[0] for f in got); assert sorted(per_run.values()) == [8, 8, 9]; extra[max(per_run, key=per_run.get)] += 1
        cover = collections.defaultdict(float); per_img = collections.Counter(M.drive_key(f)[:2] for f in got)
        for f in got + [f for f in listed if 'patches31' in f]:
            r, i, p = M.drive_key(f); cover[r, i] = cover[r, i] + m[p]
        assert max(c.max() for c in cover.values()) == 1
        for r, k in n_img.items():
            c = [per_img[f'S{r:02d}', f'nf1-{i:03d}'] for i in range(k)]; assert max(c) - min(c) <= 1       # S02 has 11 images for 8 or 9 patches: one each
    assert len(extra) == 3
    with pytest.raises(ValueError, match='S00: .* cannot be placed'):
        M.draw_drive(files, listed, 120, np.random.default_rng(0))


def test_duplicates_are_found_whatever_the_header_says(tmp_path):
    x = np.random.default_rng(0).uniform(size=(64, 64, 31)).astype(np.float32); y = x.copy(); y[0, 0, 0] += .5
    for n, v in dict(a=x, b=x, c=y).items():
        sio.savemat(tmp_path / f'{n}.mat', {'truth': v})
    raw = bytearray((tmp_path / 'b.mat').read_bytes()); raw[40:60] = b'another time of day.'; (tmp_path / 'b.mat').write_bytes(raw)
    (tmp_path / 'd.mat').write_bytes(b'short')
    assert hashlib.sha256(raw).hexdigest() != hashlib.sha256((tmp_path / 'a.mat').read_bytes()).hexdigest()
    assert M.duplicates(['a.mat'], ['b.mat', 'c.mat', 'd.mat', 'a.mat'], str(tmp_path)) == ([['a.mat', 'b.mat']], 2)
    assert M.duplicates(['a.mat'], ['c.mat', 'd.mat'], str(tmp_path)) == ([], 1)


@pytest.fixture
def small(fake_sensor_root, tmp_path, monkeypatch):
    """A data root with the fake flower classes P022-P024 (the loader's split), three fresh classes, two test runs, one training run and scene names."""
    root = tmp_path / 'data' / 'HFD'; shutil.copytree(fake_sensor_root, root); rng = np.random.default_rng(0)

    class Capped(M.HFD_data):                    # the real loader's cap of 10,000 files ends in P024; this small root needs the same end
        def __init__(self, *a, **k):
            super().__init__(*a, **k); self.img_list = [f for f in self.img_list if f.split('/')[-2] < 'P025']
    monkeypatch.setattr(M, 'HFD_data', Capped)

    def cube(*parts):
        f = root.joinpath(*parts); f.parent.mkdir(parents=True, exist_ok=True); sio.savemat(f, {'truth': rng.uniform(size=(64, 64, 31)).astype(np.float32)})
    for c, s, n in (('P025', 'Train', '1_1'), ('P025', 'Test', '1_2'), ('P026', 'Train', '1_1'), ('P026', 'Train', '2_1'), ('P027', 'Test', '4_1')):
        cube('MatFlower60', s, c, n + '.mat')
    for r, i, p in [(r, i, p) for r in (3, 5) for i in (1, 2) for p in (0, 1, 48, 97)] + [(8, 1, 0)]:
        cube('..', 'HSI-Drive', 'patches31', f'S{r:02d}', f'S{r:02d}_nf{r}-{i:03d}-p{p:02d}.mat')
    for c, t in (('P022', '2019-04-17-1035'), ('P025', '2019-04-17-1041'), ('P026', '2019-04-18-1041')):
        cube('MatScenes60', 'Train', c, t + '_I99.9.mat')
    (root / 'MatScenes60' / 'Test').mkdir()
    v = '../HSI-Drive/patches31/'; empty = dict(val=[], calibration=[])
    drive = dict(name='drive', train=[v + 'S08/S08_nf8-001-p00.mat'], test=[v + 'S03/S03_nf3-001-p00.mat'], n_patches_kept=17,
                 runs=dict(test=[dict(run='S03'), dict(run='S05')]), **empty)
    js = dict(drive=drive, both=dict(name='both', train=[], test=[], **empty), gate=dict(files=[], ddpm1000_subset=[]),
              warm=dict(primary=['/old root/HFD100 Mat dataset/MatFlower60/Train/P026/1_1.mat'], secondary=[]))
    for k, d in js.items():
        (tmp_path / f'{k}.json').write_text(json.dumps(d))
    P = lambda k: str(tmp_path / f'{k}.json')
    return root, P, ['--data_root', str(root), '--out', P('out'), '--n_drive', '5', '--lists', P('drive'), P('both'), '--subset', P('gate'), '--warm_start', P('warm')]


def test_the_script_end_to_end(small):
    root, P, args = small
    M.main(args)
    d = json.load(open(P('out'))); F, V = d['flower'], d['drive']
    assert F['cluster'] == ['P025', 'P026', 'P027'] and F['test'][1:] == ['MatFlower60/Train/P026/2_1.mat', 'MatFlower60/Test/P027/4_1.mat']
    assert collections.Counter(V['cluster']) in ({'S03': 2, 'S05': 3}, {'S03': 3, 'S05': 2})
    assert not any(f.endswith(('nf3-001-p00.mat', 'nf3-001-p01.mat')) for f in V['test'])          # the listed patch and its overlapping neighbour
    for b in (F, V):
        assert b['sha256'] == [hashlib.sha256((root / f).read_bytes()).hexdigest() for f in b['test']]
    assert d['list_sha256'] == hashlib.sha256(('\n'.join(F['test'] + V['test']) + '\n').encode()).hexdigest()
    assert d['checks']['scene_near_listed_class'] == {'P025': dict(minutes=6, listed_class='P022')} and d['checks']['scene_names_in_two_classes'] == 0
    assert d['checks']['files_of_equal_size_compared'] == 2                                        # S08's patch and the warm-start file
    assert d['checks']['old_test_cubes_of_equal_size_not_opened'] == 1
    files, cl = M.load_fresh('V', P('out'), str(root)); assert cl == V['cluster'] and all(map(os.path.exists, files))
    before = open(P('out')).read()
    with pytest.raises(FileExistsError, match='drawn once'):
        M.main(args)
    assert open(P('out')).read() == before
    sio.savemat(files[0], {'truth': np.ones((64, 64, 31))})
    with pytest.raises(ValueError, match='1 files changed'):
        M.load_fresh('V', P('out'), str(root))
    d['flower']['test'][0] = d['flower']['test'][1]; open(P('out'), 'w').write(json.dumps(d))
    with pytest.raises(ValueError, match='list_sha256'):
        M.load_fresh('F', P('out'), str(root), verify=False)


@pytest.mark.parametrize('cube', [np.ones((64, 64, 31)), np.full((64, 64, 31), np.nan), np.random.default_rng(0).uniform(size=(64, 64, 30))])
def test_a_bad_cube_stops_the_draw(small, cube):
    root, P, args = small
    sio.savemat(root / 'MatFlower60/Test/P027/4_1.mat', {'truth': cube})
    with pytest.raises(ValueError, match='4_1.mat'):
        M.main(args)
    assert not os.path.exists(P('out'))


def test_a_copy_of_a_training_cube_and_a_listed_class_stop_the_draw(small):
    root, P, args = small
    shutil.copy(root / '../HSI-Drive/patches31/S08/S08_nf8-001-p00.mat', root / 'MatFlower60/Test/P027/4_1.mat')
    with pytest.raises(ValueError, match='content of another file'):
        M.main(args)
    g = json.load(open(P('gate'))); g['files'] = ['MatFlower60/Train/P026/1_1.mat']; open(P('gate'), 'w').write(json.dumps(g))
    with pytest.raises(ValueError, match="in the lists: \\['P026'\\]"):
        M.main(args)
    assert not os.path.exists(P('out'))


@needs_list
def test_the_committed_list_is_disjoint_from_every_other_list():
    """From names alone, with the lists read here and not by the script."""
    d = json.load(open(M.FRESH)); F, V = d['flower']['test'], d['drive']['test']; assert len(set(F + V)) == 176
    old = [f for p in M.LISTS for k in ('train', 'val', 'calibration', 'test') for f in json.load(open(p))[k]] + json.load(open(SUBSET))['files']
    w = json.load(open(M.WARM_START)); images = {source_image(f) for f in old + w['primary'] + w['secondary']}
    assert not {source_image(f) for f in F} & images and not {f.split('/')[2] for f in F} & {f.split('/')[2] for f in old if f.startswith('Mat')}
    assert [f.split('/')[2] for f in F] == [f'P{k:03d}' for k in range(25, 101)] == d['flower']['cluster']
    assert not {os.path.basename(f) for f in V} & {os.path.basename(f) for f in old}
    L = json.load(open(M.LISTS[0])); runs = {r['run'] for r in L['runs']['test']}
    assert set(d['drive']['cluster']) == runs and set(collections.Counter(d['drive']['cluster']).values()) == {8, 9}
    assert not {source_image(f) for f in V} & {source_image(f) for k in ('train', 'val', 'calibration') for f in L[k]}
    m, cover = pixel_masks(), {}
    for f in V + L['test']:
        im, p = os.path.basename(f)[:-4].rsplit('-p', 1); cover[im] = cover.get(im, 0) + m[int(p)]
    assert max(c.max() for c in cover.values()) == 1
    for b in (d['flower'], d['drive']):                      # paired_stats' cluster key: one to one with class or run
        k = [source_image(f) for f in b['test']]; assert len(set(zip(k, b['cluster']))) == len(set(k)) == len(set(b['cluster']))
    assert [source_image(f) for f in V] == [f'{r}/{r}' for r in d['drive']['cluster']]


@needs_list
@pytest.mark.dataset
def test_the_committed_files_are_unchanged(data_root):
    assert [len(M.load_fresh(k, data_root=data_root)[0]) for k in 'FV'] == [76, 100]
