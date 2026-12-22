"""Phase 5: fresh test cubes, drawn from file names before any method is run on them.

The 50 + 50 test cubes have been compared since Phase 3, and every flower one shares its source image with a monitoring cube. This draws
  flower  one patch per class of MatFlower60/{Train,Test}/P025 ... P100: a random source image of the class, then a random patch of it. The loader's file cap
          keeps these 76 classes out of every split;
  drive   100 patches of HSI-Drive's 12 test recording runs that are in no list and share no pixel with a listed patch or with each other. The dataset has no
          unused run, so the RUNS have been compared before; only the patches are new.
Nothing but the chosen cubes is opened, and those only for shape, finite values and max > min. The json is written once; an existing one is refused.
Scoring code reads it with load_fresh(), which checks every sha256.

    python scripts/sensor/make_fresh_test_cubes.py
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time

import numpy as np
import scipy.io as sio

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.HFD_dataset import HFD_data  # noqa: E402
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, SUBSET, file_sha256, git_head  # noqa: E402
from scripts.paired_stats import source_image  # noqa: E402
from scripts.sensor.make_drive_domain import GRID, PATCH  # noqa: E402

FRESH = os.path.join(SENSOR_DIR, 'lists_fresh_test.json')
LISTS = [os.path.join(SENSOR_DIR, f'lists_{d}.json') for d in ('drive', 'flower_drive')]
WARM_START = os.path.join(REPO, 'docs', 'analysis', 'warm_start', 'hfd_2d', 'testsets.json')      # an October analysis of a legacy model scored these
FIRST_CLASS, N_DRIVE, DRIVE_IMAGE, SHAPE = 'P025', 100, (216, 409), (64, 64, 31)
MAT_HEADER = 128                                 # bytes of a .mat file's text header; it holds the time of writing
RULE = dict(
    flower='MatFlower60/{Train,Test}, classes P025 ... P100, one patch per class: numpy default_rng(seed) takes a source image (file name before the underscore, '
           'Train and Test pooled, every image equally likely), then one of its patches (equally likely). Left out: every source image with a file in the '
           'training, monitoring, calibration, gate or test lists or in docs/analysis/warm_start/hfd_2d/testsets.json.',
    drive='HSI-Drive patches (make_drive_domain.py: 7 x 14 grid, at most 1 % clipped) of the 12 test runs, default_rng(seed): equally many per run, the runs that '
          'get one more are drawn; inside a run its images in random order, one random patch each, round after round. Left out: patches that share a pixel with '
          'a listed patch or with one already chosen.')


def norm(path):
    """The path relative to the data root, from any root: '<anything>/MatFlower60/...' or '<anything>/HSI-Drive/patches31/...'."""
    p = path.replace(os.sep, '/')
    for key, pre in (('MatFlower60/', ''), ('HSI-Drive/', '../')):
        if key in p:
            return pre + key + p.split(key, 1)[1]
    return os.path.normpath(p)


def tree(root, sub):
    """Relative paths of the .mat files below root/sub (two levels: folder / file), sorted."""
    top = os.path.join(root, sub)
    return sorted(norm(os.path.join(top, d, f)) for d in os.listdir(top) if os.path.isdir(os.path.join(top, d))
                  for f in os.listdir(os.path.join(top, d)) if f.endswith('.mat'))


def flower_key(path):
    """'MatFlower60/Train/P025/100_2.mat' -> ('P025', '100')"""
    return tuple(source_image(path).split('/'))


def drive_key(path):
    """'.../S04/S04_nf3123-149-p81.mat' -> ('S04', 'nf3123-149', 81)"""
    m = re.fullmatch(r'(S\d+)_(.+)-p(\d+)\.mat', os.path.basename(path))
    return m[1], m[2], int(m[3])


def listed_files(data_root, lists=LISTS, subset=SUBSET, warm_start=WARM_START):
    """{list name: set of relative paths} of everything that was trained on, monitored, calibrated on or scored."""
    out = {f'loader_{s}': HFD_data(data_root, train_mode='image', split=s, data_format='image', R_n=1).img_list for s in ('train', 'test')}
    for path in lists:
        with open(path) as f:
            d = json.load(f)
        out.update({f'{d["name"]}_{k}': d[k] for k in ('train', 'val', 'calibration', 'test')})
    with open(subset) as f:
        d = json.load(f)
    out['gate'] = d['files'] + d['ddpm1000_subset']
    with open(warm_start) as f:
        d = json.load(f)
    out['warm_start'] = d['primary'] + d['secondary']
    return {k: {norm(f) for f in v} for k, v in out.items()}


def draw_flowers(files, listed, rng):
    """One path per class of files: a random image without a listed file, then a random patch of it."""
    by, closed = collections.defaultdict(lambda: collections.defaultdict(list)), {flower_key(f) for f in listed if 'MatFlower60/' in f}
    for f in sorted(files):
        c, im = flower_key(f)
        if (c, im) not in closed:
            by[c][im].append(f)
    out = []
    for c in sorted(by):
        ims = sorted(by[c]); ps = by[c][ims[rng.integers(len(ims))]]
        out.append(ps[rng.integers(len(ps))])
    return out


def overlap(p, q, image=DRIVE_IMAGE):
    """Whether two patches of one HSI-Drive image, given by their grid positions, share a pixel."""
    r, c = (np.linspace(0, n - PATCH, g).round().astype(int) for n, g in zip(image, GRID))
    return bool(abs(r[p // GRID[1]] - r[q // GRID[1]]) < PATCH and abs(c[p % GRID[1]] - c[q % GRID[1]]) < PATCH)


def draw_drive(files, listed, n, rng):
    """n paths of files, spread evenly over the runs and inside a run over the images; no pixel shared with a listed patch or another chosen one."""
    taken, by = collections.defaultdict(list), collections.defaultdict(lambda: collections.defaultdict(list))
    for f in listed:
        if 'patches31/' in f:
            r, im, p = drive_key(f); taken[r, im].append(p)
    path = {drive_key(f): f for f in files}
    for r, im, p in sorted(path):
        if not any(overlap(p, q) for q in taken[r, im]):
            by[r][im].append(p)
    runs = sorted({k[0] for k in path}); quota = {r: n // len(runs) for r in runs}
    for i in rng.permutation(len(runs))[:n % len(runs)]:
        quota[runs[i]] += 1
    out = []
    for r in runs:
        free = by[r]; ims = [sorted(free)[i] for i in rng.permutation(len(free))]; left = quota[r]
        while left:
            live = [im for im in ims if free[im]][:left]
            if not live:
                raise ValueError(f'{r}: {left} of {quota[r]} patches cannot be placed without shared pixels')
            for im in live:
                p = free[im][rng.integers(len(free[im]))]; out.append(path[r, im, p]); left -= 1
                free[im] = [q for q in free[im] if not overlap(p, q)]
    return sorted(out)


def body_sha(path):
    """sha256 without the .mat text header: equal for two copies of a cube that were saved at different times."""
    with open(path, 'rb') as f:
        f.seek(MAT_HEADER)
        return hashlib.sha256(f.read()).hexdigest()


def duplicates(chosen, others, data_root):
    """(pairs of a chosen patch and another file with the same content, number of other files compared). Equal content has equal size, so only those are read."""
    full = lambda f: os.path.join(data_root, f)
    size = collections.defaultdict(list)
    for f in chosen:
        size[os.path.getsize(full(f))].append(f)
    same = [f for f in sorted(set(others) - set(chosen)) if os.path.getsize(full(f)) in size]
    sha = collections.defaultdict(list)
    for f in list(chosen) + same:
        sha[body_sha(full(f))].append(f)
    return [v for v in sha.values() if len(v) > 1], len(same)


def same_day(data_root, classes, listed_classes):
    """{class: minutes} from a scene of the class to the closest scene of a listed class on the same day, by the recording times in MatScenes60's file names,
    and the number of scene names found in two classes. The flower patches carry no recording time, so this is known per class only."""
    at, name = collections.defaultdict(list), collections.defaultdict(set)
    for s in ('Train', 'Test'):
        for f in tree(data_root, f'MatScenes60/{s}'):
            c, b = f.split('/')[-2:]; m = re.match(r'(\d{4}-\d\d-\d\d)-(\d\d)(\d\d)_', b); name[b].add(c)
            if m:
                at[c].append((m[1], 60 * int(m[2]) + int(m[3])))
    near = {c: min((abs(t - u), k) for k in listed_classes for e, u in at[k] for d, t in at[c] if d == e) for c in classes
            if {d for d, _ in at[c]} & {d for k in listed_classes for d, _ in at[k]}}
    return {c: dict(minutes=v, listed_class=k) for c, (v, k) in near.items()}, sum(len(v) > 1 for v in name.values())


def check_cube(path):
    x = np.asarray(sio.loadmat(path)['truth'])
    if x.shape != SHAPE or not np.isfinite(x).all() or not x.max() > x.min():
        raise ValueError(f'{path}: shape {x.shape}, or not finite, or constant')


def list_sha(files):
    """sha256 of the paths, one per line, flowers before HSI-Drive: identifies the draw whatever else the json holds."""
    return hashlib.sha256(''.join(f + '\n' for f in files).encode()).hexdigest()


def load_fresh(dom, path=FRESH, data_root=DATA_ROOT, verify=True):
    """Dataset 'F' or 'V' -> (absolute paths, cluster keys: class or run). verify: refuse files or a list that changed since the draw."""
    with open(path) as f:
        d = json.load(f)
    if list_sha(d['flower']['test'] + d['drive']['test']) != d['list_sha256']:
        raise ValueError(f'{path}: the paths do not match list_sha256')
    b = d[dict(F='flower', V='drive')[dom]]; files = [os.path.normpath(os.path.join(data_root, f)) for f in b['test']]
    bad = [f for f, s in zip(files, b['sha256']) if file_sha256(f) != s] if verify else []
    if bad:
        raise ValueError(f'{len(bad)} files changed since the draw, e.g. {bad[0]}')
    return files, b['cluster']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data_root', default=DATA_ROOT); ap.add_argument('--out', default=FRESH); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_drive', type=int, default=N_DRIVE); ap.add_argument('--lists', nargs='+', default=LISTS)
    ap.add_argument('--subset', default=SUBSET); ap.add_argument('--warm_start', default=WARM_START)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the fresh test cubes are drawn once')
    by_list = listed_files(a.data_root, a.lists, a.subset, a.warm_start); listed = set().union(*by_list.values())

    flowers = [f for s in ('Train', 'Test') for f in tree(a.data_root, f'MatFlower60/{s}')]
    pool = [f for f in flowers if flower_key(f)[0] >= FIRST_CLASS]
    trained = {flower_key(f)[0] for k, v in by_list.items() if k != 'warm_start' for f in v if 'MatFlower60/' in f}
    if trained & {flower_key(f)[0] for f in pool}:
        raise ValueError(f'classes from {FIRST_CLASS} on are in the lists: {sorted(trained & {flower_key(f)[0] for f in pool})}')
    F = draw_flowers(pool, listed, np.random.default_rng(a.seed))

    with open(a.lists[0]) as f:
        dom = json.load(f)
    test_runs = {r['run'] for r in dom['runs']['test']}; patches = tree(a.data_root, '../HSI-Drive/patches31')
    if len(patches) != dom['n_patches_kept'] or any(drive_key(f)[0] in test_runs for k in ('train', 'val', 'calibration') for f in dom[k]):
        raise ValueError('the patch folder does not hold the patches that were kept, or a test run is in the training or monitoring lists')
    pool_v = [f for f in patches if drive_key(f)[0] in test_runs]
    V = draw_drive(pool_v, listed, a.n_drive, np.random.default_rng(a.seed))

    chosen = F + V
    if len(set(chosen)) != len(chosen) or set(chosen) & listed:
        raise ValueError('a chosen patch is chosen twice or is in a list')
    old_test = set().union(*(v for k, v in by_list.items() if k.endswith('_test') and k != 'loader_test'))
    # against every patch of the listed classes, listed or not, and every listed HSI-Drive patch; the old test cubes stay closed, only their sizes are read
    dup, n_same = duplicates(chosen, ({f for f in flowers if flower_key(f)[0] < FIRST_CLASS} | listed) - old_test, a.data_root)
    size = lambda f: os.path.getsize(os.path.join(a.data_root, f))
    sizes = set(map(size, chosen)); n_closed = sum(size(f) in sizes for f in old_test)
    if dup:
        raise ValueError(f'a chosen patch has the content of another file: {dup}')
    for f in chosen:
        check_cube(os.path.join(a.data_root, f))
    near, shared = same_day(a.data_root, sorted({flower_key(f)[0] for f in F}), sorted(trained))

    def block(files, key):
        ck = [key(f)[0] for f in files]
        if len({(c, source_image(f)) for c, f in zip(ck, files)}) != len(set(ck)):
            raise ValueError('paired_stats.source_image splits a class or run into several clusters')
        return dict(test=files, cluster=ck, sha256=[file_sha256(os.path.join(a.data_root, f)) for f in files])
    images = lambda files, key: len({key(f)[:2] for f in files})
    seen = {drive_key(f)[:2] for f in listed if 'patches31/' in f}
    rec = dict(name='fresh_test', seed=a.seed, rule=RULE, paths='relative to HFD_DATA_ROOT', list_sha256=list_sha(chosen),
               list_sha256_of="the paths, one per line ('\\n' after each), flower then drive", git_head=git_head(),
               script_sha256=file_sha256(os.path.abspath(__file__)), created=time.strftime('%Y-%m-%dT%H:%M:%S'),
               counts=dict(flower=dict(cubes=len(F), classes=len({flower_key(f)[0] for f in F}), pool_files=len(pool), pool_images=images(pool, flower_key),
                                       from_folder=dict(collections.Counter(f.split('/')[1] for f in F))),
                           drive=dict(cubes=len(V), runs=len({drive_key(f)[0] for f in V}), images=images(V, drive_key), pool_images=images(pool_v, drive_key),
                                      pool_files=len(pool_v), pool_files_unlisted=len(set(pool_v) - listed),
                                      per_run=dict(collections.Counter(drive_key(f)[0] for f in V)),
                                      cubes_of_images_with_a_listed_patch=sum(drive_key(f)[:2] in seen for f in V))),
               listed={k: len(v) for k, v in by_list.items()},
               checks=dict(loaded=len(chosen), shape=SHAPE, files_of_equal_size_compared=n_same, equal_content=0,
                           old_test_cubes_of_equal_size_not_opened=n_closed, scene_names_in_two_classes=shared, scene_near_listed_class=near),
               flower=block(F, flower_key), drive=block(V, drive_key))
    with open(a.out, 'x') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ('list_sha256', 'counts', 'listed', 'checks')}, indent=1)); print(f'wrote {a.out} (sha256 {file_sha256(a.out)})')


if __name__ == '__main__':
    main()
