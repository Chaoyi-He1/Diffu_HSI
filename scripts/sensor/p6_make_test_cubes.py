"""Phase 6: new test cubes of flowers and HSI-Drive (spec 2026-12-23 one-model-three-datasets, section 4), and the one reader of every test list of Phase 6.

Those of Phase 5 (lists_fresh_test.json) have been scored. This draws, with the functions of make_fresh_test_cubes.py, from file names and before any method runs:
  flower  two patches per class of MatFlower60/{Train,Test}/P025 ... P100, from two source images that no list holds, the Phase 5 one included;
  drive   100 patches of HSI-Drive's 12 test recording runs that share no pixel with a listed patch, a patch of the Phase 5 list or each other.
They are other patches of the same classes and the same runs, not an independent sample. Nothing but the chosen cubes is opened, and those only for shape, finite values, max > min
and their hash. The json has the format of the Phase 5 list ('cluster': class / run), is written once, and an existing one is refused. --dry_run stops after the draw by name.

    python scripts/sensor/p6_make_test_cubes.py --dry_run
    python scripts/sensor/p6_make_test_cubes.py
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.warmstart_paths import DATA_ROOT, SUBSET, file_sha256, git_head  # noqa: E402
from scripts.sensor import make_fresh_test_cubes as M  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402

PER_CLASS, N_DRIVE = 2, 100
RULE = dict(
    flower='make_fresh_test_cubes.draw_flowers twice with one numpy default_rng(seed): one patch per class P025 ... P100, then a second one with the first draw closed as well. '
           'Left out: every source image with a file in any list, in docs/analysis/warm_start/hfd_2d/testsets.json or in lists_fresh_test.json.',
    drive='make_fresh_test_cubes.draw_drive with default_rng(seed) on the 12 test runs. Left out: patches that share a pixel with a patch of any list or of lists_fresh_test.json, '
          'or with one already chosen.')


def draw(data_root, seed, lists, subset, warm_start, fresh, n_drive):
    """By name: dict(F, V: the chosen paths; pool_f, pool_v, flowers: what they were chosen from; by_list: everything they had to avoid; trained: the listed classes)."""
    by_list = M.listed_files(data_root, lists, subset, warm_start)
    with open(fresh) as f:
        old = json.load(f)
    if M.list_sha(old['flower']['test'] + old['drive']['test']) != old['list_sha256']:
        raise ValueError(f'{fresh}: the paths do not match list_sha256')
    scored = {M.norm(f) for f in old['flower']['test'] + old['drive']['test']}
    flowers = [f for s in ('Train', 'Test') for f in M.tree(data_root, f'MatFlower60/{s}')]; pool_f = [f for f in flowers if M.flower_key(f)[0] >= M.FIRST_CLASS]
    trained = {M.flower_key(f)[0] for k, v in by_list.items() if k != 'warm_start' for f in v if 'MatFlower60/' in f}; classes = sorted({M.flower_key(f)[0] for f in pool_f})
    if trained & set(classes):
        raise ValueError(f'classes from {M.FIRST_CLASS} on are in the lists: {sorted(trained & set(classes))}')
    with open(lists[0]) as f:
        dom = json.load(f)
    runs = {r['run'] for r in dom['runs']['test']}; patches = M.tree(data_root, '../HSI-Drive/patches31')
    if len(patches) != dom['n_patches_kept'] or any(M.drive_key(f)[0] in runs for k in ('train', 'val', 'calibration') for f in dom[k]):
        raise ValueError('the patch folder does not hold the patches that were kept, or a test run is in the training or monitoring lists')
    pool_v = [f for f in patches if M.drive_key(f)[0] in runs]
    if not scored <= set(pool_f) | set(pool_v):
        raise ValueError(f'{fresh} names patches that are not in the folders')
    by_list['fresh_test'] = scored; listed = set().union(*by_list.values())

    rng, turns = np.random.default_rng(seed), []
    for _ in range(PER_CLASS):
        turns.append(M.draw_flowers(pool_f, listed.union(*turns), rng))
    if any([M.flower_key(f)[0] for f in t] != classes for t in turns):
        raise ValueError(f'a class has fewer than {PER_CLASS} source images that no list holds')
    F = [f for of_class in zip(*turns) for f in of_class]; V = M.draw_drive(pool_v, listed, n_drive, np.random.default_rng(seed)); chosen = F + V
    closed = {M.flower_key(f) for f in listed if 'MatFlower60/' in f}; taken = collections.defaultdict(list)
    for r, im, p in (M.drive_key(f) for f in listed if 'patches31/' in f):
        taken[r, im].append(p)
    shares = [f for i, f in enumerate(V) for r, im, p in [M.drive_key(f)] if any(M.overlap(p, q) for q in taken[r, im] + [M.drive_key(g)[2] for g in V[:i] if M.drive_key(g)[:2] == (r, im)])]
    if len(set(chosen)) != len(chosen) or set(chosen) & listed or {M.flower_key(f) for f in F} & closed or len({M.flower_key(f) for f in F}) != len(F) or shares or {M.drive_key(f)[0] for f in V} != runs:
        raise ValueError('a chosen patch is chosen twice, is in a list, shares its source image (flowers) or a pixel (HSI-Drive) with a listed or a chosen one, or a run has none')
    return dict(F=F, V=V, pool_f=pool_f, pool_v=pool_v, flowers=flowers, by_list=by_list, listed=listed, trained=trained)


def counts_of(d):
    images = lambda files, key: len({key(f)[:2] for f in files}); seen = {M.drive_key(f)[:2] for f in d['listed'] if 'patches31/' in f}; F, V = d['F'], d['V']
    return dict(flower=dict(cubes=len(F), classes=len({M.flower_key(f)[0] for f in F}), images=images(F, M.flower_key), pool_files=len(d['pool_f']), pool_images=images(d['pool_f'], M.flower_key),
                            from_folder=dict(sorted(collections.Counter(f.split('/')[1] for f in F).items()))),
                drive=dict(cubes=len(V), runs=len({M.drive_key(f)[0] for f in V}), images=images(V, M.drive_key), pool_images=images(d['pool_v'], M.drive_key), pool_files=len(d['pool_v']),
                           pool_files_unlisted=len(set(d['pool_v']) - d['listed']), per_run=dict(sorted(collections.Counter(M.drive_key(f)[0] for f in V).items())),
                           cubes_of_images_with_a_listed_patch=sum(M.drive_key(f)[:2] in seen for f in V)))


def test_files(name, data_root=DATA_ROOT):
    """(absolute paths, clusters) of the test cubes of a set of D6.SETS; refuses files or a list that changed since the draw."""
    if name in N.DOMS:
        return M.load_fresh(name, D6.TEST2, data_root)
    d = D6.read_lists(name); files = [os.path.normpath(os.path.join(data_root, f)) for f in d['test']]
    if not len(files) == len(d['cluster']) == len(d['test_sha256']) or d['cluster'] != [D6.person(f) for f in files]:
        raise ValueError(f'{D6.lists(name)}: the clusters or hashes do not belong to the test patches')
    bad = [f for f, s in zip(files, d['test_sha256']) if file_sha256(f) != s]
    if bad:
        raise ValueError(f'{len(bad)} files changed since the draw, e.g. {bad[0]}')
    return files, d['cluster']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data_root', default=DATA_ROOT); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--n_drive', type=int, default=N_DRIVE)
    ap.add_argument('--lists', nargs='+', default=M.LISTS); ap.add_argument('--subset', default=SUBSET); ap.add_argument('--warm_start', default=M.WARM_START); ap.add_argument('--fresh', default=M.FRESH)
    ap.add_argument('--dry_run', action='store_true', help='draw by name, print the counts, open and write nothing')
    a = ap.parse_args(argv); out = D6.TEST2
    if os.path.exists(out):
        raise FileExistsError(f'{out} exists; the test cubes are drawn once')
    d = draw(a.data_root, a.seed, a.lists, a.subset, a.warm_start, a.fresh, a.n_drive); F, V, by_list = d['F'], d['V'], d['by_list']; chosen = F + V; counts = counts_of(d)
    if a.dry_run:
        print(json.dumps(dict(counts=counts, listed={k: len(v) for k, v in by_list.items()}), indent=1)); return
    # as in make_fresh_test_cubes.main: against every patch of the listed classes and every listed patch; the earlier test cubes stay closed, only their sizes are read
    old_test = set().union(*(v for k, v in by_list.items() if k.endswith('_test') and k != 'loader_test'))
    dup, n_same = M.duplicates(chosen, ({f for f in d['flowers'] if M.flower_key(f)[0] < M.FIRST_CLASS} | d['listed']) - old_test, a.data_root)
    if dup:
        raise ValueError(f'a chosen patch has the content of another file: {dup}')
    size = lambda f: os.path.getsize(os.path.join(a.data_root, f)); sizes = set(map(size, chosen))
    for f in chosen:
        M.check_cube(os.path.join(a.data_root, f))
    near, shared = M.same_day(a.data_root, sorted({M.flower_key(f)[0] for f in F}), sorted(d['trained']))
    block = lambda files, key: dict(test=files, cluster=[key(f)[0] for f in files], sha256=[file_sha256(os.path.join(a.data_root, f)) for f in files])
    rec = dict(name='fresh_test2', seed=a.seed, rule=RULE, paths='relative to HFD_DATA_ROOT', list_sha256=M.list_sha(chosen), list_sha256_of="the paths, one per line ('\\n' after each), flower then drive",
               git_head=git_head(), script_sha256=file_sha256(os.path.abspath(__file__)), avoided=dict(file=os.path.basename(a.fresh), sha256=file_sha256(a.fresh)),
               created=time.strftime('%Y-%m-%dT%H:%M:%S'), counts=counts, listed={k: len(v) for k, v in by_list.items()},
               checks=dict(loaded=len(chosen), shape=M.SHAPE, files_of_equal_size_compared=n_same, equal_content=0, old_test_cubes_of_equal_size_not_opened=sum(size(f) in sizes for f in old_test),
                           scene_names_in_two_classes=shared, scene_near_listed_class=near),
               flower=block(F, M.flower_key), drive=block(V, M.drive_key))
    with open(out, 'x') as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ('list_sha256', 'counts', 'listed', 'checks')}, indent=1)); print(f'wrote {out} (sha256 {file_sha256(out)})')


if __name__ == '__main__':
    main()
