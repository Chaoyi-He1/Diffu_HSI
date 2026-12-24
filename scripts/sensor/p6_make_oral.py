"""Phase 6: the oral patches and their three folds, built again (spec 2026-12-23 one-model-three-datasets, section 4).

Rules, person groups, folds and seed are those of make_oral_domain.py, by its own functions. New: at most CAP training patches per person, and no test patch that
anything has scored before (--exclude, a json list of names 'G00_<image>-p008': person, image, position) or that shares a pixel with such a patch. The names are
matched by person, image and position, not by path; a name that is no kept patch of this build stops it, because then the persons or the patch rules differ from
the ones the names were given under. Training and monitoring patches may be on the list: only the test draw must be new.

Random draws, all from one numpy default_rng(seed), in the order of make_oral_domain.main:
    1. make_folds: the ties of the persons' sizes, then per fold its two monitoring persons;
    2. for fold 0, 1, 2: a permutation of the monitoring persons' patches (the first 800 are the monitoring, the next 68 the calibration patches); a permutation of the
       training persons' patches, read from the front and leaving out a person who already has CAP, until 9,000 are found; cycle_pick's permutations, one per image of the
       test persons, of the patches that are not barred.
Barred patches are taken out before the test draw, so the lists of fold 1 and 2 also depend on --exclude.

It writes the patches (a new folder), ROOT6/lists_oral_f<f>.json for the three folds and a copy of the exclusion list to ROOT6: all outside git, because the names link images to
inferred persons. No output holds a capture date or a recorded value. An existing output is refused.

    python scripts/sensor/p6_make_oral.py --exclude <names.json> --names_from <folder of an earlier full build>       # by name: prints the counts, cuts and writes nothing
    python scripts/sensor/p6_make_oral.py --exclude <names.json>
"""
import argparse
import collections
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.warmstart_paths import DATA_ROOT, file_sha256, git_head  # noqa: E402
from scripts.sensor import make_oral_domain as MO  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor.make_drive_domain import cycle_pick  # noqa: E402

CAP = 2000                                       # training patches per person
EXCLUDED = 'oral_patches_scored_so_far.json'     # the copy of --exclude in ROOT6
RULE = dict(camera='Specim IQ, without the fisheye images and one duplicate', patch=MO.PATCH, stride=MO.STRIDE, max_clipped=MO.MAX_CLIPPED, max_noise=MO.MAX_NOISE,
            bands='204 -> 31 by wavelength, bin means on linspace(451, 855, 31) nm', max_training_patches_per_person=CAP,
            test='no patch that was scored before and none that shares a pixel with one (exclude)')


# ----------------------------------------------------------------------------- images and names
def tag_of(name):
    """An image's part of its patch names (make_oral_domain.cut_image)."""
    return os.path.splitext(name)[0].replace('_', '-')


def key(name):
    """'.../G03/G03_<image>-p012.mat' or 'G03_<image>-p012' -> ('G03', '<image>', 12)"""
    m = re.fullmatch(r'(G\d+)_(.+)-p(\d+)(?:\.mat)?', os.path.basename(name))
    if m is None:
        raise ValueError(f'{name!r} is no name of an oral patch')
    return m[1], m[2], int(m[3])


def persons(odsi_root):
    """[[file names]]: the images of every person group, with make_oral_domain.main's choice of images. The metadata are used in memory only."""
    meta = MO.parse_metadata(os.path.join(odsi_root, 'download', 'dataset-metadatas.txt'))
    return MO.session_groups({n: r for n, r in meta.items() if MO.n_bands(r) == MO.SPECIM_BANDS and 'fisheye' not in r.get('Objective lens', '') and n not in MO.DUPLICATES})


def image_size(path):
    """(H, W) from the header of an ODSI-DB TIFF; a third of the images are smaller than 512 x 512, and the grid of positions follows the size."""
    from tifffile import TiffFile
    with TiffFile(path) as t:
        return tuple(int(n) for n in t.pages[-1].shape)


def barred(ps, size):
    """The positions of an image of size (H, W) whose patch shares a pixel with the patch at one of the positions ps (which are among them)."""
    rows, cols = (MO.positions(n) for n in size); near = lambda at, i: np.flatnonzero(np.abs(at - at[i]) < MO.PATCH).tolist()
    return {i * len(cols) + j for p in ps for i in near(rows, p // len(cols)) for j in near(cols, p % len(cols))}


def names_from(folder, groups, data_root):
    """What cutting would give, read off the file names of an earlier full build: {person index: {image tag: [relative paths in the order of the positions]}}."""
    kept = {}
    for k, g in enumerate(groups):
        d = os.path.join(folder, f'G{k:02d}'); kept[k] = {tag_of(n): [] for n in g}
        for f in sorted(os.listdir(d)):
            who, tag, _ = key(f)
            if tag in kept[k] and who == f'G{k:02d}':
                kept[k][tag].append(os.path.relpath(os.path.join(d, f), data_root))
            elif tag not in map(tag_of, MO.DUPLICATES):
                raise ValueError(f'{folder}: {f} is of no image of person G{k:02d}')
    return kept


# ----------------------------------------------------------------------------- the draw
def draw(kept, sizes, exclude, seed=0):
    """[fold 0, 1, 2]: dict(split: person indices of test / monitor / train, train, val, calibration, test: relative paths, barred: test-pool patches left out).
    kept: {person index: {image tag: [paths]}}; sizes: {(person 'G03', image tag): (H, W)}; exclude: names of patches that were scored before."""
    names = [key(n) for n in exclude]; have = {key(f) for im in kept.values() for fs in im.values() for f in fs}; lost = sorted(set(names) - have)
    if lost or len(set(names)) != len(names):
        raise ValueError(f'the exclusion list has {len(names) - len(set(names))} repeated names and {len(lost)} that match no patch' + (f', e.g. {lost[0]}' if lost else ''))
    at = collections.defaultdict(set)
    for who, tag, p in names:
        at[who, tag].add(p)
    shut = {im: barred(ps, sizes[im]) for im, ps in at.items()}; closed = lambda f: key(f)[2] in shut.get(key(f)[:2], ())
    rng = np.random.default_rng(seed); folds = MO.make_folds([len(kept[k]) for k in sorted(kept)], rng); out = []

    def take(ks, n, cap=None):
        files = [f for k in ks for fs in kept[k].values() for f in fs]; got, per = [], collections.Counter()
        for i in rng.permutation(len(files)):
            who = D6.person(files[i])
            if len(got) < n and (cap is None or per[who] < cap):
                got.append(files[i]); per[who] += 1
        if len(got) < n:
            raise ValueError(f'only {len(got)} of {n} patches available')
        return got
    C = MO.COUNTS
    for sp in folds:
        mon = take(sp['monitor'], C['val'] + C['calibration']); train = take(sp['train'], C['train'], CAP)
        pool = {k: {t: [f for f in fs if not closed(f)] for t, fs in kept[k].items()} for k in sp['test']}; count = lambda q: sum(len(fs) for im in q.values() for fs in im.values())
        test = cycle_pick(pool, C['test'], rng)
        out.append(dict(split=sp, train=sorted(train), val=sorted(mon[:C['val']]), calibration=sorted(mon[C['val']:]), test=sorted(test), barred=count({k: kept[k] for k in sp['test']}) - count(pool)))
    check(out, sizes, names)
    return out


def check(folds, sizes, names):
    """The promises of the spec, tested on the drawn lists themselves."""
    def pixels(k):
        rows, cols = (MO.positions(n) for n in sizes[k[:2]]); return rows[k[2] // len(cols)], cols[k[2] % len(cols)]
    old = collections.defaultdict(list)
    for k in names:
        old[k[:2]].append(pixels(k))
    tests = [f for d in folds for f in d['test']]
    if len(set(tests)) != len(tests):
        raise ValueError('a patch is on two test lists')
    for n, d in enumerate(folds):
        who = {w: {D6.person(f) for f in d[w]} for w in ('train', 'val', 'calibration', 'test')}; mon = who['val'] | who['calibration']
        if who['train'] & mon or who['test'] & (who['train'] | mon):
            raise ValueError(f'fold {n}: a person is in two of training, monitoring and test')
        if who['test'] != {f'G{k:02d}' for k in d['split']['test']}:
            raise ValueError(f"fold {n}: test persons without a test patch: {sorted({f'G{k:02d}' for k in d['split']['test']} - who['test'])}")
        if any(len(set(d[w])) != MO.COUNTS[w] for w in who) or set(d['val']) & set(d['calibration']) or max(collections.Counter(map(D6.person, d['train'])).values()) > CAP:
            raise ValueError(f'fold {n}: wrong number of patches, a patch twice, or more than {CAP} training patches of one person')
        for k in map(key, d['test']):
            r, c = pixels(k)
            if any(abs(r - a) < MO.PATCH and abs(c - b) < MO.PATCH for a, b in old[k[:2]]):
                raise ValueError(f'fold {n}: a test patch shares pixels with a patch that was scored before')


# ----------------------------------------------------------------------------- the build
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--exclude', required=True, help='json list of the names of all oral patches that were scored so far')
    ap.add_argument('--data_root', default=DATA_ROOT); ap.add_argument('--odsi_root', default=None, help='default: <data_root>/../ODSI-DB')
    ap.add_argument('--patch_root', default=None, help='new directory for the patches; default: <odsi_root>/patches31_v2')
    ap.add_argument('--names_from', default=None, help='the patch folder of an earlier full build: draw from its file names, print the counts, write nothing')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args(argv); a.odsi_root = a.odsi_root or os.path.normpath(os.path.join(a.data_root, '..', 'ODSI-DB')); a.patch_root = a.patch_root or os.path.join(a.odsi_root, 'patches31_v2')
    out = [D6.lists(f'O{f}') for f in D6.FOLDS]; copy = os.path.join(D6.ROOT6, EXCLUDED)
    for p in [a.patch_root] + out:
        if a.names_from is None and os.path.exists(p):
            raise FileExistsError(f'{p} exists; the oral lists are built once')
    if os.path.exists(copy) and file_sha256(copy) != file_sha256(a.exclude):
        raise ValueError(f'{a.exclude} is not the list in {copy}')
    with open(a.exclude) as f:
        exclude = json.load(f)
    groups = persons(a.odsi_root); tif = {(f'G{k:02d}', tag_of(n)): os.path.join(a.odsi_root, 'specim', n) for k, g in enumerate(groups) for n in g}
    if {key(n)[:2] for n in exclude} - set(tif):
        raise ValueError('the exclusion list names images or persons that this build does not have')
    sizes = {k: image_size(p) for k, p in tif.items()}; n_all = sum(len(MO.positions(h)) * len(MO.positions(w)) for h, w in sizes.values())
    if a.names_from:
        kept = names_from(a.names_from, groups, a.data_root)
    else:
        for k in range(len(groups)):
            os.makedirs(os.path.join(a.patch_root, f'G{k:02d}'))
        todo = [(p, int(who[1:]), a.patch_root) for (who, _), p in tif.items()]; kept = {k: {} for k in range(len(groups))}
        with ProcessPoolExecutor(a.workers, mp_context=get_context('spawn')) as ex:
            for k, tag, files, _ in ex.map(MO.cut_image, todo):
                kept[k][tag] = [os.path.relpath(f, a.data_root) for f in files]
    folds = draw(kept, sizes, exclude, a.seed); n_kept = sum(len(fs) for im in kept.values() for fs in im.values())
    per = lambda files: dict(sorted(collections.Counter(map(D6.person, files)).items())); images = lambda files: len({key(f)[:2] for f in files})
    print(f'{len(groups)} persons, {len(tif)} images; patches kept {n_kept} of {n_all}; {len(exclude)} names excluded from the test draw')
    for f, d in enumerate(folds):
        print(f'fold {f}: ' + '; '.join(f'{w} {len(d[w])} of {images(d[w])} images {per(d[w])}' for w in MO.COUNTS) + f"; {d['barred']} patches of the test persons barred")
    if a.names_from:
        return folds
    info = dict(rule=RULE, exclude=dict(file=EXCLUDED, sha256=file_sha256(a.exclude), names=len(exclude)), n_patches_kept=n_kept, n_patches_all=n_all, seed=a.seed, git_head=git_head(),
                created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    recs = [dict(name=f'oral_f{f}', **{w: d[w] for w in MO.COUNTS}, cluster=[D6.person(p) for p in d['test']], test_sha256=[file_sha256(os.path.join(a.data_root, p)) for p in d['test']],
                 groups={w: [dict(group=f'G{k:02d}', images=len(groups[k])) for k in ks] for w, ks in d['split'].items()}, fold=f, test_patches_barred=d['barred'], **info)
            for f, d in enumerate(folds)]
    os.makedirs(D6.ROOT6, exist_ok=True)
    if not os.path.exists(copy):
        shutil.copyfile(a.exclude, copy)
    for path, rec in zip(out, recs):
        with open(path, 'x') as g:
            json.dump(rec, g, indent=0)
        print(f'wrote {path} (sha256 {file_sha256(path)})')
    return folds


if __name__ == '__main__':
    main()
