"""Phase 4: the oral images of ODSI-DB (Specim IQ part) as a third domain (spec 2026-12-21 oral-dataset).

Resamples every image to the project's 31-band axis by wavelength, cuts it into 64 x 64 patches written as .mat files with
the flower dataset's key (`truth`), splits the patches by person group into three cross-validation folds and writes, for
every fold f, the file lists, the linear prior and the sensor config of the domains `oral_f<f>` (oral images only) and
`flower_drive_oral_f<f>` (all three datasets), and the mixture prior and config `mix_flower_drive_oral_f<f>`. Every output
is written once; an existing one is refused.

The database gives no subject identifiers. A person group is an imaging session, found from the capture date and the
values recorded before and after imaging, with every doubtful pair of sessions merged (session_groups). Those values are
used in memory only: no output of this script holds a date or a recorded value.

    python scripts/sensor/make_oral_domain.py --odsi_root <.../ODSI-DB> --patch_root <.../ODSI-DB/patches31>
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import scipy.io as sio

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.linear_estimate import load_prior  # noqa: E402
from data_loader.mixture_mmse import KIND  # noqa: E402
from data_loader.sensor_config import CONFIG_PATH, SENSOR_DIR, check_prior_file, load_config, training_sha  # noqa: E402
from data_loader.sensor_model import load_sensor  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, PRIOR, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from scripts.fit_linear_prior import atomic_savez, fit_prior  # noqa: E402
from scripts.sensor.make_drive_domain import cycle_pick  # noqa: E402
from scripts.sensor.make_mixture_prior import build as build_mixture  # noqa: E402

AXIS = np.linspace(451, 855, 31)                 # the project's band axis (data_loader/HFD_dataset.py)
SPECIM_BANDS = 204                               # the Nuance EX images have 51
PATCH, STRIDE = 64, 32                           # patch positions at most 32 pixels apart (15 x 15 on a 512 x 512 image)
CLIP, MAX_CLIPPED, MAX_NOISE = 0.99999, 0.01, 0.01     # patch rules, see keep()
DUPLICATES = ('ed5c39e0_top_2.tif',)             # the same data as 54736f24_top_1.tif in every band
N_FOLDS, N_MONITOR = 3, 2                        # folds; monitoring / calibration groups per fold
COUNTS = dict(train=9000, val=800, calibration=68, test=50)
DATE = 'Date of spectral image capture'
VITALS = ('Blood pressure and pulse (before imaging)', 'Blood oxygen saturation (before imaging)',
          'Blood pressure and pulse (after imaging)', 'Blood oxygen saturation (after imaging)')
DOMAINS = ('oral', 'flower_drive_oral')


# ----------------------------------------------------------------------------- metadata and person groups
def parse_metadata(path):
    """dataset-metadatas.txt -> {file name: {field: text}}; continuation lines are joined by a space."""
    out, cur, key = {}, None, None
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\n')
            if not line.strip():
                continue
            if not line.startswith('\t'):
                cur, key = line.strip().rstrip(':'), None
                out[cur] = {}
            elif not line.startswith('\t\t'):
                key, _, v = line.strip().partition(':')
                out[cur][key] = v.strip()
            else:
                out[cur][key] = (out[cur][key] + ' ' + line.strip()).strip()
    return out


def n_bands(rec):
    return len(rec['Center wavelengths'].split())


def _values(key):
    """The recorded values of a session key (date, four vitals) that hold any digit, as (kind, text): before and after
    imaging count as the same kind, so a value carried over between sessions is found too."""
    return {(i % 2, v) for i, v in enumerate(key[1:]) if re.search(r'\d', v)}


def session_groups(meta):
    """[[file names]]: the person groups of the images in `meta`. Images with the same date and the same recorded values are
    one session. Two sessions are merged when they may be the same person: (a) same date, and a session of that date lacks a
    blood-pressure record before or after imaging; (b) on any dates, they share a recorded blood-pressure-and-pulse value."""
    sess = {}
    for n, r in meta.items():
        sess.setdefault((r[DATE],) + tuple(r.get(v, '') for v in VITALS), []).append(n)
    keys = sorted(sess)
    parent = list(range(len(keys)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    has = lambda s: bool(re.search(r'\d', s))
    incomplete = {k[0] for k in keys if not (has(k[1]) and has(k[3]))}
    bp = [{v for kind, v in _values(k) if kind == 0} for k in keys]
    for i in range(len(keys)):
        for j in range(i):
            if (keys[i][0] == keys[j][0] and keys[i][0] in incomplete) or bp[i] & bp[j]:
                parent[root(i)] = root(j)
    groups = {}
    for i, k in enumerate(keys):
        groups.setdefault(root(i), []).extend(sess[k])
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def make_folds(sizes, rng, n_folds=N_FOLDS, n_monitor=N_MONITOR):
    """[dict(test, monitor, train)] of group indices, one per fold: every group is a test group exactly once. The groups are
    dealt in the order of their size (largest first, ties in random order) to the fold with the fewest images so far among
    those with the fewest groups; each fold's monitoring groups are drawn from its other groups."""
    order = sorted(rng.permutation(len(sizes)).tolist(), key=lambda g: -sizes[g])
    tests = [[] for _ in range(n_folds)]
    for g in order:
        f = min(range(n_folds), key=lambda f: (len(tests[f]), sum(sizes[t] for t in tests[f]), f))
        tests[f].append(g)
    out = []
    for t in tests:
        rest = rng.permutation([g for g in range(len(sizes)) if g not in t]).tolist()
        out.append(dict(test=sorted(t), monitor=sorted(rest[:n_monitor]), train=sorted(rest[n_monitor:])))
    return out


# ----------------------------------------------------------------------------- images
def read_specim(path):
    """An ODSI-DB spectral TIFF -> (cube [bands, H, W] float32 in [0, 1], wavelengths [bands] nm, ascending). Page 1 may be an
    RGB render; tag 65000 holds the wavelengths; integer pages are fractions of their dtype's maximum."""
    from tifffile import TiffFile
    with TiffFile(path) as t:
        first = 1 if t.pages[0].ndim == 3 else 0
        wl = next(p.tags[65000].value for p in t.pages if 65000 in p.tags)
        x = t.asarray(key=range(first, len(t.pages)))
    wl = np.asarray(wl, np.float64)
    if len(wl) != x.shape[0]:
        raise ValueError(f'{path}: {len(wl)} wavelengths for {x.shape[0]} bands')
    x = x.astype(np.float32) / np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else x.astype(np.float32)
    return (x[::-1], wl[::-1]) if wl[0] > wl[-1] else (x, wl)


def band_matrix(wl, axis=AXIS):
    """[31, bands]: every output band is the mean of the camera's bands inside its bin (one axis step wide, centred on the axis
    value), each camera band weighted by the part of its own interval that lies in the bin."""
    wl = np.asarray(wl, np.float64)
    e = np.concatenate([[wl[0] - (wl[1] - wl[0]) / 2], (wl[1:] + wl[:-1]) / 2, [wl[-1] + (wl[-1] - wl[-2]) / 2]])
    half = (axis[1] - axis[0]) / 2
    if e[0] > axis[0] - half or e[-1] < axis[-1] + half:
        raise ValueError(f'the camera covers {e[0]:.0f}-{e[-1]:.0f} nm, the axis needs {axis[0] - half:.0f}-{axis[-1] + half:.0f} nm')
    W = np.array([np.clip(np.minimum(e[1:], a + half) - np.maximum(e[:-1], a - half), 0, None) for a in axis])
    return W / W.sum(1, keepdims=True)


def positions(n):
    """Patch offsets along an image side of n pixels: evenly spaced, at most STRIDE apart, first and last at the borders."""
    return np.linspace(0, n - PATCH, int(np.ceil((n - PATCH) / STRIDE)) + 1).round().astype(int) if n >= PATCH else np.zeros(0, int)


def noise_level(p):
    """The truth's noise of a patch [bands, H, W]: the robust SD (MAD) of every pixel minus the mean of its four neighbours, scaled to
    one pixel's noise, averaged over the bands."""
    d = p[:, 1:-1, 1:-1] - 0.25 * (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:])
    return float(np.mean(np.median(np.abs(d.reshape(len(p), -1)), 1)) / 0.6745 / np.sqrt(1.25))


def keep(raw, p):
    """A patch is kept when at most MAX_CLIPPED of the camera's values (raw, all its bands) are at full scale and the noise of the
    resampled patch p is at most MAX_NOISE of its range (the loader stretches every patch to [0, 1])."""
    rng = float(p.max() - p.min())
    return rng > 0 and float((raw >= CLIP).mean()) <= MAX_CLIPPED and noise_level(p) <= MAX_NOISE * rng


def patches(x, W):
    """(position index, [64, 64, 31] float32) of the kept patches of an image x [bands, H, W], and the number of positions."""
    y = np.tensordot(W.astype(np.float32), x, 1)
    rows, cols, out = positions(x.shape[1]), positions(x.shape[2]), []
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            at = (slice(None), slice(r, r + PATCH), slice(c, c + PATCH))
            if keep(x[at], y[at]):
                out.append((i * len(cols) + j, y[at].transpose(1, 2, 0).astype(np.float32)))
    return out, len(rows) * len(cols)


def cut_image(job):
    """Write the kept patches of one image; returns (group, image tag, [patch paths], number of positions)."""
    path, group, patch_root = job
    x, wl = read_specim(path)
    tag = os.path.splitext(os.path.basename(path))[0].replace('_', '-')
    got, n = patches(x, band_matrix(wl))
    files = []
    for pos, p in got:
        files.append(os.path.join(patch_root, f'G{group:02d}', f'G{group:02d}_{tag}-p{pos:03d}.mat'))    # cluster key = the group
        sio.savemat(files[-1], {'truth': p})
    return group, tag, files, n


# ----------------------------------------------------------------------------- priors and outputs
def pooled_moments(fits):
    """Mean and covariance of the union of equally large pixel samples, from each sample's mean and covariance."""
    n, K = fits[0]['n_fit_pixels'], len(fits)
    if any(f['n_fit_pixels'] != n for f in fits):
        raise ValueError(f"the samples differ in size: {[f['n_fit_pixels'] for f in fits]}")
    mu = np.mean([f['mu'] for f in fits], axis=0)
    C = ((n - 1) * sum(f['C'] for f in fits) + n * sum(np.outer(f['mu'] - mu, f['mu'] - mu) for f in fits)) / (K * n - 1)
    return dict(mu=mu, C=C, n_fit_files=sum(int(f['n_fit_files']) for f in fits), n_fit_pixels=K * n, seed=0)


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--odsi_root', required=True, help='holds specim/ (the TIFFs) and download/dataset-metadatas.txt')
    ap.add_argument('--patch_root', required=True, help='new directory for the 31-band patches')
    ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--prior', default=PRIOR); ap.add_argument('--config', default=CONFIG_PATH)
    ap.add_argument('--lists_dir', default=SENSOR_DIR); ap.add_argument('--prior_dir', default=RESULTS_ROOT)
    ap.add_argument('--counts', type=json.loads, default=COUNTS, help='debug: other numbers of patches')
    ap.add_argument('--n_prior_files', type=int, default=3000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    return ap


def main(argv=None):
    a = get_parser().parse_args(argv)
    P = lambda tag: os.path.join(a.prior_dir, f'linear_prior_{tag}.npz')
    LJ, CJ = (lambda tag, k=k: os.path.join(a.lists_dir, f'{k}_{tag}.json') for k in ('lists', 'config'))
    tags = [f'{d}_f{f}' for f in range(N_FOLDS) for d in DOMAINS]
    mixes = [f'mix_flower_drive_oral_f{f}' for f in range(N_FOLDS)]
    for p in [a.patch_root, LJ('oral_test')] + [q(t) for t in tags for q in (P, LJ, CJ)] + [q(t) for t in mixes for q in (P, CJ)]:
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; the domain is built once')
    base_cfg = load_config(a.config)
    check_prior_file(base_cfg, a.prior)
    drive_prior = P('drive')
    check_prior_file(load_config(CJ('drive')), drive_prior)
    with open(LJ('flower_drive')) as f:
        fd = json.load(f)
    with open(LJ('drive')) as f:
        n_drive = {k: len(v) for k, v in json.load(f).items() if k in COUNTS}

    meta = parse_metadata(os.path.join(a.odsi_root, 'download', 'dataset-metadatas.txt'))
    meta = {n: r for n, r in meta.items() if n_bands(r) == SPECIM_BANDS and 'fisheye' not in r.get('Objective lens', '')
            and n not in DUPLICATES}
    groups = session_groups(meta)
    rng = np.random.default_rng(a.seed)
    folds = make_folds([len(g) for g in groups], rng)
    for k in range(len(groups)):
        os.makedirs(os.path.join(a.patch_root, f'G{k:02d}'))
    todo = [(os.path.join(a.odsi_root, 'specim', n), k, a.patch_root) for k, g in enumerate(groups) for n in g]
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            cut = list(ex.map(cut_image, todo))
    else:
        cut = [cut_image(t) for t in todo]
    kept = {k: {} for k in range(len(groups))}   # {group: {image: [relative path, ...]}}
    for k, tag, files, _ in cut:
        kept[k][tag] = [os.path.relpath(f, a.data_root) for f in files]
    n_kept, n_all = sum(len(f) for _, _, f, _ in cut), sum(n for *_, n in cut)

    def take(ks, n):
        files = [f for k in ks for fs in kept[k].values() for f in fs]
        if len(files) < n:
            raise ValueError(f'only {len(files)} of {n} patches available')
        return [files[i] for i in rng.permutation(len(files))[:n]]
    R = load_sensor('device1', a.data_root)['R']
    absf = lambda fs: [os.path.join(a.data_root, f) for f in fs]
    with np.load(a.prior) as z:
        s = z['s']
    flower_train = fd['train'][:len(fd['train']) - n_drive['train']]        # make_drive_domain.py: flowers first, then HSI-Drive
    n_fit = min(a.n_prior_files, a.counts['train'], len(flower_train), n_drive['train'])
    fits = [fit_prior(absf(flower_train), R, n_files=n_fit), dict(load_prior(drive_prior))]
    info = dict(git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'), seed=a.seed)
    rule = dict(camera='Specim IQ, without the fisheye images and one duplicate', patch=PATCH, stride=STRIDE, max_clipped=MAX_CLIPPED, max_noise=MAX_NOISE,
                bands='204 -> 31 by wavelength, bin means on linspace(451, 855, 31) nm')

    def write(path, obj, indent):
        with open(path, 'w') as f:
            json.dump(obj, f, indent=indent)

    def config(tag, base, **extra):
        write(CJ(tag), dict(base, prior_sha256=file_sha256(P(tag)), prior_path=os.path.basename(P(tag)), domain=tag,
                            base_config_sha=training_sha(base), created=info['created'], git_head=info['git_head'], **extra), 1)
    tests = []
    for f, sp in enumerate(folds):
        mon = take(sp['monitor'], a.counts['val'] + a.counts['calibration'])
        oral = dict(train=sorted(take(sp['train'], a.counts['train'])), val=sorted(mon[:a.counts['val']]), calibration=sorted(mon[a.counts['val']:]),
                    test=sorted(cycle_pick({k: kept[k] for k in sp['test']}, a.counts['test'], rng)))
        tests += oral['test']
        three = {k: fd[k] + oral[k] for k in oral}
        rec = dict(groups={w: [dict(group=f'G{k:02d}', images=len(groups[k])) for k in ks] for w, ks in sp.items()}, fold=f, rule=rule,
                   n_patches_kept=n_kept, n_patches_all=n_all, **info)
        fit = fit_prior(absf(oral['train']), R, n_files=n_fit)
        for d, lists, moments in (('oral', oral, fit), ('flower_drive_oral', three, pooled_moments(fits + [fit]))):
            tag = f'{d}_f{f}'
            write(LJ(tag), dict(name=tag, **lists, **rec), 0)
            atomic_savez(P(tag), s=s, R=R, **moments)
            config(tag, base_cfg)
            print(f"{tag}: " + ', '.join(f'{k} {len(v)}' for k, v in lists.items()) + f" | prior trace^0.5 {np.sqrt(np.trace(moments['C'])):.3f}")
        mix = mixes[f]
        parts = [a.prior, drive_prior, P(f'oral_f{f}')]
        m = build_mixture([load_prior(p) for p in parts], ('flower', 'drive', 'oral'), (1 / 3,) * 3)
        m.update(source_sha256=np.array([file_sha256(p) for p in parts]), source_files=np.array([os.path.basename(p) for p in parts]))
        atomic_savez(P(mix), **m)
        config(mix, load_config(CJ(f'flower_drive_oral_f{f}')), prior_kind=KIND)
        print(f"fold {f}: test {[f'G{k:02d}' for k in sp['test']]}, monitoring {[f'G{k:02d}' for k in sp['monitor']]}, training {[f'G{k:02d}' for k in sp['train']]}")
    write(LJ('oral_test'), dict(name='oral_test', train=[], val=[], calibration=[], test=tests, rule=rule, **info), 0)
    print(f'{len(groups)} person groups, {len(todo)} images; patches kept {n_kept} of {n_all}')


if __name__ == '__main__':
    main()
