"""Phase 3d: HSI-Drive v1.1 as a second domain next to the flower cubes (spec 2026-12-17 two-dataset).

Cuts the 276 driving images into 64 x 64 patches on the project's 31-band axis (25 bands placed by index), written as .mat
files with the flower dataset's key (`truth`), splits them by recording run, and writes, for the domains `drive` and
`flower_drive`: the file lists, the linear prior and the sensor config (the Phase 3 config with that prior). Every output
is written once; an existing one is refused.

    python scripts/sensor/make_drive_domain.py --drive_root <.../HSI-Drive/v1_1> --patch_root <.../HSI-Drive/patches31>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.io as sio

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.HFD_dataset import HFD_data  # noqa: E402
from data_loader.sensor_config import CONFIG_PATH, SENSOR_DIR, load_config, training_sha  # noqa: E402
from data_loader.sensor_model import load_sensor  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, PRIOR, RESULTS_ROOT, SUBSET, file_sha256, git_head  # noqa: E402
from scripts.fit_linear_prior import atomic_savez, fit_prior  # noqa: E402

PATCH, GRID, CEILING, MAX_CLIPPED = 64, (7, 14), 4095.0, 0.01
N_TEST_RUNS, N_MONITOR_RUNS = 12, 9
COUNTS = dict(train=9000, val=800, calibration=68, test=50)


def recording_runs(names):
    """File names 'nf4121_031_...' -> list of runs [(code, [names])]: the same scene code and consecutive numbers."""
    runs = []
    for n in sorted(names):
        code, num = n.split('_')[0], int(n.split('_')[1])
        if runs and runs[-1][0] == code and num == runs[-1][2] + 1:
            runs[-1][1].append(n); runs[-1][2] = num
        else:
            runs.append([code, [n], num])
    return [(c, ns) for c, ns, _ in runs]


def to_31_bands(x):
    """[25, H, W] -> [H, W, 31] float32: the bands placed by index, linear interpolation in between."""
    n = x.shape[0]
    pos = np.linspace(0, n - 1, 31)
    j = np.minimum(pos.astype(int), n - 2); t = (pos - j)[:, None, None]
    return ((1 - t) * x[j] + t * x[j + 1]).transpose(1, 2, 0).astype(np.float32)


def patches(x):
    """(position index, [25, 64, 64]) on the GRID of positions, without the patches whose truth is clipped."""
    rows = np.linspace(0, x.shape[1] - PATCH, GRID[0]).round().astype(int)
    cols = np.linspace(0, x.shape[2] - PATCH, GRID[1]).round().astype(int)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            p = x[:, r:r + PATCH, c:c + PATCH]
            if (p >= CEILING).mean() <= MAX_CLIPPED and p.max() > p.min():
                yield i * GRID[1] + j, p


def split_runs(n, rng, n_test=N_TEST_RUNS, n_monitor=N_MONITOR_RUNS):
    order = rng.permutation(n)
    return dict(test=sorted(order[:n_test].tolist()), monitor=sorted(order[n_test:n_test + n_monitor].tolist()),
                train=sorted(order[n_test + n_monitor:].tolist()))


def cycle_pick(by_run, n, rng):
    """n patches cycling over the runs and, inside a run, over its images (one random unused patch at a time).
    by_run: {run: {image: [patch, ...]}}."""
    pools = {r: [list(rng.permutation(np.array(ps, object))) for _, ps in sorted(im.items()) if ps] for r, im in sorted(by_run.items())}
    out, k = [], 0
    while len(out) < n and any(p for im in pools.values() for p in im):
        for r in pools:
            live = [p for p in pools[r] if p]
            if live and len(out) < n:
                out.append(pools[r][k % len(pools[r])].pop() if pools[r][k % len(pools[r])] else live[0].pop())
        k += 1
    if len(out) < n:
        raise ValueError(f'only {len(out)} of {n} patches available')
    return out


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--drive_root', required=True, help='the unpacked HSI_Drive_1_1.zip (holds cubes_float32/)')
    ap.add_argument('--patch_root', required=True, help='new directory for the 31-band patches')
    ap.add_argument('--data_root', default=DATA_ROOT); ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--config', default=CONFIG_PATH)
    ap.add_argument('--lists_dir', default=SENSOR_DIR); ap.add_argument('--prior_dir', default=RESULTS_ROOT)
    ap.add_argument('--counts', type=json.loads, default=COUNTS, help='debug: other numbers of patches')
    ap.add_argument('--run_split', type=int, nargs=2, default=(N_TEST_RUNS, N_MONITOR_RUNS), help='debug: test and monitoring runs')
    ap.add_argument('--n_prior_files', type=int, default=3000); ap.add_argument('--seed', type=int, default=0)
    return ap


def main(argv=None):
    a = get_parser().parse_args(argv)
    doms = ('drive', 'flower_drive')
    out = {d: dict(lists=os.path.join(a.lists_dir, f'lists_{d}.json'), prior=os.path.join(a.prior_dir, f'linear_prior_{d}.npz'),
                   config=os.path.join(a.lists_dir, f'config_{d}.json')) for d in doms}
    for p in [a.patch_root] + [p for o in out.values() for p in o.values()]:
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; the domain is built once')
    base_cfg = load_config(a.config)
    if file_sha256(a.prior) != base_cfg['prior_sha256']:
        raise ValueError(f'{a.prior} is not the prior of {a.config}')
    rng = np.random.default_rng(a.seed)
    cubes = os.path.join(a.drive_root, 'cubes_float32')
    runs = recording_runs([f for f in os.listdir(cubes) if f.endswith('.mat')])
    split = split_runs(len(runs), rng, *a.run_split)

    kept, n_all = {}, 0                          # {run: {image: [relative path, ...]}}
    for k, (_, names) in enumerate(runs):
        d = os.path.join(a.patch_root, f'S{k:02d}'); os.makedirs(d)
        for name in names:
            x = np.asarray(sio.loadmat(os.path.join(cubes, name))['cube_fl32'], np.float32)
            img = '-'.join(name.split('_')[:2]); n_all += GRID[0] * GRID[1]
            for pos, p in patches(x):
                f = os.path.join(d, f'S{k:02d}_{img}-p{pos:02d}.mat')       # cluster key (paired_stats.source_image) = the run
                sio.savemat(f, {'truth': to_31_bands(p)})
                kept.setdefault(k, {}).setdefault(img, []).append(os.path.relpath(f, a.data_root))

    def pool(which):
        return [f for k in split[which] for ps in kept.get(k, {}).values() for f in ps]

    def take(files, n):
        if len(files) < n:
            raise ValueError(f'only {len(files)} of {n} patches available')
        return [files[i] for i in rng.permutation(len(files))[:n]]
    mon = take(pool('monitor'), a.counts['val'] + a.counts['calibration'])
    drive = dict(train=sorted(take(pool('train'), a.counts['train'])), val=sorted(mon[:a.counts['val']]),
                 calibration=sorted(mon[a.counts['val']:]),
                 test=sorted(cycle_pick({k: kept.get(k, {}) for k in split['test']}, a.counts['test'], rng)))

    from scripts.sensor.fit_b_kernel import calibration_files      # lazy: imports the evaluation stack
    with open(SUBSET) as f:
        sub = json.load(f)
    rel = lambda fs: [os.path.relpath(f, a.data_root) for f in fs]
    hfd = {s: rel(HFD_data(a.data_root, train_mode='image', split=s, data_format='image', R_n=1).img_list) for s in ('train', 'test')}
    gate = set(sub['files'])
    flower = dict(train=hfd['train'], val=[f for f in hfd['test'] if f not in gate], calibration=calibration_files(),
                  test=list(sub['ddpm1000_subset']))
    lists = dict(drive=drive, flower_drive={k: flower[k] + drive[k] for k in flower})

    R = load_sensor('device1', a.data_root)['R']
    absf = lambda fs: [os.path.join(a.data_root, f) for f in fs]
    n_fit = min(a.n_prior_files, len(drive['train']), len(flower['train']))
    fits = dict(drive=fit_prior(absf(drive['train']), R, n_files=n_fit))
    ff = fit_prior(absf(flower['train']), R, n_files=n_fit)
    fd = fits['drive']                           # equally many pixels of both domains: pooled moments from the two fits
    n = fd['n_fit_pixels']
    assert ff['n_fit_pixels'] == n
    dm = (fd['mu'] - ff['mu']) / 2
    fits['flower_drive'] = dict(mu=(fd['mu'] + ff['mu']) / 2,
                                C=((n - 1) * (fd['C'] + ff['C']) + 2 * n * np.outer(dm, dm)) / (2 * n - 1),
                                n_fit_files=2 * n_fit, n_fit_pixels=2 * n, seed=0)
    with np.load(a.prior) as z:
        s = z['s']
    info = dict(git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'), seed=a.seed)
    for d in doms:
        rec = dict(name=d, **lists[d], runs={w: [dict(run=f'S{k:02d}', code=runs[k][0], images=len(runs[k][1])) for k in split[w]] for w in split},
                   rule=dict(patch=PATCH, grid=GRID, max_clipped=MAX_CLIPPED, bands='25 -> 31 by index, linear'),
                   n_patches_kept=sum(len(p) for im in kept.values() for p in im.values()), n_patches_all=n_all, **info)
        with open(out[d]['lists'], 'w') as f:
            json.dump(rec, f, indent=0)
        atomic_savez(out[d]['prior'], s=s, R=R, **fits[d])
        cfg = dict(base_cfg, prior_sha256=file_sha256(out[d]['prior']), prior_path=out[d]['prior'], domain=d,
                   base_config_sha=training_sha(base_cfg), created=info['created'])
        with open(out[d]['config'], 'w') as f:
            json.dump(cfg, f, indent=1)
        print(f"{d}: " + ', '.join(f'{k} {len(v)}' for k, v in lists[d].items()) + f" | prior trace^0.5 {np.sqrt(np.trace(fits[d]['C'])):.3f} "
              f"| config sha {training_sha(cfg)[:12]}")
    print(f"{len(runs)} runs; patches kept {rec['n_patches_kept']} of {n_all}")


if __name__ == '__main__':
    main()
