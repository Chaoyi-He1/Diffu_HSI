"""The spatial prior of one dataset and its sensor config (spec 2026-12-21 spatial-linear-baseline).

The prior is the mean spectrum and one 31 x 31 covariance per radial DCT frequency bin, measured on the training patches the
per-pixel linear prior of the same dataset was fitted on (scripts/fit_linear_prior.py: the same draw of 3,000 files), and the
device-1 snapshot tables of data_loader/spatial_mmse.py. The config is the dataset's config with only the prior replaced.
Both files are written once; an existing one is refused.

    python scripts/sensor/make_spatial_prior.py --domain flower
    python scripts/sensor/make_spatial_prior.py --domain drive
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader import spatial_mmse as SM  # noqa: E402
from data_loader.HFD_dataset import HFD_data  # noqa: E402
from data_loader.linear_estimate import expand_matrix, load_prior  # noqa: E402
from data_loader.sensor_config import CONFIG_PATH, SENSOR_DIR, check_prior_file, load_config, load_file_lists, training_sha  # noqa: E402
from data_loader.sensor_forward import mosaic_mask, sigma_from_snr  # noqa: E402
from data_loader.sensor_model import load_sensor  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, PRIOR, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from scripts.fit_linear_prior import atomic_savez, load_cube  # noqa: E402

DOMAINS = dict(flower=(CONFIG_PATH, PRIOR, None),
               drive=(os.path.join(SENSOR_DIR, 'config_drive.json'), os.path.join(RESULTS_ROOT, 'linear_prior_drive.npz'),
                      os.path.join(SENSOR_DIR, 'lists_drive.json')))


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--domain', choices=sorted(DOMAINS), required=True)
    ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--base_config', default=None); ap.add_argument('--base_prior', default=None); ap.add_argument('--file_lists', default=None)
    ap.add_argument('--n_files', type=int, default=3000); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None); ap.add_argument('--config_out', default=None)
    ap.add_argument('--no_snapshot', action='store_true', help='debug: leave the snapshot tables out')
    return ap


def main(argv=None):
    a = get_parser().parse_args(argv)
    cfg_path, base_prior, lists = DOMAINS[a.domain]
    cfg_path, base_prior, lists = a.base_config or cfg_path, a.base_prior or base_prior, a.file_lists or lists
    out = a.out or os.path.join(RESULTS_ROOT, f'spatial_prior_{a.domain}.npz')
    cfg_out = a.config_out or os.path.join(SENSOR_DIR, f'config_spatial_{a.domain}.json')
    for p in (out, cfg_out):
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; the spatial prior is built once')
    base = load_config(cfg_path)
    check_prior_file(base, base_prior)
    if lists:
        files = load_file_lists(lists, a.data_root)[0]['train']
    else:
        files = list(HFD_data(a.data_root, train_mode='image', split='train', data_format='image', R_n=1).img_list)
    files = random.Random(a.seed).sample(files, min(a.n_files, len(files)))      # fit_linear_prior.fit_prior's draw
    H, W, L = load_cube(files[0]).shape
    mu, C = SM.fit_moments((load_cube(f) for f in files), H, W, L)
    R = load_sensor('device1', a.data_root)['R']
    prior = dict(kind=np.array(SM.KIND), mu=mu, C_bins=C, bins=SM.radial_bins(H, W), R=R, s=np.float64(load_prior(base_prior)['s']),
                 n_fit_files=len(files), seed=a.seed)
    SM.check_spatial(prior)
    if not a.no_snapshot:
        post = SM.SpatialPosterior(prior, R, expand_matrix(np.linspace(451, 855, 31), 64))
        s2 = np.array([sigma_from_snr(q, base['P_y']) ** 2 for q in SM.SNR_GRID])
        prior.update({f'snap_{k}': v for k, v in post.snapshot_tables(mosaic_mask(H, W).reshape(-1, R.shape[1]).argmax(1), s2).items()})
    atomic_savez(out, **prior)
    cfg = dict(base, prior_sha256=file_sha256(out), prior_path=os.path.basename(out), prior_kind=SM.KIND, domain=a.domain,
               base_config_sha=training_sha(base), created=time.strftime('%Y-%m-%dT%H:%M:%S'), git_head=git_head())
    with open(cfg_out + '.tmp', 'w') as f:
        json.dump(cfg, f, indent=1)
    os.replace(cfg_out + '.tmp', cfg_out)
    print(f'{a.domain}: {len(files)} files, {len(C)} frequency bins; wrote {out} (sha {cfg["prior_sha256"][:12]}) and {cfg_out} '
          f'(training sha {training_sha(cfg)[:12]})')


if __name__ == '__main__':
    main()
