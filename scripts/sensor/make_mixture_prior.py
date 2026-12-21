"""Phase 3e: the mixture prior over cubes and its sensor config (spec 2026-12-19 mixture-prior regressor).

The components are the two specialists' linear priors, unchanged: flowers `linear_prior_R1.npz` (component 0) and HSI-Drive
`linear_prior_drive.npz` (component 1), each with weight 1/2 (the joint training draws 9,000 cubes of each domain per
epoch). The config is the pooled config `config_flower_drive.json` with only the prior replaced. Both files are written once;
an existing one is refused. data_loader/mixture_mmse.py reads the prior.

    python scripts/sensor/make_mixture_prior.py
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.linear_estimate import load_prior  # noqa: E402
from data_loader.mixture_mmse import KIND, check_mixture  # noqa: E402
from data_loader.sensor_config import SENSOR_DIR, check_prior_file, load_config, training_sha  # noqa: E402
from data_loader.warmstart_paths import PRIOR, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from scripts.fit_linear_prior import atomic_savez  # noqa: E402

NAMES = ('flower', 'drive')
WEIGHTS = (0.5, 0.5)


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--components', nargs=2, default=[PRIOR, os.path.join(RESULTS_ROOT, 'linear_prior_drive.npz')],
                    help='the two single priors, flowers first')
    ap.add_argument('--component_configs', nargs=2,
                    default=[os.path.join(SENSOR_DIR, 'config.json'), os.path.join(SENSOR_DIR, 'config_drive.json')],
                    help='the configs naming each component prior (their sha must match)')
    ap.add_argument('--base_config', default=os.path.join(SENSOR_DIR, 'config_flower_drive.json'))
    ap.add_argument('--out', default=os.path.join(RESULTS_ROOT, 'linear_prior_mix_flower_drive.npz'))
    ap.add_argument('--config_out', default=os.path.join(SENSOR_DIR, 'config_flower_drive_mix.json'))
    return ap


def build(components, names=NAMES, weights=WEIGHTS):
    """The mixture dict from the single-prior dicts, in the order of `names` (default: flowers, HSI-Drive); their R and s must agree."""
    if not len(components) == len(names) == len(weights):
        raise ValueError(f'{len(components)} components, {len(names)} names, {len(weights)} weights')
    a = components[0]
    for b in components[1:]:
        if not np.array_equal(a['R'], b['R']) or float(a['s']) != float(b['s']):
            raise ValueError('the component priors were fitted with different R or s')
    mix = dict(kind=np.array(KIND), log_pi=np.log(np.array(weights, np.float64)), names=np.array(names),
               s=np.float64(a['s']), R=np.asarray(a['R'], np.float64))
    for k, p in enumerate(components):
        mix[f'mu_{k}'] = np.asarray(p['mu'], np.float64)
        mix[f'C_{k}'] = np.asarray(p['C'], np.float64)
    check_mixture(mix)
    return mix


def main(argv=None):
    a = get_parser().parse_args(argv)
    for p in (a.out, a.config_out):
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; the mixture prior is built once')
    for prior, cfg in zip(a.components, a.component_configs):
        check_prior_file(load_config(cfg), prior)
    mix = build([load_prior(p) for p in a.components])
    mix.update(source_sha256=np.array([file_sha256(p) for p in a.components]),
               source_files=np.array([os.path.basename(p) for p in a.components]))
    atomic_savez(a.out, **mix)
    base = load_config(a.base_config)
    cfg = dict(base, prior_sha256=file_sha256(a.out), prior_path=os.path.basename(a.out), prior_kind=KIND,
               domain='flower_drive', base_config_sha=training_sha(base), created=time.strftime('%Y-%m-%dT%H:%M:%S'),
               git_head=git_head())
    with open(a.config_out + '.tmp', 'w') as f:
        json.dump(cfg, f, indent=1)
    os.replace(a.config_out + '.tmp', a.config_out)
    print(f'wrote {a.out} (sha {cfg["prior_sha256"][:12]}) and {a.config_out} (training sha {training_sha(cfg)[:12]})')


if __name__ == '__main__':
    main()
