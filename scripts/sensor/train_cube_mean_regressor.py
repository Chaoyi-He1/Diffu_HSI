"""Train the cube-mean networks of a regressor (model/cube_mean_regressor.py; spec 2026-12-22, ruling 5): the same 9,000 training patches, monitoring half
and network size as B_W's (train_cube_mean.py). Minutes on a GPU.

--sensors device1   the part of D_W and D_WA: device 1 only.
--sensors random    that of D_WR: N_SENSORS sensors are drawn once by the rule of data_loader/random_sensor.py (about half of them are device 1), and
                    every item of every batch reads one of them, picked at random, at its own noise level. The monitoring loss is taken under the same rule
                    with N_MONITOR other draws. Device 2 is never read.

    python scripts/sensor/train_cube_mean_regressor.py --dom F --sensors device1 --seed 42 --device cuda:2
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.linear_estimate import expand_matrix  # noqa: E402
from data_loader.random_sensor import RULE, draw_sensor  # noqa: E402
from data_loader.sensor_config import load_config, training_sha  # noqa: E402
from data_loader.sensor_forward import guidance_operator  # noqa: E402
from data_loader.sensor_model import load_sensor  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.cube_mean_regressor import DROP, CubeMeanRegressor  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor import train_cube_mean as T  # noqa: E402
from scripts.sensor.p5_networks import RECIPE, refuse_if_frozen, refuse_other_recipe  # noqa: E402

SENSORS, N_SENSORS, N_MONITOR = ('device1', 'random'), 16384, 1536              # N_MONITOR: as many as the monitoring loss has readings


def regressor_file(dom, sensors, seed):
    return os.path.join(RESULTS_ROOT, 'cube_mean', f'cube_mean_regressor_{N.DOMS[dom]}_{sensors}_s{seed}.pt')


def operators(sensors, n, seed, data_root):
    """The guidance operators H [O, 64]: device 1 alone, or n draws of the D_WR rule (a draw that keeps the base sensor is device 1)."""
    R1, A = load_sensor(RULE['base'], data_root)['R'], expand_matrix()
    base = guidance_operator(R1, A)[0]
    if sensors == 'device1':
        return [base]
    R2, rng = load_sensor(RULE['partner'], data_root)['R'], np.random.default_rng(seed)
    drawn = (draw_sensor(R1, R2, rng) for _ in range(n))
    return [base if d is None else guidance_operator(d[0], A)[0] for d in drawn]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dom', required=True, choices=('F', 'V')); ap.add_argument('--sensors', required=True, choices=SENSORS)
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--device', default='cpu')
    for k in ('steps', 'context', 'nets', 'far'):
        ap.add_argument(f'--{k}', type=type(RECIPE[k]), default=RECIPE[k])
    ap.add_argument('--out', default=''); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv); refuse_if_frozen(a.dom); refuse_other_recipe(a); out = a.out or regressor_file(a.dom, a.sensors, a.seed)
    if os.path.exists(out):
        raise FileExistsError(out)
    dev = torch.device(a.device); cfg, prior = N.spatial(a.dom); config = load_config(cfg)
    with np.load(prior, allow_pickle=False) as z:
        field = WD.WienerField({k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}, dev)
    m = CubeMeanRegressor(field, a.context, n_nets=a.nets, symmetry=N.SYMMETRY[a.dom])
    monitor = [os.path.join(a.data_root, f) for f in DEV.split(DEV.clean_files(a.dom, a.data_root), 64, 96)[1]]      # the half that never scores a design
    files = T.train_files(a.dom, a.data_root); t0 = time.time(); c = T.coefficients(m, files, dev)
    train, held = operators(a.sensors, N_SENSORS, [a.seed, 0], a.data_root), operators(a.sensors, N_MONITOR, [0, 1], a.data_root)
    kept = m.fit(c, T.coefficients(m, monitor, dev), train, held, config, a.seed, steps=a.steps, far=a.far)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'xb') as f:                   # x: never over a file that was written, and perhaps frozen, meanwhile
        torch.save(dict(m.state(), dom=a.dom, sensors=a.sensors, seed=a.seed, monitoring_loss=kept, steps=a.steps, far=a.far, drop=DROP,
                        prior_sha256=file_sha256(prior), sensor_config_sha=training_sha(config), n_train=len(files), git_head=git_head(),
                        seconds=time.time() - t0, random_sensor=dict(RULE, n_sensors=N_SENSORS) if a.sensors == 'random' else None), f)
    print(f"{out}: monitoring loss over W's {np.round(kept, 3).tolist()}, {time.time() - t0:.0f} s")


if __name__ == '__main__':
    main()
