"""Train the cube-mean networks of a B_W run (model/cube_mean.py): the 9,000 training patches of the dataset, monitoring loss on clean monitoring cubes.
Minutes on a GPU or CPU.

    python scripts/sensor/train_cube_mean.py --dom F --seed 42 --device cuda:2
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.HFD_dataset import HFD_data  # noqa: E402
from data_loader.hfd_sensor_sim import load_cube01  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.cube_mean import CubeMean  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.p5_networks import RECIPE, refuse_if_frozen, refuse_other_recipe  # noqa: E402


def mean_file(dom, seed):
    return os.path.join(RESULTS_ROOT, 'cube_mean', f'cube_mean_{N.DOMS[dom]}_s{seed}.pt')


def train_files(dom, data_root):
    if dom == 'V':
        with open(N.LISTS['V']) as f:
            return [os.path.join(data_root, q) for q in json.load(f)['train']]
    return HFD_data(data_path=data_root, train_mode='image', eval_ratio=0.1, split='train', data_format='image', type='Flower', R_n=1, sensor_down_sample_rate=1).img_list


def coefficients(cm, files, device, batch=200):
    A = DEV.N_A(device); out = []
    with ThreadPoolExecutor(8) as ex:
        for i in range(0, len(files), batch):
            x = torch.as_tensor(np.stack(list(ex.map(lambda p: 2 * load_cube01(p) - 1, files[i:i + batch])))).to(device)
            out.append(cm.coefficients(torch.einsum('dc,bhwc->bdhw', A, x)))
    return torch.cat(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dom', required=True, choices=('F', 'V')); ap.add_argument('--seed', type=int, default=42); ap.add_argument('--device', default='cpu')
    ap.add_argument('--context', type=int, default=RECIPE['context']); ap.add_argument('--nets', type=int, default=RECIPE['nets'])
    ap.add_argument('--out', default=''); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv); refuse_if_frozen(a.dom); refuse_other_recipe(a); out = a.out or mean_file(a.dom, a.seed)
    if os.path.exists(out):
        raise FileExistsError(out)
    dev = torch.device(a.device); prior = N.spatial(a.dom)[1]
    with np.load(prior, allow_pickle=False) as z:
        field = WD.WienerField({k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}, dev)
    tr = WD.WienerDiffusionTrainer(field, dev, DiffusionTrainer(device=dev, n_timesteps=1000).alpha_bars); cm = CubeMean(field, a.context, n_nets=a.nets, symmetry=N.SYMMETRY[a.dom])
    clean = DEV.clean_files(a.dom, a.data_root); monitor = [os.path.join(a.data_root, f) for f in DEV.split(clean, 64, 96)[1]]      # the half that never scores a design
    files = train_files(a.dom, a.data_root); t0 = time.time(); c = coefficients(cm, files, dev)
    how = {k: RECIPE[k] for k in ('steps', 'far')}; kept = cm.fit(c, coefficients(cm, monitor, dev), (tr.s[0], tr.s[-1]), a.seed, **how)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'xb') as f:                   # x: never over a file that was written, and perhaps frozen, meanwhile
        torch.save(dict(cm.state(), dom=a.dom, seed=a.seed, monitoring_loss=kept, **how, prior_sha256=file_sha256(prior), n_train=len(files),
                        git_head=git_head(), seconds=time.time() - t0), f)
    print(f'{out}: monitoring loss over the field {np.round(kept, 3).tolist()}, {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
