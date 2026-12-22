"""The epoch rule of Phase 5 (spec 2026-12-22 wiener-centred-diffusion, rulings 4 and 8): the saved epoch with the lowest loss on the CLEAN monitoring cubes
(dev_wiener_diffusion.clean_files: no calibration cube, and on flowers no cube that shares a source image with a calibration or an old test cube).

Every checkpoint of a run sees the same readings / noise. A diffusion prior: LEVELS noise draws per cube from its own training distribution of levels. A regressor: DRAWS readings per cube
from its training family; one trained with --random_sensor is read under that rule too. Unturned cubes. The result is written once to <run>/epoch_clean.json.

    python scripts/sensor/select_epoch_clean.py --dom F --runs uncond_w3_flower_s42_b64 regress_fam_l1_flower_spatial_s42_b64 --device cuda:2
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.hfd_sensor_sim import HFDSensorSim, load_cube01  # noqa: E402
from data_loader.sensor_config import load_config  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from model.regression_trainer import RegressionTrainer  # noqa: E402
from model.residual_wrapper import W_MODES, batch_to_cond, build_residual_model, target_for  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402

LEVELS, DRAWS, BATCH = 4, 2, 48


def run_dir(run):
    return os.path.join(RESULTS_ROOT, 'runs', run)


def selected(run):
    """The epoch chosen for a run; the file must exist and name this run."""
    with open(os.path.join(run_dir(run), 'epoch_clean.json')) as f:
        r = json.load(f)
    if r['run'] != run:
        raise ValueError(f"{run}: epoch_clean.json belongs to {r['run']}")
    return int(r['epoch'])


def checkpoints(run):
    return sorted((int(re.search(r'_(\d+)\.pth$', p).group(1)), p) for p in glob.glob(os.path.join(run_dir(run), 'checkpoint_epoch_*.pth')))


def diffusion_loss(meta, dom, files, device, data_root):
    """f(net) -> mean loss over the cubes and LEVELS fixed noise draws each."""
    with np.load(N.spatial(dom)[1], allow_pickle=False) as z:
        field = WD.WienerField({k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}, device)
    tr = WD.W_TRAINERS[meta['mode']](field, device, DiffusionTrainer(device=device, n_timesteps=1000).alpha_bars, augment=False); A = DEV.N_A(device)
    x = torch.stack([torch.einsum('dc,hwc->dhw', A, torch.as_tensor(2 * load_cube01(os.path.join(data_root, f)) - 1).to(A)).float() for f in files])

    def loss(net):
        tot = []
        for k in range(LEVELS):
            for i in range(0, len(x), BATCH):
                torch.manual_seed(100_003 * k + i)                                       # the levels and the noise are the same for every epoch
                with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                    tot.append(tr.get_loss(net, x[i:i + BATCH])[1]['per_sample'].double())
        return float(torch.cat(tot).mean())
    return loss


def regressor_loss(meta, dom, files, device, data_root):
    """f(net) -> mean loss over the cubes and DRAWS fixed readings each."""
    cfg, prior = N.spatial(dom); random = bool(meta.get('random_sensor'))
    ds = HFDSensorSim(data_root, 'train' if random else 'test', load_config(cfg), device=meta['sensor_device'], prior_path=prior, random_sensor=random)
    if ds.config_sha != meta['sensor_config_sha']:
        raise ValueError('the run was trained with another sensor config')
    ds.img_list = [os.path.normpath(os.path.join(data_root, f)) for f in files]; batches = []
    for k in range(DRAWS):
        ds.set_epoch(k); it = torch.utils.data.DataLoader(ds, batch_size=BATCH, num_workers=8, collate_fn=ds.collate_fn)
        batches += [{q: b[q] for q in ('x', 'x0_hat', 's_post')} for b in it]
    tr = RegressionTrainer(device=device, loss_type=meta['args']['loss_type'], n_timesteps=1000)

    def loss(net):
        tot, n = 0.0, 0
        for b in batches:
            x, cond, scale = batch_to_cond(meta['mode'], b, ds.sigma_d, device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                l, _ = tr.get_loss(net, target_for(meta['mode'], x, cond['x0_hat'], scale), cond, loss_in_fp32=True)
            tot += float(l) * len(x); n += len(x)
        return tot / n
    return loss


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dom', required=True, choices=('F', 'V')); ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--data_root', default=DATA_ROOT); ap.add_argument('--epochs', type=int, default=100, help='the number of checkpoints a finished run must have')
    a = ap.parse_args(argv); device = torch.device(a.device); files = DEV.clean_files(a.dom, a.data_root); torch.backends.cuda.matmul.allow_tf32 = True
    for run in a.runs:
        out = os.path.join(run_dir(run), 'epoch_clean.json'); cks = checkpoints(run)
        if os.path.exists(out):
            raise FileExistsError(out)
        if [e for e, _ in cks] != list(range(1, a.epochs + 1)):
            raise ValueError(f'{run}: {len(cks)} checkpoints, not one for each of {a.epochs} epochs')
        t0, loss, val = time.time(), None, {}
        for e, p in cks:
            ck = torch.load(p, map_location='cpu', weights_only=False, mmap=True); meta = ck['meta']      # mmap: two thirds of a file is the optimizer
            if loss is None:
                loss = (diffusion_loss if meta['mode'] in W_MODES else regressor_loss)(meta, a.dom, files, device, a.data_root)
                net = build_residual_model(meta['mode'], int(meta['base_channels'])).to(device).eval(); sha = meta['prior_sha256']
            if meta['prior_sha256'] != sha:
                raise ValueError(f'{p}: another prior than the run\'s first checkpoint')
            net.load_state_dict(ck['model_state_dict']); val[e] = loss(net)
        best = min(val, key=val.get)
        with open(out + '.tmp', 'w') as f:
            json.dump(dict(run=run, epoch=best, loss=val, n_files=len(files), mode=meta['mode'], random_sensor=bool(meta.get('random_sensor')), git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S')), f, indent=1)
        os.replace(out + '.tmp', out)
        print(f'{run}: epoch {best} (loss {val[best]:.4f}; epoch {a.epochs}: {val[a.epochs]:.4f}), {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
