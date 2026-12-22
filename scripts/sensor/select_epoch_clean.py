"""The epoch rule of Phase 5 (spec 2026-12-22 wiener-centred-diffusion, rulings 4 and 8): the saved epoch with the lowest loss on the CLEAN monitoring cubes
(dev_wiener_diffusion.clean_files: no calibration cube, and on flowers no cube that shares a source image with a calibration or an old test cube).

Every checkpoint of a run sees the same readings / noise. A diffusion prior: LEVELS noise draws per cube from its own training distribution of levels.
A regressor: DRAWS readings per cube from its training family; one trained with --random_sensor is read under that rule too. Unturned cubes. The result
is written once to <run>/epoch_clean.json.
--with_part (regressors, ruling 9): the epoch for the network together with its cube-mean part (the file of its own seed): the same loss after the part
has replaced the cube mean of the estimate, on the sequential ones of the same readings, since the part reads no others. Written once to
<run>/epoch_clean_cm.json, with the sha256 of the part: the epoch belongs to that file only.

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
from data_loader.sensor_forward import guidance_operator  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.cube_mean_regressor import CubeMeanRegressor  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from model.regression_trainer import RegressionTrainer  # noqa: E402
from model.residual_wrapper import W_MODES, batch_to_cond, build_residual_model, compose, regress_forward, target_for  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.p5_networks import refuse_if_frozen  # noqa: E402
from scripts.sensor.train_cube_mean_regressor import regressor_file  # noqa: E402

LEVELS, DRAWS, BATCH = 4, 2, 48


def run_dir(run):
    return os.path.join(RESULTS_ROOT, 'runs', run)


def epoch_file(run, cm=False):
    return os.path.join(run_dir(run), 'epoch_clean_cm.json' if cm else 'epoch_clean.json')


def selected(run, part=None):
    """The epoch chosen for a run; part: the sha256 of the cube-mean file it is used with, and the epoch is the one chosen with that very file. The
    epoch file must exist and name this run."""
    path = epoch_file(run, part is not None)
    with open(path) as f:
        r = json.load(f)
    if r['run'] != run:
        raise ValueError(f"{path} belongs to {r['run']}, not to {run}")
    if part is not None and (r.get('cube_mean') or {}).get('sha256') != part:
        raise ValueError(f"{path}: the epoch was chosen with the cube-mean file {r.get('cube_mean')}, not with the one in use ({part})")
    return int(r['epoch'])


def checkpoints(run):
    return sorted((int(re.search(r'_(\d+)\.pth$', p).group(1)), p) for p in glob.glob(os.path.join(run_dir(run), 'checkpoint_epoch_*.pth')))


def diffusion_loss(meta, dom, files, device, data_root):
    """f(net) -> mean loss over the cubes and LEVELS fixed noise draws each."""
    field = field_of(dom, device); A = DEV.N_A(device)
    tr = WD.W_TRAINERS[meta['mode']](field, device, DiffusionTrainer(device=device, n_timesteps=1000).alpha_bars, augment=False)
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


def field_of(dom, device):
    with np.load(N.spatial(dom)[1], allow_pickle=False) as z:
        return WD.WienerField({k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}, device)


def part_means(part, ds, start, batch, device):
    """[B, 64]: the cube means the part gives for the items start, start + 1, ... of the data set's epoch, each read by its own sensor; nan for a snapshot item. They
    do not depend on the estimate they are put into."""
    out = torch.full((len(batch['x']), part.field.C), float('nan'), dtype=torch.float64, device=device)
    for i in range(len(out)):
        if float(batch['snapshot'][i]) == 0:
            drawn = ds.draw_matrix(start + i, 'sequential'); H, b = guidance_operator(ds.R if drawn is None else drawn[0], ds.A); y = batch['y'][i:i + 1]
            m = WD.FieldMeasurement(np.asarray(H), np.asarray(b), (y if drawn is None else y[:, drawn[1]]).double().to(device), float(batch['sigma'][i]))
            f = part.field; out[i] = part.replace(torch.zeros((1, f.C, f.H, f.W), dtype=torch.float64, device=device), m)[0].mean((1, 2))
    return out


def regressor_loss(meta, dom, files, device, data_root, part=None):
    """f(net) -> mean loss over the cubes and DRAWS fixed readings each. part: a CubeMeanRegressor; the loss is then that of the estimate with the part's
    cube mean, on the sequential readings."""
    cfg, prior = N.spatial(dom); random = bool(meta.get('random_sensor'))
    ds = HFDSensorSim(data_root, 'train' if random else 'test', load_config(cfg), device=meta['sensor_device'], prior_path=prior, random_sensor=random)
    if ds.config_sha != meta['sensor_config_sha']:
        raise ValueError('the run was trained with another sensor config')
    ds.img_list = [os.path.normpath(os.path.join(data_root, f)) for f in files]; batches = []
    for k in range(DRAWS):
        ds.set_epoch(k); it = torch.utils.data.DataLoader(ds, batch_size=BATCH, num_workers=8, collate_fn=ds.collate_fn)
        for i, b in enumerate(it):
            batches.append({q: b[q] for q in ('x', 'x0_hat', 's_post')})
            if part is not None:
                mean = part_means(part, ds, i * BATCH, b, device); on = torch.isfinite(mean[:, 0]).cpu()
                batches[-1] = dict({q: v[on] for q, v in batches[-1].items()}, mean=mean[on.to(device)])
    tr = RegressionTrainer(device=device, loss_type=meta['args']['loss_type'], n_timesteps=1000)

    def loss(net):
        tot, n = 0.0, 0
        for b in batches:
            x, cond, scale = batch_to_cond(meta['mode'], b, ds.sigma_d, device); target = target_for(meta['mode'], x, cond['x0_hat'], scale)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                if part is None:
                    l, _ = tr.get_loss(net, target, cond, loss_in_fp32=True)
                else:
                    r = regress_forward(net, cond).float()
            if part is not None:                 # composed, then its cube mean replaced, then clamped
                e = compose(cond['x0_hat'], scale, r).double(); e = (e + (b['mean'] - e.mean((2, 3)))[:, :, None, None]).clamp(-1, 1).float()
                d = (e - cond['x0_hat']) / scale - target; l = d.abs().mean() if tr.loss_type == 'l1' else (d ** 2).mean()
            tot += float(l) * len(x); n += len(x)
        return tot / n
    return loss


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dom', required=True, choices=('F', 'V')); ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--epochs', type=int, default=100, help='the number of checkpoints a finished run must have')
    ap.add_argument('--with_part', action='store_true', help='regressors: the epoch for the network together with its cube-mean part')
    a = ap.parse_args(argv); refuse_if_frozen(a.dom); prior_sha = file_sha256(N.spatial(a.dom)[1]); device = torch.device(a.device)
    files = DEV.clean_files(a.dom, a.data_root); torch.backends.cuda.matmul.allow_tf32 = True
    for run in a.runs:
        out = epoch_file(run, a.with_part); cks = checkpoints(run); part_file = None
        if os.path.exists(out):
            raise FileExistsError(out)
        if [e for e, _ in cks] != list(range(1, a.epochs + 1)):
            raise ValueError(f'{run}: {len(cks)} checkpoints, not one for each of {a.epochs} epochs')
        t0, loss, val = time.time(), None, {}
        for e, p in cks:
            ck = torch.load(p, map_location='cpu', weights_only=False, mmap=True); meta = ck['meta']      # mmap: two thirds of a file is the optimizer
            if meta['prior_sha256'] != prior_sha:
                raise ValueError(f'{p}: trained with another prior than that of dataset {a.dom}')
            if loss is None:
                net = build_residual_model(meta['mode'], int(meta['base_channels'])).to(device).eval(); extra = {}
                if a.with_part:
                    if meta['mode'] in W_MODES:
                        raise ValueError(f'{run}: --with_part is for regressors')
                    part_file = regressor_file(a.dom, 'random' if meta.get('random_sensor') else 'device1', meta['args']['seed'])
                    st = torch.load(part_file, map_location='cpu', weights_only=False)
                    if (st['dom'], st['seed'], st['prior_sha256']) != (a.dom, meta['args']['seed'], prior_sha):
                        raise ValueError(f'{part_file} does not belong to {run}')
                    extra = dict(part=CubeMeanRegressor.load(field_of(a.dom, device), st))
                loss = (diffusion_loss if meta['mode'] in W_MODES else regressor_loss)(meta, a.dom, files, device, a.data_root, **extra)
            net.load_state_dict(ck['model_state_dict']); val[e] = loss(net)
        best = min(val, key=val.get)
        res = dict(run=run, dom=a.dom, epoch=best, loss=val, files=files, prior_sha256=prior_sha, mode=meta['mode'], random_sensor=bool(meta.get('random_sensor')),
                   cube_mean=part_file and dict(path=os.path.relpath(part_file, RESULTS_ROOT), sha256=file_sha256(part_file)), git_head=git_head(),
                   created=time.strftime('%Y-%m-%dT%H:%M:%S'))
        with open(out + '.tmp', 'w') as f:
            json.dump(res, f, indent=1)
        os.replace(out + '.tmp', out)
        print(f"{run}{' with its cube-mean part' if a.with_part else ''}: epoch {best} (loss {val[best]:.4f}; epoch {a.epochs}: {val[a.epochs]:.4f}), "
              f'{time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
