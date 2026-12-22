"""Development set of the Wiener-centred diffusion prior (spec 2026-12-22, ruling 1): monitoring cubes only.

No calibration cube, and on flowers no cube that shares a source image with a calibration or a test cube. The clean cubes are halved by source image
(HSI-Drive: recording run): rho is measured on one half, the reconstruction is scored on the other. Every design choice is made on these numbers; one
json line per run, epoch and setting is appended to --out.

    python scripts/sensor/dev_wiener_diffusion.py --dom F --runs uncond_w3_flower_s42_b64:50@42 regress_fam_l1_flower_spatial_s42_b64:50 --device cuda:2 --out dev.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.HFD_dataset import HFD_data  # noqa: E402
from data_loader.hfd_sensor_sim import HFDSensorSim, load_cube01  # noqa: E402
from data_loader.sensor_config import load_config  # noqa: E402
from data_loader.sensor_forward import guidance_operator  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, SUBSET, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from model.residual_wrapper import W_MODES, build_residual_model, compose, regress_forward  # noqa: E402
from scripts.paired_stats import source_image  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402

RHO_LEVELS = 12
BIN_GROUPS = {'0': (0, 1), '1-3': (1, 4), '4-15': (4, 16), '16+': (16, 10 ** 6)}
DIR_GROUPS = {'1-4': (0, 4), '5-8': (4, 8), '9+': (8, 64)}


def clean_files(dom, data_root=DATA_ROOT):
    """Relative paths of the monitoring cubes that may be used for development (sorted)."""
    if dom == 'V':
        with open(N.LISTS['V']) as f:
            L = json.load(f)
        return sorted(set(map(os.path.normpath, L['val'])) - set(map(os.path.normpath, L['calibration'] + L['test'])))
    val = HFD_data(data_path=data_root, train_mode='image', eval_ratio=0.1, split='test', data_format='image', type='Flower', R_n=1, sensor_down_sample_rate=1).img_list
    val = [os.path.normpath(os.path.relpath(f, data_root)) for f in val]
    with open(SUBSET) as f:
        gate = {source_image(g) for g in json.load(f)['files']}            # the 200 gate cubes hold every calibration and test cube
    return sorted(f for f in val if source_image(f) not in gate)


def split(files, n_dev, n_rho, seed=0):
    """(dev, rho): cubes of disjoint clusters, spread over the clusters round-robin."""
    rng = np.random.default_rng(seed); keys = sorted({source_image(f) for f in files}); keys = [keys[i] for i in rng.permutation(len(keys))]
    out = []
    for part, n in ((keys[::2], n_dev), (keys[1::2], n_rho)):
        by = [list(rng.permutation([f for f in files if source_image(f) == k])) for k in part]; got = []
        while len(got) < n and any(by):
            for b in by:
                if b and len(got) < n:
                    got.append(str(b.pop()))
        out.append(got)
    return out


def load_net(run, epoch, device):
    """epoch: '50', or '91-100' for the plain average of those checkpoints' weights."""
    lo, _, hi = str(epoch).partition('-'); avg = None; n = int(hi or lo) - int(lo) + 1
    for e in range(int(lo), int(hi or lo) + 1):
        ck = torch.load(os.path.join(RESULTS_ROOT, 'runs', run, f'checkpoint_epoch_{e}.pth'), map_location='cpu', weights_only=False)
        sd = {k: v.double() / n for k, v in ck['model_state_dict'].items()}
        avg = sd if avg is None else {k: avg[k] + v for k, v in sd.items()}
    m = build_residual_model(ck['meta']['mode'], int(ck['meta']['base_channels'])); m.load_state_dict({k: v.float() for k, v in avg.items()}); m.symmetry = ck['meta'].get('symmetry', 'square')
    return m.float().to(device).eval(), ck['meta']['mode']


def prior_net(net, field, dom, seed=''):
    """The image network under bf16, with the cube-mean networks of `seed` (train_cube_mean.py) if one is given."""
    from model.cube_mean import CubeMean
    if not seed:
        return WD.amp(net)
    part = CubeMean.load(field, torch.load(os.path.join(RESULTS_ROOT, 'cube_mean', f'cube_mean_{N.DOMS[dom]}_s{seed}.pt'), map_location='cpu', weights_only=False))
    if part.symmetry != net.symmetry:                                                    # the sampler turns both by the network's symmetry
        raise ValueError(f"the cube-mean part was trained with the turns {part.symmetry!r}, the image network with {net.symmetry!r}")
    return WD.amp(net, part)


def trainer_of(net, mode, field, device):
    """The trainer of a prior network from load_net: its mode and the symmetry it was trained with."""
    return WD.W_TRAINERS[mode](field, device, DiffusionTrainer(device=device, n_timesteps=1000).alpha_bars, symmetry=net.symmetry)


def rho_steps(trainer, n=RHO_LEVELS):
    return sorted(set(torch.searchsorted(torch.log(trainer.s), torch.linspace(float(trainer.s[0].log()), float(trainer.s[-1].log()), n, dtype=torch.float64,
                                                                             device=trainer.s.device)).clamp(max=trainer.n_timesteps - 1).tolist()))


def calibrated(net, trainer, files, data_root, batch=48):
    """(the prior network `net` (WD.amp) with its factors alpha, rho), both measured on the clean cubes `files`."""
    A = N_A(trainer.device)
    cube = lambda f: torch.einsum('dc,hwc->dhw', A, torch.as_tensor(2 * load_cube01(os.path.join(data_root, f)) - 1).to(A))
    alpha, rho = WD.calibrate(net, trainer, (torch.stack([cube(f) for f in files[i:i + batch]]) for i in range(0, len(files), batch)), rho_steps(trainer))
    return WD.amp(net.net, net.cube_mean, alpha), rho


def N_A(device):
    from data_loader.linear_estimate import expand_matrix
    return torch.as_tensor(expand_matrix()).to(device=device, dtype=torch.float64)


def energies(field, U, a, b):
    """Per cube: the products of two error fields a, b summed over everything, per bin group and per direction group."""
    p, f = field.dct(a), field.dct(b); idx = field.idx; q = p * f
    u, v = torch.einsum('ck,bcn->bkn', U, p), torch.einsum('ck,bcn->bkn', U, f); w = u * v
    out = {'all': q.sum((1, 2))}
    out.update({f'bin {k}': q[:, :, (idx >= lo) & (idx < hi)].sum((1, 2)) for k, (lo, hi) in BIN_GROUPS.items()})
    out.update({f'dir {k}': w[:, lo:hi].sum((1, 2)) for k, (lo, hi) in DIR_GROUPS.items()})
    return {k: x.cpu().numpy() for k, x in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dom', required=True, choices=('F', 'V')); ap.add_argument('--runs', nargs='+', required=True, help='run:epoch or run:first-last (averaged weights); @seed adds the cube-mean networks of that seed (B_W: train_cube_mean.py; a regressor: train_cube_mean_regressor.py, device 1)')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--out', required=True); ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--n_dev', type=int, default=64); ap.add_argument('--n_rho', type=int, default=96); ap.add_argument('--K', type=int, default=4)
    ap.add_argument('--steps', type=int, default=50); ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--settings', nargs='+', default=['device1:60', 'device1:40', 'device1:30', 'device1:20', 'device2:30']); ap.add_argument('--tag', default='')
    ap.add_argument('--rho', default='measured', choices=('measured', 'one'), help="'one': neither rho nor alpha")
    a = ap.parse_args(argv)
    from model.cube_mean_regressor import CubeMeanRegressor; from scripts.sensor.train_cube_mean_regressor import regressor_file                # they import this module
    dev = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True
    files = clean_files(a.dom, a.data_root); score, rho_files = split(files, a.n_dev, a.n_rho)
    print(f'{a.dom}: {len(files)} clean monitoring cubes; scored {len(score)} ({len(set(map(source_image, score)))} clusters), rho {len(rho_files)}', flush=True)
    cfg, prior = N.spatial(a.dom)
    field = WD.load_field(prior, dev)
    U = WD.SpectralWienerTrainer(field, dev, DiffusionTrainer(device=dev, n_timesteps=1000).alpha_bars).U
    nets = []
    for r in a.runs:
        run, ep = r.rsplit(':', 1); ep, _, cm = ep.partition('@'); net, mode = load_net(run, ep, dev); rho = part = tr = None
        if mode in W_MODES:
            tr = trainer_of(net, mode, field, dev); net = prior_net(net, field, a.dom, cm)
        elif cm:                                                                         # a regressor's own cube-mean part, trained on device 1
            part = CubeMeanRegressor.load(field, torch.load(regressor_file(a.dom, 'device1', cm), map_location='cpu', weights_only=False))
        if mode in W_MODES and a.rho == 'measured':
            net, rho = calibrated(net, tr, rho_files, a.data_root)
        run += '@' + cm if cm else ''
        nets.append((run, ep, net, tr, rho, part))
    for st in a.settings:
        device, snr = st.split(':')
        ds = HFDSensorSim(a.data_root, 'test', load_config(cfg), device=device, setting=dict(mode='sequential', snr_db=float(snr)), prior_path=prior)
        ds.img_list = [os.path.normpath(os.path.join(a.data_root, f)) for f in score]
        H, b = guidance_operator(ds.R, ds.A); items = [ds[i] for i in range(len(ds))]; res = {i: [] for i in range(len(nets))}; ref = []; t0 = time.time(); took = {}
        for i in range(0, len(items), a.batch):
            B = ds.collate_fn(items[i:i + a.batch]); x = B['x'].double().to(dev)
            m = WD.FieldMeasurement(np.asarray(H), np.asarray(b), B['y'].double().to(dev), float(B['sigma'][0])); W = WD.wiener(field, m); ref.append(energies(field, U, W - x, W - x))
            for j, (run, ep, net, tr, rho, part) in enumerate(nets):
                t1 = time.time()
                with torch.no_grad():
                    if tr is not None:
                        d = torch.stack([WD.posterior(net, tr, m, 1, a.steps, rho, first=k, cubes=range(i, i + len(x)), clamp=None)[0] for k in range(a.K)]) - x
                        mean = d.mean(0); e1 = energies(field, U, mean, mean)       # K draws; then K -> infinity: mean over pairs
                        e2 = {k: np.mean([energies(field, U, p, p)[k] for p in d], 0) for k in e1}
                        e = {k: (a.K * e1[k] - e2[k]) / (a.K - 1) for k in e1} if a.K > 1 else e1
                    else:
                        x0, s = B['x0_hat'].float().to(dev), B['s_post'].float().to(dev)
                        q = compose(x0, s, regress_forward(net, {'sensor': None, 'x0_hat': x0, 's_post': s})).double(); q = (part.replace(q, m) if part else q) - x; e = energies(field, U, q, q)
                res[j].append(e); took[j] = took.get(j, 0) + time.time() - t1
        cat = lambda L: {k: np.concatenate([p[k] for p in L]) for k in L[0]}
        w = cat(ref); n = 64 * 4096
        for j, (run, ep, *_r) in enumerate(nets):
            e = cat(res[j]); lr = 0.5 * np.log(np.maximum(e['all'], 1e-12) / w['all'])
            row = dict(tag=a.tag, dom=a.dom, setting=st, run=run, epoch=ep, ratio=float(np.exp(lr.mean())), rmse=float(50 * np.exp(0.5 * np.log(np.maximum(e['all'], 1e-12) / n).mean())),
                       rmse_W=float(50 * np.exp(0.5 * np.log(w['all'] / n).mean())), wins=int((lr < 0).sum()), n=len(lr), K=a.K, steps=a.steps, rho=a.rho,
                       energy={k: round(float(e[k].sum() / w[k].sum()), 3) for k in e}, share_W={k: round(float(w[k].sum() / w['all'].sum()), 3) for k in w}, sec=round(took[j], 1),
                       log_ratio=[round(float(v), 4) for v in lr], git_head=git_head())
            with open(a.out, 'a') as f:
                f.write(json.dumps(row) + '\n')
            print(f"{st:11s} {run}:{ep:8s} RMSE/W {row['ratio']:.3f} (W {row['rmse_W']:.3f} %)  energy {row['energy']}  {row['sec']} s", flush=True)
        print(f'  {st}: {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
