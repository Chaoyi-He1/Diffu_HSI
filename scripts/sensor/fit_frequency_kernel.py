"""Fit B+f's kernel for one prior network and one setting (spec 2026-12-21 spatial-linear-baseline): the error covariance of the
guided prior's output on the calibration cubes, one [64, 64] matrix per spatial-frequency bin (model/posterior_draw.py). The K
guided draws are saved next to it, so the pilot can score every variant on them. No test cube is touched; both files are
written once.

    python scripts/sensor/fit_frequency_kernel.py --uncond <ckpt> --sensor_config <cfg> --prior <npz> --file_lists <lists of a single dataset> \
        --sensor_device device1 --snr_db 30 --out <kernel.npz> --draws_out <draws.npz> --device cuda:0
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.hfd_residual import limit_worker_threads  # noqa: E402
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.sensor_config import CONFIG_PATH, check_prior_file, load_config, load_file_lists  # noqa: E402
from data_loader.sensor_forward import guidance_operator  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, PRIOR, git_head  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from model.guidance import LinearMeasurement, draw_guided  # noqa: E402
from model.posterior_draw import frequency_error_covariance, kernel_sha256  # noqa: E402
from scripts.sensor.fit_b_kernel import calibration_files  # noqa: E402
from scripts.sensor.sd_eval import N_TIMESTEPS, check_models  # noqa: E402


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--uncond', required=True); ap.add_argument('--out', required=True); ap.add_argument('--draws_out', required=True)
    ap.add_argument('--sensor_device', choices=['device1', 'device2'], default='device1'); ap.add_argument('--snr_db', type=float, required=True)
    ap.add_argument('--sensor_config', default=CONFIG_PATH); ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--file_lists', default=None, help="its 'calibration' files; default: the flower calibration cubes")
    ap.add_argument('--K', type=int, default=8); ap.add_argument('--pigdm_steps', type=int, default=50); ap.add_argument('--n_cubes', type=int, default=0)
    ap.add_argument('--batch_size', type=int, default=8); ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu'); ap.add_argument('--data_root', default=DATA_ROOT)
    return ap


@torch.no_grad()
def main(argv=None):
    a = get_parser().parse_args(argv)
    for p in (a.out, a.draws_out):
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; the kernel is fitted once')
    cfg, device, t0 = load_config(a.sensor_config), torch.device(a.device), time.time()
    check_prior_file(cfg, a.prior)
    models, prov = check_models(argparse.Namespace(methods=['B'], mode='sequential', uncond=a.uncond, regress=None, varhead=None, cond=None), cfg, device)
    trainer = DiffusionTrainer(device=device, n_timesteps=N_TIMESTEPS, loss_type='l1', prediction_type=prov['uncond']['prediction_type'], snr_gamma=None)
    ds = HFDSensorSim(a.data_root, 'test', cfg, device=a.sensor_device, setting=dict(mode='sequential', snr_db=a.snr_db), prior_path=a.prior)
    files = [os.path.join(a.data_root, f) for f in calibration_files()] if not a.file_lists else load_file_lists(a.file_lists, a.data_root)[0]['calibration']
    ds.img_list = files = files[:a.n_cubes or None]
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers, collate_fn=ds.collate_fn,
                                         worker_init_fn=limit_worker_threads)
    Hn, bn = guidance_operator(ds.R, ds.A)
    H, b = torch.from_numpy(np.asarray(Hn)), torch.from_numpy(np.asarray(bn))
    draws, truth, y, sigma = [], [], [], None
    for i, batch in enumerate(loader):
        sigma = float(batch['sigma'][0])
        d = draw_guided(models['B'], trainer, LinearMeasurement(H, b, batch['y'].float().to(device), None, sigma), tuple(batch['x'].shape), a.K, a.pigdm_steps, 'pigdm')
        draws.append(d.float().cpu().numpy()); truth.append(batch['x'].float().numpy()); y.append(batch['y'].float().numpy())
        print(f'batch {i + 1}/{len(loader)} ({time.time() - t0:.0f} s)', flush=True)
    draws, truth, y = np.concatenate(draws, 1), np.concatenate(truth), np.concatenate(y)
    resid = truth - draws.mean(0)
    S, bins = frequency_error_covariance(resid)
    rel = [os.path.relpath(f, a.data_root) for f in files]
    meta = dict(files=rel, n_cubes=len(rel), setting=dict(sensor_device=a.sensor_device, mode='sequential', snr_db=a.snr_db), sigma=sigma, K=a.K,
                pigdm_steps=a.pigdm_steps, uncond_sha256=prov['uncond']['sha256'], R_sha256=ds.sensor['sha256'], git_head=git_head(),
                created=time.strftime('%Y-%m-%dT%H:%M:%S'), seconds=time.time() - t0, sha256=kernel_sha256(S),
                mean_rmse_pct=float(50 * np.sqrt((resid.astype(np.float64) ** 2).mean((1, 2, 3))).mean()))
    for p, arr in ((a.draws_out, dict(draws=draws, truth=truth, y=y, files=np.array(rel), sigma=sigma, H=Hn, b=bn)),
                   (a.out, dict(Sigma_bins=S, bins=bins, meta=np.array(meta, dtype=object)))):
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        np.savez(p + '.tmp.npz', **arr); os.replace(p + '.tmp.npz', p)
    print(f"wrote {a.out}: {len(rel)} cubes, {len(S)} bins, guided mean RMSE {meta['mean_rmse_pct']:.3f} %, sha {meta['sha256'][:12]}")


if __name__ == '__main__':
    main()
