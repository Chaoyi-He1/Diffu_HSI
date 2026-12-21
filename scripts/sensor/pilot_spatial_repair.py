"""The pilot of the spatial-baseline spec (2026-12-21, part B) on the 68 calibration cubes of each dataset; no test cube is read.

Scores L, W, the original regressors D, the regressors D_W trained around W, and three last steps on the same K guided draws of the
diffusion prior: B+ (the existing pixel kernel), B+f with the kernel fitted at the setting itself and B+f with the 20 dB device-1
kernel. Both frequency kernels are cross-fitted: the cubes are halved by source image / recording run, each half is scored with the
kernel of the other. The diffusion estimates are posterior means (no sampling noise). Takes the gate decision; written once.

    python scripts/sensor/pilot_spatial_repair.py --device cuda:0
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
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.sensor_config import SENSOR_DIR, load_config  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, git_head  # noqa: E402
from model.posterior_draw import frequency_draw, frequency_error_covariance, load_kernel  # noqa: E402
from model.residual_wrapper import build_residual_model, compose, regress_forward  # noqa: E402
from scripts.paired_stats import source_image  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_spatial_baseline import MEAN, SPEC, contrast, geo, over_settings, seed_variance, winner  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS  # noqa: E402

OUT = os.path.join(SENSOR_DIR, 'diag__w1_pilot.json')
D_RUNS = dict(F=['regress_fam_l1_flower_rerun_b64'] + [f'regress_fam_l1_s{s}_b64' for s in (43, 44, 45, 46, 47)],
              V=['regress_fam_l1_drive_b64', 'regress_fam_l1_drive_s43_b64'])
PIXEL_KERNEL = dict(F='b_kernel.npz', V='b_kernel_drive.npz')


def rmse(a, x):
    """Per-cube RMSE in % of the range; a, x [N, C, H, W] on the trainer scale."""
    d = torch.as_tensor(a).double().cpu() - torch.as_tensor(x).double().cpu()
    return 50.0 * torch.sqrt((d ** 2).mean((1, 2, 3))).numpy()


def halves(files, seed=0):
    """bool [N]: which cubes belong to the first half; whole clusters, dealt in random order to the smaller half."""
    keys = [source_image(f) for f in files]
    size, first = [0, 0], {}
    for k in np.random.default_rng(seed).permutation(sorted(set(keys))).tolist():
        h = int(size[1] < size[0]); first[k] = h == 0; size[h] += keys.count(k)
    return np.array([first[k] for k in keys])


def pixel_mean(s, H, b, y, sigma2, S):
    """B+'s component mean around s: posterior_draw without its noise."""
    f = dict(device=s.device, dtype=torch.float64)
    H, b, S = torch.as_tensor(H).to(**f), torch.as_tensor(b).to(**f), torch.as_tensor(S).to(**f)
    G = torch.linalg.solve(H @ S @ H.T + sigma2 * torch.eye(len(H), **f), H @ S).T
    r = y.to(**f) - b[None, :, None, None] - torch.einsum('oc,bchw->bohw', H, s.to(**f))
    return (s.to(**f) + torch.einsum('co,bohw->bchw', G, r)).clamp(-1, 1)


@torch.no_grad()
def diffusion_variants(z, z20, pixel_kernel, first, device):
    """{variant: per-cube RMSE} from the saved draws z of a setting and z20 of the 20 dB device-1 setting."""
    draws, y, x = (torch.from_numpy(z[k]).to(device) for k in ('draws', 'y', 'truth'))
    H, b, s2 = z['H'], z['b'], float(z['sigma']) ** 2
    out = dict(B=rmse(draws.double().mean(0), x), Bp=rmse(torch.stack([pixel_mean(d, H, b, y, s2, pixel_kernel) for d in draws]).mean(0), x))
    for name, src in (('Bf', z), ('Bf_20dB_kernel', z20)):
        resid, e = src['truth'] - src['draws'].mean(0), np.zeros(len(first))
        for h in (first, ~first):
            (S, bins), i = frequency_error_covariance(resid[~h]), np.flatnonzero(h)
            e[i] = rmse(torch.stack([frequency_draw(d[i], H, b, y[i], s2, S, bins) for d in draws.double()]).mean(0), x[i])
        out[name] = e
    return out


@torch.no_grad()
def regressors(ds, runs, device, batch=17):
    """(per-cube RMSE of the dataset's centre, [per-cube RMSE of each run])."""
    nets = []
    for r in runs:
        ck = torch.load(Q.ckpt(r, Q.best(r)), map_location='cpu', weights_only=False)
        if ck['meta']['sensor_config_sha'] != ds.config_sha:
            raise ValueError(f'{r} was trained with another sensor config than the one it is scored with')
        m = build_residual_model(ck['meta']['mode'], int(ck['meta']['base_channels'])); m.load_state_dict(ck['model_state_dict'])
        nets.append(m.float().to(device).eval())
    c, e = [], [[] for _ in nets]
    for i in range(0, len(ds), batch):
        b = ds.collate_fn([ds[j] for j in range(i, min(i + batch, len(ds)))])
        x0, s = b['x0_hat'].float().to(device), b['s_post'].float().to(device)
        c.append(rmse(x0, b['x']))
        for k, m in enumerate(nets):
            e[k].append(rmse(compose(x0, s, regress_forward(m, {'sensor': None, 'x0_hat': x0, 's_post': s})), b['x']))
    return np.concatenate(c), [np.concatenate(v) for v in e]


def gate(res):
    """Open if, on at least one dataset, D_W or B+f (own-setting kernel) is more accurate than W over the four SNRs."""
    who = [k for k in ('F_D_W', 'F_Bf', 'V_D_W', 'V_Bf') if res['against_W'][f'{k}_{MEAN}']['verdict'] != 'W' and res['against_W'][f'{k}_{MEAN}']['hi'] < 0]
    return dict(open=bool(who), by=who)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--device', default='cpu'); ap.add_argument('--out', default=OUT); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the pilot is judged once')
    device, res = torch.device(a.device), dict(against_W={}, D_W_over_D={}, Bf_over_Bp={}, geometric_mean_rmse={}, per_cube={})
    done = {}
    for dom in ('F', 'V'):
        T, files, z20 = {}, None, dict(np.load(N.kernel_file(dom, 'device1', 20, 'draws')))
        Sp, _ = load_kernel(os.path.join(SENSOR_DIR, PIXEL_KERNEL[dom]))
        for dev, snr in SETTINGS:
            z = dict(np.load(N.kernel_file(dom, dev, snr, 'draws')))
            rel = z['files'].tolist()
            files = files or rel
            if rel != files or z20['files'].tolist() != files:
                raise ValueError(f'{dom} {dev} {snr}: the saved draws are of other cubes')
            t = {}
            for which, (cfg, prior), runs in (('D', N.LINEAR[dom], D_RUNS[dom]), ('D_W', N.spatial(dom), [N.dw_run(dom, s) for s in N.DW_SEEDS])):
                ds = HFDSensorSim(a.data_root, 'test', load_config(cfg), device=dev, setting=dict(mode='sequential', snr_db=float(snr)), prior_path=prior)
                ds.img_list = [os.path.normpath(os.path.join(a.data_root, f)) for f in files]
                c, e = regressors(ds, runs, device)
                t.update({which: e, dict(D='L', D_W='W')[which]: [c]})
            t.update({k: [v] for k, v in diffusion_variants(z, z20, Sp, halves(files), device).items()})
            T[(dev, snr)] = {k: [np.log(r) for r in v] for k, v in t.items()}
            print(dom, dev, snr, {k: round(geo(v), 3) for k, v in T[(dev, snr)].items()}, flush=True)
        S = {k: over_settings(lambda d, q, k=k: T[(d, q)][k]) for k in T[SETTINGS[0]]}
        done[dom] = S, files
        res['per_cube'][dom] = dict(files=files, log_rmse={f'{k}_{d}_{q}': [r.tolist() for r in T[(d, q)][k]] for d, q in SETTINGS for k in T[(d, q)]})
    for dom, (S, files) in done.items():
        for key in S['W']:
            vw = seed_variance(done['F'][0]['D_W'][key], done['V'][0]['D_W'][key])       # ruling 1: D_W's seed variance over both datasets
            for k in ('D', 'Bp', 'D_W', 'Bf', 'Bf_20dB_kernel'):
                e = contrast(S[k][key], S['W'][key], files, var_a=vw if k == 'D_W' else None)
                res['against_W'][f'{dom}_{k}_{key}'] = dict(e, verdict=winner(e, k, 'W'))
            res['D_W_over_D'][f'{dom}_{key}'] = contrast(S['D_W'][key], S['D'][key], files, var_a=vw)
            res['Bf_over_Bp'][f'{dom}_{key}'] = contrast(S['Bf'][key], S['Bp'][key], files)
            res['geometric_mean_rmse'][f'{dom}_{key}'] = {k: geo(v[key]) for k, v in S.items()}
    res.update(gate=gate(res), runs=dict(D=D_RUNS, D_W={d: [N.dw_run(d, s) for s in N.DW_SEEDS] for d in N.DOMS}), spec=SPEC, git_head=git_head(),
               created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for k, e in res['against_W'].items():
        print(f"{k:32s} / W {e['ratio']:.3f} [{e['ratio_lo']:.3f}, {e['ratio_hi']:.3f}] {e['verdict']}")
    print('gate', res['gate'], '| wrote', a.out)


if __name__ == '__main__':
    main()
