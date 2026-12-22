"""The pilot of the Wiener-centred diffusion spec (2026-12-22, sections 3 and 8) on the 68 calibration cubes of each dataset; no test cube is read.

Scores W, W_mix (the classical mixture of Gaussian fields), the regressors D_W and the diffusion prior B_W; B+ and B+f are taken from the pilot of the spatial-baseline spec (same cubes and readings).
All estimates are clamped to [-1, 1]. B_W: K = 32 seeds, 50 steps, rho from monitoring cubes (HSI-Drive: from other recording runs than the scored cubes'). Takes the gate decision; written once.
B_W has one run here and its interval holds no seed variance; the pilot supports no statement about B_W against D_W (ruling 1).

    python scripts/sensor/pilot_wiener_diffusion.py --device cuda:2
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
from data_loader.field_mixture import FieldMixture, load_field_mixture  # noqa: E402
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.sensor_config import SENSOR_DIR, load_config  # noqa: E402
from data_loader.sensor_forward import guidance_operator  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from model.residual_wrapper import compose, regress_forward  # noqa: E402
from scripts.paired_stats import source_image  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_spatial_baseline import MEAN, contrast, geo, over_settings, winner  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS  # noqa: E402
from scripts.sensor.pilot_spatial_repair import halves, rmse  # noqa: E402
from scripts.sensor.select_epoch_clean import selected  # noqa: E402
from scripts.uq_eval import gaussian_metrics, sample_metrics  # noqa: E402

SPEC = 'docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md'
OUT, W1 = os.path.join(SENSOR_DIR, 'diag__p5_pilot.json'), os.path.join(SENSOR_DIR, 'diag__w1_pilot.json')
K, STEPS, N_RHO = 32, 50, 200
B_W = dict(F='uncond_w3_flower_s42_b64', V='uncond_w3_drive_s42_b64'); CUBE_MEAN_SEED = '42'      # the design fixed by ruling 9


def rho_sets(dom, files, data_root=DATA_ROOT):
    """[(bool [N] of scored cubes, monitoring cubes that measure rho for them)]. Flowers: the clean cubes share no image with the calibration cubes. HSI-Drive: the calibration cubes come from the
    monitoring runs, so the cubes are halved by run and each half takes rho from the runs of the other."""
    clean = DEV.clean_files(dom, data_root)
    if dom == 'F':
        return [(np.ones(len(files), bool), DEV.split(clean, 0, N_RHO)[1] + DEV.split(clean, N_RHO, 0)[0])]
    out, first = [], halves(files)
    for h in (first, ~first):
        runs = {source_image(f) for f, s in zip(files, h) if s}
        other = [f for f in clean if source_image(f) not in runs]
        got = DEV.split(other, N_RHO // 2, N_RHO // 2)
        out.append((h, got[0] + got[1]))
    return out


@torch.no_grad()
def score_setting(ds, nets, regressors, field, trainer, mixture, device, batch=17):
    """{method: per-cube RMSE} and {method: uncertainty metrics} of one setting; nets: [(mask of cubes, network, rho)]."""
    H, b = (np.asarray(a) for a in guidance_operator(ds.R, ds.A))
    r, u = {}, dict(W={}, B_W={})
    add = lambda k, v: r.setdefault(k, []).append(v)
    for i in range(0, len(ds), batch):
        j = np.arange(i, min(i + batch, len(ds))); B = ds.collate_fn([ds[int(q)] for q in j]); x = B['x'].to(device)
        m = WD.FieldMeasurement(H, b, B['y'].double().to(device), float(B['sigma'][0])); x0, s = B['x0_hat'].float().to(device), B['s_post'].float().to(device)
        W = WD.wiener(field, m).clamp(-1, 1); add('W', rmse(W, x))
        if mixture is not None:
            add('W_mix', rmse(mixture.estimate(H, b, B['y'].double().to(device), float(B['sigma'][0])).clamp(-1, 1), x))
        for name, net in regressors.items():
            add(name, rmse(compose(x0, s, regress_forward(net, {'sensor': None, 'x0_hat': x0, 's_post': s})), x))
        est, dr = torch.empty_like(x), torch.empty((K, *x.shape), device=device)
        for mask, net, rho in nets:
            q = np.flatnonzero(mask[j])
            if len(q):
                e, d = WD.posterior(net, trainer, m.take(torch.as_tensor(q, device=device)), K, STEPS, rho, cubes=j[q]); est[q], dr[:, q] = e.float(), d
        add('B_W', rmse(est, x)); add('B_W_plain_mean', rmse(dr.mean(0), x))
        for name, got in (('W', gaussian_metrics(W.float(), B['s_raw'].float().to(device), x)), ('B_W', sample_metrics(dr, x))):
            for k in ('crps', 'cov90', 'spread_ratio'):
                u[name].setdefault(k, []).extend(got[k])
    return {k: np.concatenate(v) for k, v in r.items()}, u


def gate(res):
    """The datasets on which B_W is more accurate than W over the four device-1 SNRs (interval below 1)."""
    return [d for d in N.DOMS if res['against_W'][f'{d}_B_W_{MEAN}']['hi'] < 0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--out', default=OUT); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the pilot is judged once')
    device = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True
    old = json.load(open(W1))
    res = dict(against_W={}, against_W_mix={}, against_D_W={}, geometric_mean_rmse={}, uncertainty={}, per_cube={}, runs={}, K=K, steps=STEPS)
    for dom in N.DOMS:
        cfg, prior = N.spatial(dom); files = old['per_cube'][dom]['files']
        with np.load(prior, allow_pickle=False) as z:
            field = WD.WienerField({k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}, device)
        dw = [N.dw_run(dom, s) for s in N.DW_SEEDS]; res['runs'][dom] = {r: selected(r) for r in [B_W[dom]] + dw}
        net, mode = DEV.load_net(B_W[dom], selected(B_W[dom]), device); net = DEV.prior_net(net, field, dom, CUBE_MEAN_SEED)
        trainer = WD.W_TRAINERS[mode](field, device, DiffusionTrainer(device=device, n_timesteps=1000).alpha_bars)
        nets = [(mask, net, DEV.measure_rho(net, trainer, fs, a.data_root)) for mask, fs in rho_sets(dom, files, a.data_root)]
        regs = {f'D_W:{r}': DEV.load_net(r, selected(r), device)[0] for r in dw}
        mix_path = os.path.join(RESULTS_ROOT, f'field_mixture_{N.DOMS[dom]}.npz'); mix, T = FieldMixture(load_field_mixture(mix_path), device), {}
        res.setdefault('mixture_sha256', {})[dom] = file_sha256(mix_path)
        for dev, snr in SETTINGS:
            ds = HFDSensorSim(a.data_root, 'test', load_config(cfg), device=dev, setting=dict(mode='sequential', snr_db=float(snr)), prior_path=prior)
            ds.img_list = [os.path.normpath(os.path.join(a.data_root, f)) for f in files]
            t0 = time.time(); r, u = score_setting(ds, nets, regs, field, trainer, mix, device); L = {k: np.log(v) for k, v in r.items()}
            T[(dev, snr)] = dict(W=[L['W']], W_mix=[L['W_mix']], B_W=[L['B_W']], B_W_plain_mean=[L['B_W_plain_mean']], D_W=[L[k] for k in regs],
                                 **{k: [np.asarray(v) for v in old['per_cube'][dom]['log_rmse'][f'{k}_{dev}_{snr}']] for k in ('Bp', 'Bf')})
            res['uncertainty'][f'{dom}_{dev}_{snr}'] = {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in u.items()}
            print(dom, dev, snr, {k: round(geo(v), 3) for k, v in T[(dev, snr)].items()}, res['uncertainty'][f'{dom}_{dev}_{snr}'], f'{time.time() - t0:.0f} s', flush=True)
        S = {k: over_settings(lambda d, q, k=k: T[(d, q)][k]) for k in T[SETTINGS[0]]}
        res['per_cube'][dom] = dict(files=files, log_rmse={f'{k}_{d}_{q}': [r.tolist() for r in T[(d, q)][k]] for d, q in SETTINGS for k in T[(d, q)]})
        for key in S['W']:
            for ref in ('W', 'W_mix', 'D_W'):
                for k in S:
                    if k != ref:
                        e = contrast(S[k][key], S[ref][key], files); res[f'against_{ref}'][f'{dom}_{k}_{key}'] = dict(e, verdict=winner(e, k, ref))
            res['geometric_mean_rmse'][f'{dom}_{key}'] = {k: geo(v[key]) for k, v in S.items()}
    res.update(gate=gate(res), spec=SPEC, git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for ref in ('W', 'W_mix', 'D_W'):
        for k, e in res[f'against_{ref}'].items():
            if '_B_W_' in k and 'plain' not in k:
                print(f"{k:32s} / {ref} {e['ratio']:.3f} [{e['ratio_lo']:.3f}, {e['ratio_hi']:.3f}] {e['verdict']}")
    print('gate open for', res['gate'], '| wrote', a.out)


if __name__ == '__main__':
    main()
