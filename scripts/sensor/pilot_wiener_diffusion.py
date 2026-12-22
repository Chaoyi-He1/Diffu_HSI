"""The pilot of the Wiener-centred diffusion spec (2026-12-22, sections 3 and 8) on the 68 calibration cubes of each dataset; no test cube is read.

Scores W, W_mix (the classical mixture of Gaussian fields), the regressors D_W and the diffusion prior B_W; B+ and B+f are taken from the pilot of the spatial-baseline spec (same cubes and readings).
All estimates are clamped to [-1, 1]. B_W: K = 32 seeds, 50 steps, alpha and rho from monitoring cubes (HSI-Drive: from other recording runs than the scored cubes'). Takes the gate decision; written once.
B_W has one run here and its interval holds no seed variance; the pilot supports no statement about B_W against D_W (ruling 7), so that comparison gets no verdict.
Everything both datasets need is loaded and checked before the first calibration cube is read. The scores of every finished setting are kept in <out>.partial; a run that was cut off goes on from there, but
only with exactly the same files.

    python scripts/sensor/pilot_wiener_diffusion.py --device cuda:2
"""
import argparse
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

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
from model.cube_mean import CubeMean  # noqa: E402
from model.residual_wrapper import compose, regress_forward  # noqa: E402
from scripts.paired_stats import source_image  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_spatial_baseline import MEAN, contrast, geo, over_settings, seed_variance, winner  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS  # noqa: E402
from scripts.sensor.pilot_spatial_repair import halves, rmse  # noqa: E402
from scripts.sensor.select_epoch_clean import selected  # noqa: E402
from scripts.sensor.train_cube_mean import mean_file  # noqa: E402
from scripts.uq_eval import gaussian_metrics, sample_metrics  # noqa: E402

SPEC = 'docs/superpowers/specs/2026-12-22-wiener-centred-diffusion-design.md'
OUT, W1 = os.path.join(SENSOR_DIR, 'diag__p5_pilot.json'), os.path.join(SENSOR_DIR, 'diag__w1_pilot.json')
K, STEPS, N_RHO = 32, 50, 200                    # N_RHO: HSI-Drive, per half; flowers: all clean cubes
B_W = dict(F='uncond_w3_flower_s42_b64', V='uncond_w3_drive_mirror_s42_b64'); CUBE_MEAN_SEED = 42        # the design fixed by ruling 10
NO_VERDICT = 'none: one run of B_W, and D_W without augmentation or a cube-mean part (ruling 7)'


def rho_sets(dom, files, data_root=DATA_ROOT):
    """[(bool [N] of scored cubes, monitoring cubes that measure rho for them)]. Flowers: the clean cubes share no image with the calibration cubes. HSI-Drive: the calibration cubes come from the
    monitoring runs, so the cubes are halved by run and each half takes rho from the runs of the other."""
    clean = DEV.clean_files(dom, data_root)
    if dom == 'F':
        return [(np.ones(len(files), bool), clean)]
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


def load_all(dom, old, device, data_root=DATA_ROOT):
    """Everything the scoring of a dataset needs, and the sha256 of every file. rho is measured here, on monitoring cubes."""
    cfg, prior = N.spatial(dom); files = old['per_cube'][dom]['files']; log = old['per_cube'][dom]['log_rmse']; sha = dict(prior=file_sha256(prior))
    need = [f'{k}_{d}_{q}' for k in ('Bp', 'Bf') for d, q in SETTINGS]; absent = [k for k in need if k not in log] + [f for f in files if not os.path.exists(os.path.join(data_root, f))]
    if absent:
        raise ValueError(f'{dom}: missing {absent[:4]}')
    field = WD.load_field(prior, device)

    def net(run, seed):
        epoch = selected(run); path = os.path.join(RESULTS_ROOT, 'runs', run, f'checkpoint_epoch_{epoch}.pth'); meta = torch.load(path, map_location='cpu', weights_only=False, mmap=True)['meta']
        if (meta['prior_sha256'], meta['args']['seed']) != (sha['prior'], seed):
            raise ValueError(f'{run}: made with another prior or seed')
        sha[run] = dict(epoch=epoch, sha256=file_sha256(path))
        return DEV.load_net(run, epoch, device)
    path = mean_file(dom, CUBE_MEAN_SEED); st = torch.load(path, map_location='cpu', weights_only=False)
    if (st['dom'], st['seed'], st['prior_sha256']) != (dom, CUBE_MEAN_SEED, sha['prior']):
        raise ValueError(f'{path} does not belong to {dom}')
    unet, mode = net(B_W[dom], 42); part = CubeMean.load(field, st); bw = WD.amp(unet, part); sha['cube_mean'] = file_sha256(path)
    if {unet.symmetry, part.symmetry} != {N.SYMMETRY[dom]}:
        raise ValueError(f'{dom}: trained with the turns {unet.symmetry!r} and {part.symmetry!r}, not {N.SYMMETRY[dom]!r}')
    trainer = DEV.trainer_of(unet, mode, field, device)
    regs = {f'D_W:{q}': net(N.dw_run(dom, q), q)[0] for q in N.DW_SEEDS}
    path = os.path.join(RESULTS_ROOT, f'field_mixture_{N.DOMS[dom]}.npz'); mix = FieldMixture(load_field_mixture(path), device); sha['mixture'] = file_sha256(path)
    sets = rho_sets(dom, files, data_root); nets = [(mask, *DEV.calibrated(bw, trainer, fs, data_root)) for mask, fs in sets]
    sha['rho_files'] = [hashlib.sha256('\n'.join(sorted(fs)).encode()).hexdigest() for _, fs in sets]
    at = DEV.rho_steps(trainer); table = lambda v: v[at].cpu().numpy().round(3).tolist()
    rho = [dict(n_scored=int(m.sum()), n_files=len(fs), steps=at, rho=table(q), alpha=table(n.alpha)) for (m, fs), (_, n, q) in zip(sets, nets)]
    return SimpleNamespace(cfg=cfg, prior=prior, files=files, field=field, trainer=trainer, nets=nets, regs=regs, mix=mix, sha=sha, rho=rho, old={k: log[k] for k in need})


def write(path, res):
    with open(path + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(path + '.tmp', path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--out', default=OUT); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv); partial = a.out + '.partial'
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the pilot is judged once')
    device = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True
    with open(W1) as f:
        old = json.load(f)
    D = {dom: load_all(dom, old, device, a.data_root) for dom in N.DOMS}; made_with = dict(networks={dom: d.sha for dom, d in D.items()}, K=K, steps=STEPS, git_head=git_head())
    kept = dict(made_with=made_with, scores={})
    if os.path.exists(partial):
        with open(partial) as f:
            kept = json.load(f)
        if kept['made_with'] != json.loads(json.dumps(made_with)):
            raise ValueError(f'{partial} was begun with other files: what to do needs a ruling')
    write(partial, kept)
    for dom, d in D.items():
        for dev, snr in SETTINGS:
            key = f'{dom}_{dev}_{snr}'
            if key not in kept['scores']:
                ds = HFDSensorSim(a.data_root, 'test', load_config(d.cfg), device=dev, setting=dict(mode='sequential', snr_db=float(snr)), prior_path=d.prior)
                ds.img_list = [os.path.normpath(os.path.join(a.data_root, f)) for f in d.files]
                t0 = time.time(); r, u = score_setting(ds, d.nets, d.regs, d.field, d.trainer, d.mix, device)
                kept['scores'][key] = dict(log_rmse={k: np.log(v).tolist() for k, v in r.items()}, uncertainty={m: {k: float(np.mean(v)) for k, v in q.items()} for m, q in u.items()}); write(partial, kept)
                print(key, f'scored in {time.time() - t0:.0f} s', flush=True)
    res = dict(against_W={}, against_W_mix={}, against_D_W={}, geometric_mean_rmse={}, uncertainty={k: v['uncertainty'] for k, v in kept['scores'].items()}, per_cube={},
               rho={dom: d.rho for dom, d in D.items()}, **made_with); S = {}
    for dom, d in D.items():
        T = {}
        for dev, snr in SETTINGS:
            L = {k: np.asarray(v) for k, v in kept['scores'][f'{dom}_{dev}_{snr}']['log_rmse'].items()}
            T[(dev, snr)] = dict({k: [L[k]] for k in ('W', 'W_mix', 'B_W', 'B_W_plain_mean')}, D_W=[L[k] for k in d.regs], **{k: [np.asarray(v) for v in d.old[f'{k}_{dev}_{snr}']] for k in ('Bp', 'Bf')})
        S[dom] = {k: over_settings(lambda q, n, k=k: T[(q, n)][k]) for k in T[SETTINGS[0]]}
        res['per_cube'][dom] = dict(files=d.files, log_rmse={f'{k}_{q}_{n}': [r.tolist() for r in T[(q, n)][k]] for q, n in SETTINGS for k in T[(q, n)]})
    for dom, d in D.items():
        for key in S[dom]['W']:
            pooled = seed_variance(*(S[q]['D_W'][key] for q in S)); var = lambda k: pooled if k == 'D_W' else None        # as in pilot_spatial_repair.py
            for ref in ('W', 'W_mix', 'D_W'):
                for k in S[dom]:
                    if k != ref:
                        e = contrast(S[dom][k][key], S[dom][ref][key], d.files, var_a=var(k), var_b=var(ref))
                        res[f'against_{ref}'][f'{dom}_{k}_{key}'] = dict(e, verdict=NO_VERDICT if {k, ref} == {'D_W', 'B_W'} else winner(e, k, ref))
            res['geometric_mean_rmse'][f'{dom}_{key}'] = {k: geo(v[key]) for k, v in S[dom].items()}
    res.update(gate=gate(res), spec=SPEC, created=time.strftime('%Y-%m-%dT%H:%M:%S')); write(a.out, res); os.remove(partial)
    for ref in ('W', 'W_mix', 'D_W'):
        for k, e in res[f'against_{ref}'].items():
            if '_B_W_' in k and 'plain' not in k:
                print(f"{k:32s} / {ref} {e['ratio']:.3f} [{e['ratio_lo']:.3f}, {e['ratio_hi']:.3f}] {'' if e['verdict'] is NO_VERDICT else e['verdict']}")
    print('gate open for', res['gate'], '| wrote', a.out)


if __name__ == '__main__':
    main()
