"""Phase 3e diagnostic, reported only (spec 2026-12-19 mixture-prior regressor, section 5): on the 1,600 monitoring cubes (800 flower,
800 HSI-Drive; not test cubes) with the trainer's validation draws (training family, epoch 0, the same reading for every model), the
per-item RMSE of the mixture-prior joint regressor D_X, the pooled-prior joint regressor D_M and the domain's specialist, grouped by
domain, measurement mode and whether D_X's mixture weight on the cube's own component is right (>= 1/2). Written once.

    python scripts/sensor/diag_mixture_monitoring.py --device cuda:0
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
from data_loader.hfd_residual import limit_worker_threads  # noqa: E402
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.sensor_config import SENSOR_DIR, check_prior_file, load_config, load_file_lists, training_sha  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, PRIOR, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model.residual_wrapper import build_residual_model, compose, regress_forward  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor.compare_mixture_prior import DOMAIN_INDEX  # noqa: E402
from scripts.uq_eval import point_metrics  # noqa: E402

MODELS = dict(                                   # name -> (run, config, prior); the specialists are scored on their own domain only
    X=('regress_fam_l1_flowerdrive_mixprior_b64', 'config_flower_drive_mix.json', os.path.join(RESULTS_ROOT, 'linear_prior_mix_flower_drive.npz')),
    M=('regress_fam_l1_flowerdrive_b64', 'config_flower_drive.json', os.path.join(RESULTS_ROOT, 'linear_prior_flower_drive.npz')),
    F=('regress_fam_b64', 'config.json', PRIOR),
    V=('regress_fam_l1_drive_b64', 'config_drive.json', os.path.join(RESULTS_ROOT, 'linear_prior_drive.npz')))


def domain_of(path):
    return 'V' if 'HSI-Drive' in path else 'F'


@torch.no_grad()
def score(name, files, args, device):
    """Per-item RMSE (%) of model `name` on `files` with the training family's epoch-0 draws, and the items' mode / SNR / weights."""
    run, cfg_name, prior = MODELS[name]
    cfg = load_config(os.path.join(SENSOR_DIR, cfg_name))
    check_prior_file(cfg, prior)
    path = Q.ckpt(run, Q.best(run))
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['meta'].get('sensor_config_sha') != training_sha(cfg) or ck['meta'].get('mode') != 'regress_fam':
        raise ValueError(f'{path} is not a regress_fam checkpoint of {cfg_name}')
    model = build_residual_model('regress_fam', int(ck['meta']['base_channels']))
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model = model.float().to(device).eval()
    ds = HFDSensorSim(args.data_root, 'test', cfg, device='device1', prior_path=prior)    # setting None: the training family
    ds.img_list = list(files)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
                                         collate_fn=ds.collate_fn, worker_init_fn=limit_worker_threads)
    out = dict(rmse=[], snapshot=[], snr_db=[], w=[])
    for b in loader:
        x0, s = b['x0_hat'].to(device), b['s_post'].to(device)
        xh = compose(x0, s, regress_forward(model, {'sensor': None, 'x0_hat': x0, 's_post': s}))
        out['rmse'] += point_metrics(xh, b['x'].to(device))['rmse_pct']
        out['snapshot'] += b['snapshot'].tolist(); out['snr_db'] += b['snr_db'].tolist()
        out['w'] += b['w_mix'].tolist() if 'w_mix' in b else [None] * len(b['x'])
    return out, dict(path=os.path.abspath(path), epoch=Q.best(run), sha256=file_sha256(path))


def summarise(files, scores):
    """Groups (domain, mode, weight right / wrong) -> n and mean RMSE of X, M and the specialist, mean log ratios to the specialist."""
    dom = [domain_of(f) for f in files]
    spec = [scores[d]['rmse'][i] for i, d in enumerate(dom)]
    for k in ('M', 'F', 'V'):
        if any(a != b for a, b in zip(scores['X']['snapshot'], scores[k]['snapshot'])) or \
                any(a != b for a, b in zip(scores['X']['snr_db'], scores[k]['snr_db'])):
            raise ValueError(f'model {k} saw other measurement settings than X')
    right = [scores['X']['w'][i][DOMAIN_INDEX[d]] >= 0.5 for i, d in enumerate(dom)]
    groups = {}
    for i, d in enumerate(dom):
        key = f"{d}_{'snapshot' if scores['X']['snapshot'][i] else 'sequential'}_{'right' if right[i] else 'wrong'}"
        groups.setdefault(key, []).append(i)
    res = {}
    for key, idx in sorted(groups.items()):
        x = np.array([scores['X']['rmse'][i] for i in idx]); m = np.array([scores['M']['rmse'][i] for i in idx])
        s = np.array([spec[i] for i in idx])
        res[key] = dict(n=len(idx), X=float(x.mean()), M=float(m.mean()), specialist=float(s.mean()),
                        log_X_spec=float(np.mean(np.log(x / s))), log_M_spec=float(np.mean(np.log(m / s))))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--num_workers', type=int, default=8); ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'diag__p3e_monitoring.json'))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the diagnostic is taken once')
    lists, info = load_file_lists(os.path.join(SENSOR_DIR, 'lists_flower_drive.json'), a.data_root)
    files = lists['val']
    device = torch.device(a.device)
    scores, prov = {}, {}
    for k in ('X', 'M'):
        scores[k], prov[k] = score(k, files, a, device)
    for k in ('F', 'V'):                         # each specialist on its own domain's items, placed back in file order
        idx = [i for i, f in enumerate(files) if domain_of(f) == k]
        s, prov[k] = score(k, [files[i] for i in idx], a, device)
        full = dict(rmse=[None] * len(files), snapshot=list(scores['X']['snapshot']), snr_db=list(scores['X']['snr_db']))
        for j, i in enumerate(idx):
            full['rmse'][i] = s['rmse'][j]
            if s['snapshot'][j] != full['snapshot'][i] or s['snr_db'][j] != full['snr_db'][i]:
                raise ValueError(f'specialist {k} saw another measurement setting on {files[i]}')
        scores[k] = full
    res = dict(groups=summarise(files, scores), n=len(files), lists=info, checkpoints=prov, git_head=git_head(),
               created=time.strftime('%Y-%m-%dT%H:%M:%S'), spec='docs/superpowers/specs/2026-12-19-mixture-prior-regressor-design.md section 5')
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for k, g in res['groups'].items():
        print(f"{k:24s} n {g['n']:4d}  X {g['X']:6.3f}  M {g['M']:6.3f}  spec {g['specialist']:6.3f}  "
              f"X/spec {np.exp(g['log_X_spec']):.3f}  M/spec {np.exp(g['log_M_spec']):.3f}")
    print('wrote', a.out)


if __name__ == '__main__':
    main()
