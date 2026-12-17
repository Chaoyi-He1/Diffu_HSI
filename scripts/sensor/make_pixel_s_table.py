"""Phase 3c: the residual-scale table of one pixel-pattern setting (spec 2026-12-17).

RMS of x - centre per band on the trainer scale, the centre being L_interp_plain (the interpolated readings through the
sequential MMSE), separately for the measured and the unmeasured pixels, over N evenly spaced TRAINING files at epoch 0.
Training (main_2d_residual_fsdp.py --s_table) standardises the target with it and stores it in the checkpoint's meta, so
the evaluation needs no file. Written once; an existing file is refused.

    python scripts/sensor/make_pixel_s_table.py --scenario stride_4_30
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
from data_loader.scenarios import scenario_sha  # noqa: E402
from data_loader.sensor_config import CONFIG_PATH, SENSOR_DIR, load_config, training_sha  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, PRIOR, git_head  # noqa: E402
from scripts.sensor.scenarios_3b import SCENARIOS  # noqa: E402


def residual_scale(items):
    """items: an iterable of (x [H, W, C], centre [H, W, C], measured [H, W] bool) -> dict(measured=[C], unmeasured=[C]),
    the RMS of x - centre pooled over the pixels of each kind."""
    tot, cnt = {True: 0.0, False: 0.0}, {True: 0, False: 0}
    for x, centre, measured in items:
        e2 = (np.asarray(x, np.float64) - np.asarray(centre, np.float64)) ** 2
        for k, sel in ((True, measured), (False, ~measured)):
            tot[k] = tot[k] + e2[sel].sum(0)
            cnt[k] += int(sel.sum())
    if not cnt[True] or not cnt[False]:
        raise ValueError(f'need measured and unmeasured pixels, got {cnt[True]} and {cnt[False]}')
    return dict(measured=np.sqrt(tot[True] / cnt[True]), unmeasured=np.sqrt(tot[False] / cnt[False]))


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scenario', required=True, choices=sorted(SCENARIOS))
    ap.add_argument('--n_files', type=int, default=500)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--sensor_config', default=CONFIG_PATH)
    ap.add_argument('--data_root', default=DATA_ROOT); ap.add_argument('--prior', default=PRIOR)
    ap.add_argument('--out', default=None, help='default: <sensor dir>/s_table__<scenario>.json')
    return ap


def main(argv=None):
    args = get_parser().parse_args(argv)
    out = args.out or os.path.join(SENSOR_DIR, f's_table__{args.scenario}.json')
    if os.path.exists(out):
        raise FileExistsError(f'{out} exists; a scale table is written once')
    s, cfg = SCENARIOS[args.scenario], load_config(args.sensor_config)
    ds = HFDSensorSim(args.data_root, 'train', cfg, setting=dict(mode='sequential', snr_db=s['snr_db']), prior_path=args.prior,
                      scenario=s['scenario'], centre='interp')
    n_train = len(ds.img_list)
    pick = np.unique(np.linspace(0, n_train - 1, min(args.n_files, n_train)).round().astype(int))
    ds.img_list = [ds.img_list[i] for i in pick]
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=args.num_workers, worker_init_fn=limit_worker_threads)
    t = residual_scale((np.asarray(it['x']), np.asarray(it['x0_hat']), np.asarray(it['measured'])[..., 0] > 0.5) for it in loader)
    rec = dict(scenario=s['scenario'], scenario_sha=scenario_sha(s['scenario']), snr_db=s['snr_db'],
               measured=t['measured'].tolist(), unmeasured=t['unmeasured'].tolist(), n_files=len(pick), n_train=n_train,
               rule='np.linspace over the sorted training list, epoch 0', sensor_config_sha=training_sha(cfg),
               R_sha256=ds.R_sha256, git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(out + '.tmp', 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(out + '.tmp', out)
    print(f"wrote {out}: rms measured {50 * float(np.sqrt(np.mean(t['measured'] ** 2))):.3f} %, "
          f"unmeasured {50 * float(np.sqrt(np.mean(t['unmeasured'] ** 2))):.3f} % of the [0, 1] range")


if __name__ == '__main__':
    main()
