"""The floor of the regressor's error map in version P (spec 2026-12-23 one-model-three-datasets, section 3): 1 % or 0.4 % of the range, decided once, on monitoring cubes.

After the two pilot runs (D_P of fold 0, 5 epochs, one per floor; p6_queue.py --stage pilot) the networks of epoch 5 reconstruct 64 monitoring cubes of each dataset at device 1, 60, 40, 30 and
20 dB: the network alone (no cube-mean part, no factors), averaged over left-right turns, clamped to the range. The floor with the lower mean log RMSE (over cubes, SNRs and then the three
datasets) wins. The readings and W are the same for both. Written once to p6_domains.ROOT6/floor_pilot.json; p6_make_fields.py --what pooled_config reads its 'winner'.

    python scripts/sensor/p6_floor_pilot.py --device cuda:0
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.sensor_config import TRAIN_KEYS, check_prior_file, load_config  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from scripts.sensor import eval_wiener_diffusion as E  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import select_epoch_clean as SEL  # noqa: E402
from scripts.sensor.p6_select_epoch import joint_sha, weights  # noqa: E402

FOLD, EPOCH, N_CUBES = 0, 5, 64


def pilot_file():
    return os.path.join(D6.ROOT6, 'floor_pilot.json')


def pilot_run(floor):
    return f'regress_fam_l1_jointP_f{FOLD}_floor{floor:g}_pilot'


def network(floor, device):
    """(the pilot's network at its last epoch, provenance)"""
    path = os.path.join(SEL.run_dir(pilot_run(floor)), f'checkpoint_epoch_{EPOCH}.pth'); joint = joint_sha('P', FOLD, floor)
    state, meta = weights(path, EPOCH, dict(mode='regress_fam', seed=D6.POOLED_SEEDS[FOLD][0], num_epochs=EPOCH, loss_type='l1', sensor_device='device1', augment_cubes=True,
                                            sequential_only=True, prior_sha256=joint, sensor_config_sha=joint))
    net = E.build(SimpleNamespace(device=device), dict(meta=meta, model_state_dict=state))
    return net, dict(run=pilot_run(floor), path=os.path.relpath(path, RESULTS_ROOT), sha256=file_sha256(path), joint_sha256=joint)


@torch.no_grad()
def log_rmse(net, config, prior, files, setting, device, data_root):
    """[n]: log RMSE in % of the range."""
    sensor, snr = setting.split('_'); turns = torch.tensor([[False, False, False], [False, True, False]], device=device); out = []
    ds = HFDSensorSim(data_root, 'test', config, device=sensor, setting=dict(mode='sequential', snr_db=float(snr)), prior_path=prior)
    ds.img_list = [os.path.normpath(os.path.join(data_root, f)) for f in files]
    for B in torch.utils.data.DataLoader(ds, batch_size=E.CHUNK, num_workers=E.WORKERS, collate_fn=ds.collate_fn):
        x, W, s = (B[q].to(device) for q in ('x', 'x0_hat', 's_post'))
        out.append(np.log(E.rmse_pct(E.Regressor.averaged(SimpleNamespace(turns=turns, net_cm=net), W, s).clamp(-1, 1), x)))
    return np.concatenate(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('--device', default='cuda:0'); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv); device, out, t0 = torch.device(a.device), pilot_file(), time.time()
    if os.path.exists(out):
        raise FileExistsError(out)
    prior = D6.spatial(f'P{FOLD}')[1]; configs = {q: load_config(D6.pilot_config(FOLD, q)) for q in D6.PILOT_FLOORS}; first = configs[D6.PILOT_FLOORS[0]]
    for q, c in configs.items():
        check_prior_file(c, prior)
        if c['s_floor01'] != q or any(c[k] != first[k] for k in TRAIN_KEYS if k != 's_floor01'):
            raise ValueError(f'{D6.pilot_config(FOLD, q)}: floor {c["s_floor01"]}, or more than the floor differs between the pilots')
    nets = {q: network(q, device) for q in configs}; files = {s: D6.some(D6.clean_files(s, a.data_root), N_CUBES) for s in D6.members(FOLD)}
    log = {q: {s: {st: log_rmse(nets[q][0], c, prior, fs, st, device, a.data_root) for st in D6.JUDGED} for s, fs in files.items()} for q, c in configs.items()}
    score = {q: float(np.mean([np.mean(list(r.values())) for r in v.values()])) for q, v in log.items()}
    if not np.isfinite(list(score.values())).all():
        raise ValueError(f'mean log RMSE {score}: not finite')
    winner = min(score, key=score.get)
    E.SE.write_record(out, dict(winner=winner, mean_log_rmse=score, rmse_pct={q: {s: {st: float(np.exp(r.mean())) for st, r in v[s].items()} for s in v} for q, v in log.items()},
                                rule='lowest mean over the datasets of the mean log RMSE over cubes and SNRs', networks={q: p for q, (_, p) in nets.items()}, n_cubes=N_CUBES,
                                files_sha256={s: E.list_sha(f) for s, f in files.items()}, prior_sha256=file_sha256(prior), git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S')))
    print(f'floor {winner:g} wins: geometric mean RMSE ' + ', '.join(f'{np.exp(v):.4f} % with {q:g}' for q, v in score.items()) + f'; {time.time() - t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()
