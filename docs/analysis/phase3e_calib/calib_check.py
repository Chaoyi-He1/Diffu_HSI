"""Phase 3e (spec 2026-12-19 mixture-prior regressor, section 3): calibration-cube check of the mixture centre (no test cube): weights and linear-estimate RMSE under the specialist,
pooled and mixture priors, at the five evaluation settings and two snapshot settings of the training family."""
import json, os, sys
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
from data_loader.hfd_sensor_sim import HFDSensorSim, load_cube01
from data_loader.sensor_config import SENSOR_DIR, load_config, load_file_lists
from data_loader.sensor_forward import measure, sigma_from_snr
from data_loader.mmse import mmse_maps
from data_loader.mixture_mmse import mixture_maps, KIND
from data_loader.linear_estimate import load_prior
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT as RR
P = {k: load_prior(os.path.join(RR, f'linear_prior_{k}.npz')) for k in ('R1', 'drive', 'flower_drive')}
mix = dict(kind=np.array(KIND), log_pi=np.log([0.5, 0.5]), mu_0=P['R1']['mu'], C_0=P['R1']['C'], mu_1=P['drive']['mu'], C_1=P['drive']['C'])
cfg = load_config(os.path.join(SENSOR_DIR, 'config_flower_drive.json'))
lists, _ = load_file_lists(os.path.join(SENSOR_DIR, 'lists_flower_drive.json'), DATA_ROOT)
cal = lists['calibration']
dom = ['V' if 'HSI-Drive' in f else 'F' for f in cal]
print({d: dom.count(d) for d in 'FV'})
settings = [('device1', 'sequential', 60), ('device1', 'sequential', 40), ('device1', 'sequential', 30), ('device1', 'sequential', 20),
            ('device2', 'sequential', 30), ('device1', 'snapshot', 20), ('device1', 'snapshot', 50)]
out = {}
for dev, mode, snr in settings:
    ds = HFDSensorSim(DATA_ROOT, 'test', cfg, device=dev, setting=dict(mode=mode, snr_db=snr), prior_path=os.path.join(RR, 'linear_prior_flower_drive.npz'))
    ds.img_list = list(cal)
    sigma = sigma_from_snr(snr, cfg['P_y'])
    rows = []
    for i, f in enumerate(cal):
        x01 = load_cube01(f)
        rng = np.random.default_rng([cfg['seed'] + 1, 0, ds.file_key(i)])
        y, mask = measure(x01, ds.R, mode, sigma, rng)
        msk = mask if mode == 'snapshot' else None
        x = (2 * x01 - 1) @ ds.A.T
        spec = P['R1'] if dom[i] == 'F' else P['drive']
        r = {}
        for name, pr in (('spec', spec), ('pool', P['flower_drive'])):
            xh, _ = mmse_maps(y, msk, ds.R, pr, sigma, ds.A)
            r[name] = 50 * np.sqrt(np.mean((xh - x) ** 2))
        xh, sd, w = mixture_maps(y, msk, ds.R, mix, sigma, ds.A)
        r['mix'] = 50 * np.sqrt(np.mean((xh - x) ** 2))
        r['w_own'] = w[0] if dom[i] == 'F' else w[1]
        rows.append(r)
    for d in 'FV':
        sel = [r for r, dd in zip(rows, dom) if dd == d]
        lg = lambda a, b: np.mean([np.log(r[a] / r[b]) for r in sel])
        wo = np.array([r['w_own'] for r in sel])
        line = dict(spec=np.mean([r['spec'] for r in sel]), pool=np.mean([r['pool'] for r in sel]), mix=np.mean([r['mix'] for r in sel]),
                    log_mix_spec=lg('mix', 'spec'), log_pool_spec=lg('pool', 'spec'), n_wrong=int((wo < 0.5).sum()), n_soft=int(((wo > 1e-6) & (wo < 1 - 1e-6)).sum()), n_not_exact=int(((wo > 0) & (wo < 1)).sum()), min_w_own=float(wo.min()))
        out[f'{dev}_{mode}_{snr}_{d}'] = line
        print(dev, mode, snr, d, ' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in line.items()), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'calib_check.json'), 'w'), indent=1)
