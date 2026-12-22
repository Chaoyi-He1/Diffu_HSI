"""HFD dataset that simulates the poor electrochromic sensor (Phase 3): per item it draws a measurement setting
(sequential / snapshot, SNR), measures the cube, and returns the noise-aware MMSE centre and posterior-std maps as
the conditioning. The cubes, split and file list are those of HFD_data; its y and R are never used."""
import hashlib
import os
import zlib

import numpy as np
import scipy.io as sio
import torch

from data_loader.HFD_dataset import HFD_data
from data_loader.linear_estimate import expand_matrix, load_prior
from data_loader.mixture_mmse import check_mixture, is_mixture, mixture_maps
from data_loader.mmse import mmse_maps, mmse_maps_general
from data_loader.random_sensor import RULE, SENSOR_STREAM, SYMMETRIES, TURN_STREAM, draw_sensor, pad_states, posterior_of, turn
from data_loader.scenarios import (has_naive, has_pixels, interp_then_mmse, measure_scenario, needs_consts, scenario_R,
                                   scenario_sha, state_indices)
from data_loader.sensor_config import training_sha
from data_loader.sensor_forward import measure, sigma_from_snr
from data_loader.sensor_model import load_sensor
from data_loader.spatial_mmse import SpatialPosterior, check_spatial, is_spatial, prior_tables, spatial_maps
from data_loader.warmstart_paths import PRIOR

MODES_FWD = ('sequential', 'snapshot')
MAP_KEYS = ('x', 'y', 'x0_hat', 's_post', 's_raw', 'mask')
SCALAR_KEYS = ('sigma', 'snr_db', 'snapshot')
VECTOR_KEYS = ('w_mix',)     # Phase 3e: a mixture prior's [K] component weights of the cube, stacked to [B, K]
# Phase 3b scenario items add these maps (noise_var always; the *_naive ones for poisson / saturation / quantisation;
# measured, the [H, W, 1] pixel flag, with a pixel pattern); sensor_collate_fn carries the ones the items hold
EXTRA_MAP_KEYS = ('noise_var', 'y_naive', 'mask_naive', 'noise_var_naive', 'x0_hat_naive', 's_post_naive', 's_raw_naive',
                  'measured')
CENTRES = ('mmse', 'interp')
SEED_SCHEME = 'crc32(relpath)'     # the setting and noise rngs are keyed by the cube's file, not its img_list position


def load_cube01(path):
    """The loader's per-cube normalisation of the .mat's `truth` onto [0, 1]; [H, W, 31] float64."""
    g = np.asarray(sio.loadmat(path)['truth'], dtype=np.float64)
    return (g - g.min()) / (g.max() - g.min() + 1e-20)


def interp_s_map(measured, s_table, floor):
    """The interpolation centre's scale map [H, W, 64] float32 (trainer scale): s_table['measured'] on the measured pixels,
    s_table['unmeasured'] elsewhere, floored. Training and sd_eval's DT both build it here."""
    m = np.asarray(measured, bool)[..., None]
    s = np.where(m, np.asarray(s_table['measured'], np.float64), np.asarray(s_table['unmeasured'], np.float64))
    return np.maximum(s, floor).astype(np.float32)


class HFDSensorSim(torch.utils.data.Dataset):
    def __init__(self, data_root, split, config, device='device1', setting=None, prior_path=PRIOR,
                 eval_ratio=0.1, type='Flower', R_override=None, scenario=None, scenario_consts=None,
                 centre='mmse', s_table=None, augment_cubes=False, random_sensor=False,
                 symmetry='square', sequential_only=False):
        need = ('seed', 's_floor01', 'snr_floor_db', 'P_y', 'family')
        missing = [k for k in need if k not in config]
        if not missing:
            missing = [k for k in ('snr_low_db', 'snr_high_db', 'p_floor', 'p_snapshot') if k not in config['family']]
        if missing:
            raise KeyError(f'sensor config is missing keys: {missing}')
        if setting is not None and setting['mode'] not in MODES_FWD:
            raise ValueError(f"unknown mode {setting['mode']!r}; expected one of {MODES_FWD}")
        if scenario is not None:
            if setting is None:
                raise ValueError('a scenario needs a fixed setting (mode sequential, snr_db)')
            if setting['mode'] != 'sequential':
                raise ValueError(f"a scenario is measured in sequential mode, got mode {setting['mode']!r}")
            if device != 'device1':
                raise ValueError(f'a scenario is built on device1 (blend reads device2 itself), got device {device!r}')
            if R_override is not None:
                raise ValueError('a scenario defines its own R; R_override is not allowed with it')
            if needs_consts(scenario) and scenario_consts is None:
                raise ValueError(f"noise kind {scenario['noise']['kind']!r} needs the scenario constants (scenario_consts)")
        # Phase 3c: centre 'interp' trains a regressor for a pixel pattern: the conditioning is L_interp_plain and the
        # scale map of s_table (make_pixel_s_table.py; None only while that script measures it)
        if centre not in CENTRES:
            raise ValueError(f'unknown centre {centre!r}; expected one of {CENTRES}')
        if centre == 'interp' and not (scenario is not None and has_pixels(scenario) and scenario['noise']['kind'] == 'gaussian'):
            raise ValueError("centre 'interp' needs a scenario with a pixel pattern and Gaussian noise")
        if s_table is not None:
            if centre != 'interp':
                raise ValueError("s_table is only read with centre 'interp'")
            if s_table['scenario_sha'] != scenario_sha(scenario) or float(s_table['snr_db']) != float(setting['snr_db']):
                raise ValueError(f"s_table was measured for {s_table['scenario']['name']!r} at {s_table['snr_db']} dB, not for "
                                 f"{scenario['name']!r} at {setting['snr_db']} dB")
        p = load_prior(prior_path)
        if is_mixture(p):                        # Phase 3e: a mixture prior over cubes (data_loader/mixture_mmse.py)
            check_mixture(p)
            if scenario is not None or centre != 'mmse':
                raise ValueError('a mixture prior is read only without a scenario and with the MMSE centre')
        if is_spatial(p):                        # spec 2026-12-21 spatial-linear-baseline (data_loader/spatial_mmse.py)
            check_spatial(p)
            if centre != 'mmse' or (scenario is not None and scenario['noise']['kind'] != 'gaussian'):
                raise ValueError('a spatial prior is read only with the MMSE centre and white Gaussian noise')
        # data_loader/random_sensor.py: two options of a regressor's training items
        if (augment_cubes or random_sensor) and split != 'train':
            raise ValueError(f'augment_cubes and random_sensor are for the training split only, got split {split!r}')
        if random_sensor and not is_spatial(p):
            raise ValueError('random_sensor needs a spatial prior')
        if random_sensor and (device != RULE['base'] or R_override is not None or scenario is not None):
            raise ValueError(f"random_sensor draws its matrices around {RULE['base']}: no other device ({device!r}), R_override or scenario")
        if symmetry not in SYMMETRIES or (symmetry != 'square' and not augment_cubes):
            raise ValueError(f'symmetry {symmetry!r}: one of {SYMMETRIES}, and it belongs to augment_cubes')
        self.augment_cubes, self.random_sensor, self.symmetry = bool(augment_cubes), bool(random_sensor), symmetry
        self.centre, self.s_table = centre, s_table
        self.data_root, self.prior_path, self.split, self.setting, self.config = \
            data_root, prior_path, split, setting, config
        self.scenario, self.scenario_consts = scenario, scenario_consts
        base = HFD_data(data_path=data_root, train_mode='image', eval_ratio=eval_ratio, split=split,
                        data_format='image', type=type, R_n=1, sensor_down_sample_rate=1)
        self.img_list = base.img_list
        self.wavelens = base.wavelens
        self.sensor = load_sensor(device, data_root)
        self.R = self.sensor['R'] if R_override is None else R_override
        self.R_sha256 = self.sensor['sha256'] if R_override is None else \
            hashlib.sha256(np.ascontiguousarray(R_override, dtype=np.float64).tobytes()).hexdigest()
        self.partner = load_sensor(RULE['partner'], data_root) if self.random_sensor else None
        self.sequential_only = bool(sequential_only)       # the family's snapshot half is read sequentially too; the noise levels are unchanged
        self.state_indices = None                # Phase 3b: the columns of the 30-state R a scenario keeps
        if scenario is not None:
            if scenario.get('states') is not None:
                self.state_indices = state_indices(self.sensor['R'].shape[1], scenario['states'])
            self.R = scenario_R(self.sensor['R'], load_sensor('device2', data_root)['R'], scenario)
            self.R_sha256 = hashlib.sha256(np.ascontiguousarray(self.R, dtype=np.float64).tobytes()).hexdigest()
        self.prior = dict(p) if is_mixture(p) or is_spatial(p) else {k: p[k] for k in ('mu', 'C', 's') if k in p}
        self.mixture, self.spatial = is_mixture(self.prior), is_spatial(self.prior)
        self.A = expand_matrix(self.wavelens, 64)
        self.post = None
        if self.spatial:
            self.post = SpatialPosterior(self.prior, self.R, self.A)
            if np.array_equal(self.R, self.prior['R']) and prior_tables(self.prior):      # the snapshot tables are device 1's
                self.post.use_tables(prior_tables(self.prior))
            self.prior = {k: v for k, v in self.prior.items() if not k.startswith('snap_')}
        self.d = 1
        self.s_floor_tr = 2 * config['s_floor01']
        self.sigma_d = self.s_floor_tr
        self.P_y = config['P_y']
        self.epoch = 0
        self.collate_fn = sensor_collate_fn
        self.config_sha = training_sha(config)
        self.file_lists = None                   # Phase 3d: dict(name, sha256) when img_list came from a file-list json

    def __len__(self):
        return len(self.img_list)

    def set_epoch(self, e):
        self.epoch = int(e)

    def file_key(self, idx):
        """crc32 of the cube's path relative to data_root: the per-file key of the setting and noise rngs, so a cube
        gets the same measurement whatever its position in img_list (subsets pair by file)."""
        return zlib.crc32(os.path.relpath(self.img_list[idx], self.data_root).encode('utf-8'))

    def draw_setting(self, idx):
        if self.setting is not None:
            return self.setting['mode'], float(self.setting['snr_db'])
        c, f = self.config, self.config['family']
        rng = np.random.default_rng([c['seed'], self.epoch, self.file_key(idx)])
        mode = 'snapshot' if rng.random() < f['p_snapshot'] and not self.sequential_only else 'sequential'
        if rng.random() < f['p_floor']:
            snr = float(c['snr_floor_db'])
        else:
            snr = float(rng.uniform(f['snr_low_db'], f['snr_high_db']))
        return mode, snr

    def _rng(self, stream, idx):
        return np.random.default_rng([self.config['seed'] + stream, self.epoch, self.file_key(idx)])

    def _cube(self, idx):
        """The cube the sensor sees, [H, W, 31] on [0, 1]: turned at random with augment_cubes."""
        x01 = load_cube01(self.img_list[idx])
        return turn(x01, self._rng(TURN_STREAM, idx), self.symmetry) if self.augment_cubes else x01

    def draw_matrix(self, idx, mode):
        """With random_sensor: (R, kept states) drawn for the item, or None when device 1 reads it (every snapshot item, half of the others)."""
        if not self.random_sensor or mode != 'sequential':
            return None
        return draw_sensor(self.R, self.partner['R'], self._rng(SENSOR_STREAM, idx))

    def __getitem__(self, idx):
        if self.scenario is not None:
            return self._scenario_item(idx)
        x01 = self._cube(idx)
        mode, snr = self.draw_setting(idx)
        sigma = sigma_from_snr(snr, self.P_y)
        rng = np.random.default_rng([self.config['seed'] + 1, self.epoch, self.file_key(idx)])
        drawn = self.draw_matrix(idx, mode)
        y, mask = measure(x01, self.R if drawn is None else drawn[0], mode, sigma, rng)
        snapshot = mode == 'snapshot'
        extra = {}
        if self.mixture:
            x0_hat, s64, w = mixture_maps(y, mask if snapshot else None, self.R, self.prior, sigma, self.A)
            extra['w_mix'] = np.asarray(w, np.float64)
        elif self.spatial:
            post = self.post if drawn is None else posterior_of(self.post, drawn[0])
            x0_hat, s64 = spatial_maps(post, y, mask if snapshot else None, sigma)
            if drawn is not None:                # the batch keeps its shape; the regressor reads neither y nor mask
                y, mask = (pad_states(a, drawn[1], self.R.shape[1]) for a in (y, mask))
        else:
            x0_hat, s64 = mmse_maps(y, mask if snapshot else None, self.R, self.prior, sigma, self.A)
        x = ((2.0 * x01 - 1.0) @ self.A.T).astype(np.float32)
        return dict(x=x, y=y, x0_hat=np.asarray(x0_hat, np.float32),
                    s_post=np.maximum(s64, self.s_floor_tr).astype(np.float32), s_raw=np.asarray(s64, np.float32),
                    mask=mask, sigma=np.float32(sigma), snr_db=np.float32(snr), snapshot=np.float32(snapshot), **extra)

    def _scenario_item(self, idx):
        """The scenario's aware measurement and statistics (mmse_maps_general), plus the naive ones and the pixel flag
        when the scenario has them. The rng is the Phase 3 noise rng (same per-file key); measure_scenario draws the
        pixel pattern from it first, then the noise."""
        x01 = self._cube(idx)
        mode, snr = self.draw_setting(idx)
        sigma = sigma_from_snr(snr, self.P_y)
        rng = np.random.default_rng([self.config['seed'] + 1, self.epoch, self.file_key(idx)])
        m = measure_scenario(x01, self.R, sigma, self.scenario, rng, self.scenario_consts)
        x = ((2.0 * x01 - 1.0) @ self.A.T).astype(np.float32)
        if self.centre == 'interp':
            x0_hat, s64 = interp_then_mmse(m['y'], m['measured'], self.R, self.prior, sigma, self.A, np.zeros(self.R.shape[1]))
            if self.s_table is not None:
                s64 = interp_s_map(m['measured'], self.s_table, 0.0)
        elif self.spatial:                       # with a pixel pattern only the mean exists (sd_eval scores it as a point estimate)
            x0_hat, s64 = (self.post.pixels(m['y'], m['measured'], sigma), np.zeros(x.shape, np.float32)) if has_pixels(self.scenario) \
                else self.post.sequential(m['y'], sigma)
        else:
            x0_hat, s64 = mmse_maps_general(m['y'], m['mask'], m['noise_var'], self.R, self.prior, self.A)
        out = dict(x=x, y=m['y'], x0_hat=np.asarray(x0_hat, np.float32),
                   s_post=np.maximum(s64, self.s_floor_tr).astype(np.float32), s_raw=np.asarray(s64, np.float32),
                   mask=m['mask'], sigma=np.float32(sigma), snr_db=np.float32(snr), snapshot=np.float32(0.0),
                   noise_var=m['noise_var'])
        if has_naive(self.scenario):
            xn, sn = mmse_maps_general(m['y_naive'], m['mask_naive'], m['noise_var_naive'], self.R, self.prior, self.A)
            out.update(y_naive=m['y_naive'], mask_naive=m['mask_naive'], noise_var_naive=m['noise_var_naive'],
                       x0_hat_naive=np.asarray(xn, np.float32),
                       s_post_naive=np.maximum(sn, self.s_floor_tr).astype(np.float32), s_raw_naive=np.asarray(sn, np.float32))
        if has_pixels(self.scenario):
            out['measured'] = m['measured'][..., None].astype(np.float32)
        return out

    def checkpoint_extra(self):
        c = self.config
        extra = dict(sensor_config_sha=self.config_sha, s_floor01=c['s_floor01'], P_y=c['P_y'],
                     snr_floor_db=c['snr_floor_db'], family=c['family'], device_train=c.get('device_train'),
                     sensor_device=self.sensor['device'], R_sha256=self.R_sha256, seed_scheme=SEED_SCHEME)
        if self.file_lists is not None:
            extra['file_lists'] = self.file_lists
        if self.mixture or self.spatial:         # only these runs carry the key; earlier metas are unchanged
            extra['prior_kind'] = str(np.asarray(self.prior['kind']))
        if self.centre == 'interp':              # only these runs carry the keys; Phase 3 metas are unchanged
            extra.update(centre='interp', scenario=self.scenario, scenario_sha=scenario_sha(self.scenario),
                         train_snr_db=float(self.setting['snr_db']), s_table=self.s_table)
        if self.augment_cubes:                   # only these runs carry the keys
            extra['augment_cubes'] = True
            if self.symmetry != 'square':
                extra['symmetry'] = self.symmetry
        if self.random_sensor:
            extra['random_sensor'] = dict(RULE, partner_sha256=self.partner['sha256'])
        if self.sequential_only:
            extra['sequential_only'] = True
        return extra


def sensor_collate_fn(batch):
    out = {k: torch.from_numpy(np.stack([b[k] for b in batch], 0).astype(np.float32)).permute(0, 3, 1, 2).contiguous()
           for k in MAP_KEYS}
    for k in EXTRA_MAP_KEYS:                   # scenario items only; absent keys leave the Phase 3 batch unchanged
        if k in batch[0]:
            out[k] = torch.from_numpy(np.stack([b[k] for b in batch], 0).astype(np.float32)).permute(0, 3, 1, 2).contiguous()
    for k in SCALAR_KEYS:
        out[k] = torch.tensor([float(b[k]) for b in batch], dtype=torch.float32)
    for k in VECTOR_KEYS:                      # mixture-prior items only
        if k in batch[0]:
            out[k] = torch.from_numpy(np.stack([b[k] for b in batch], 0))
    return out
