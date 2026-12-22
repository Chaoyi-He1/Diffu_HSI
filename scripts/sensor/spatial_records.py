"""Names and runs of the spatial-baseline spec (2026-12-21), shared by its queue, its pilot and its reports."""
import os

from data_loader.sensor_config import SENSOR_DIR
from data_loader.warmstart_paths import PRIOR, RESULTS_ROOT
from scripts.sensor.compare_two_domains import SETTINGS

DOMS = dict(F='flower', V='drive')
SNAPSHOTS = (('device1', 60), ('device1', 40), ('device1', 30), ('device1', 20), ('device2', 30))      # flowers: the settings with e3 / e4 records
CLOSED = ('blend_025', 'blend_050', 'blend_075', 'shift_1', 'shift_2', 'shift_4', 'gain_02', 'gain_05', 'states_15_40', 'states_10_40', 'states_5_40',
          'states_15_20', 'states_10_20', 'states_5_20')
PIXELS = ('dead_50', 'dead_90', 'stride_4_60', 'stride_8_60', 'stride_4_30')
SYMMETRY = dict(F='square', V='mirror')          # spec 2026-12-22, ruling 10: a driving scene has an up and a down
DW_SEEDS = (42, 43, 44)                          # ruling 1
DF_SEEDS = (42, 43, 44, 45, 46, 47)
UNCOND = dict(F='uncond_x0_b64', V='uncond_x0_drive_b64')
LISTS = dict(F=None, V=os.path.join(SENSOR_DIR, 'lists_drive.json'))
LINEAR = dict(F=(os.path.join(SENSOR_DIR, 'config.json'), PRIOR),
              V=(os.path.join(SENSOR_DIR, 'config_drive.json'), os.path.join(RESULTS_ROOT, 'linear_prior_drive.npz')))
KERNELS = os.path.join(RESULTS_ROOT, 'frequency_kernels')


def spatial(dom):
    """(config, prior) of W's prior for a dataset."""
    return os.path.join(SENSOR_DIR, f'config_spatial_{DOMS[dom]}.json'), os.path.join(RESULTS_ROOT, f'spatial_prior_{DOMS[dom]}.npz')


def w_name(prior, dom, dev, snr):
    return f'w_{prior}_on_{dom}_{dev}_{snr}'


def w_snapshot(dev, snr):
    return f'w_F_on_F_{dev}_snapshot_{snr}'


def d_snapshot(seed, dev, snr):
    """D_F's six seeds in snapshot mode (ruling 2)."""
    return f'w_DF_s{seed}_on_F_{dev}_snapshot_{snr}'


def w_scenario(name):
    return f'w_F_on_F_{name}'


def dw_run(dom, seed):
    return f'regress_fam_l1_{DOMS[dom]}_spatial_s{seed}_b64'


def dw_name(dom, seed, dev, snr):
    return f'w1_DW_{dom}_s{seed}_{dev}_{snr}'


def bf_name(dom, dev, snr):
    return f'w1_Bf_{dom}_{dev}_{snr}'


def kernel_file(dom, dev, snr, what='kernel'):
    return os.path.join(KERNELS, f'{what}_{dom}_{dev}_{snr}.npz')
