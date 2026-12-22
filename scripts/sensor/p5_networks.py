"""The networks of section 4 of the Wiener-centred diffusion spec (2026-12-22, ruling 9) are frozen before a test cube is read: sensor/p5_networks_<dataset>.json, written once by
eval_wiener_diffusion.py --freeze, holds the chosen epochs and the sha256 of every file. From then on no epoch is chosen and no cube-mean part is trained for that dataset."""
import os

from data_loader.sensor_config import SENSOR_DIR


def manifest_path(dom):
    return os.path.join(SENSOR_DIR, f'p5_networks_{dom}.json')


def refuse_if_frozen(dom):
    if os.path.exists(manifest_path(dom)):
        raise FileExistsError(f'{manifest_path(dom)}: the networks of section 4 are frozen for dataset {dom}')
