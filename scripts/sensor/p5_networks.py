"""The networks of section 4 of the Wiener-centred diffusion spec (2026-12-22, ruling 9) are frozen before a test cube is read.

sensor/p5_networks_<dataset>.json, written once by eval_wiener_diffusion.py --freeze, holds the chosen epochs and the sha256 of every file. From then on no
epoch is chosen and no cube-mean part is trained for that dataset."""
import hashlib
import json
import os

from data_loader.sensor_config import SENSOR_DIR

RECIPE = dict(context=4, nets=4, width=512, drop=0.2, far=0.3, steps=8000, n_train=9000)      # of every cube-mean part of section 4


def manifest_path(dom):
    return os.path.join(SENSOR_DIR, f'p5_networks_{dom}.json')


def refuse_if_frozen(dom):
    if os.path.exists(manifest_path(dom)):
        raise FileExistsError(f'{manifest_path(dom)}: the networks of section 4 are frozen for dataset {dom}')


def frozen_networks(dom):
    """(the manifest, the sha256 of its file)"""
    if not os.path.exists(manifest_path(dom)):
        raise ValueError(f'{manifest_path(dom)} does not exist: no test cube is scored before the networks are frozen (eval_wiener_diffusion.py --freeze)')
    with open(manifest_path(dom), 'rb') as f:
        raw = f.read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def refuse_other_recipe(a):
    """a: the options of a cube-mean trainer. Without --out it writes the file that section 4 uses."""
    other = [k for k in RECIPE if getattr(a, k, RECIPE[k]) != RECIPE[k]]
    if other and not a.out:
        raise ValueError(f'{other}: the part of section 4 is trained with {RECIPE}; other options need an --out')
