"""The training and monitoring sets of a joint network (Phase 6, spec 2026-12-23 one-model-three-datasets, sections 3 to 5): several datasets in one epoch, each read,
centred and scaled in its own world.

A joint json (scripts/sensor/p6_make_fields.py) names the parts: sensor config, spatial prior, file list and turns of each dataset, with the sha256 of every file. For every
part main_2d_residual_fsdp.py --joint builds the two HFDSensorSim that a run on that dataset alone would build, and JointSensorSim puts them one behind the other: a cube has
the same turn, reading, noise and estimate as in the specialist's run, in every epoch. An item only gains 'dom', the index of its part.
"""
import hashlib
import json
import os

import numpy as np
import torch

from data_loader.hfd_sensor_sim import sensor_collate_fn
from data_loader.sensor_config import SENSOR_DIR, TRAIN_KEYS, load_config, training_sha
from data_loader.warmstart_paths import SUBSET, file_sha256
from model.wiener_diffusion import basis_file

FRESH_TESTS = tuple(os.path.join(SENSOR_DIR, f'lists_fresh_test{i}.json') for i in ('', '2'))      # the test cubes of Phase 5 and 6 (flowers and HSI-Drive); both must exist
OWN_KEYS = ('prior_sha256', 's_floor01')         # what the parts' configs may differ in; the sensor, the noise and the seed are one


def load_joint(path):
    """The joint json with 'sha256', its own; every file it names must have the sha256 it states."""
    with open(path, 'rb') as f:
        raw = f.read()
    joint, sha = json.loads(raw), {}
    for p in joint['parts']:
        for what, f in dict(config=p['config'], prior=p['prior'], basis=basis_file(p['prior']), file_lists=p['file_lists']).items():
            if f not in sha:
                sha[f] = None if f is None else file_sha256(f)
            if sha[f] != p['sha256'].get(what):
                raise ValueError(f"{path}: the {what} of {p['set']} ({f}) has sha256 {sha[f]}, not {p['sha256'].get(what)}")
        if load_config(p['config'])['prior_sha256'] != p['sha256']['prior']:
            raise ValueError(f"{path}: the config of {p['set']} belongs to another prior")
    return dict(joint, sha256=hashlib.sha256(raw).hexdigest())


def held_out(joint, data_root):
    """Every file that no training and no monitoring may touch: the test and calibration cubes of the parts' lists, the gate, the fresh test cubes. Names only."""
    with open(SUBSET) as f:
        d = json.load(f)
    out = d['files'] + d['ddpm1000_subset']
    for path in FRESH_TESTS:
        with open(path) as f:
            d = json.load(f)
        out += d['flower']['test'] + d['drive']['test']
    for p in joint['parts']:
        if p['file_lists']:
            with open(p['file_lists']) as f:
                d = json.load(f)
            out += d['test'] + d['calibration']
    return {os.path.normpath(os.path.join(data_root, f)) for f in out}


def joint_collate_fn(batch):
    return dict(sensor_collate_fn(batch), dom=torch.tensor([b['dom'] for b in batch], dtype=torch.long))


class JointSensorSim(torch.utils.data.Dataset):
    def __init__(self, joint, parts, whole=True):
        """joint: load_joint; parts: one HFDSensorSim per part of it; whole: every part must hold the number of training files that the json states."""
        rule = lambda c: {k: c[k] for k in TRAIN_KEYS if k not in OWN_KEYS}
        for p, ds in zip(joint['parts'], parts, strict=True):
            if ds.prior_path != p['prior'] or ds.config_sha != training_sha(load_config(p['config'])):
                raise ValueError(f"the data set of part {p['set']} was built with another prior or config than {joint['name']} names")
            if rule(ds.config) != rule(parts[0].config):
                raise ValueError(f"{joint['name']}: the config of {p['set']} has another sensor or noise rule than that of {joint['parts'][0]['set']}")
            if whole and ds.split == 'train' and len(ds) != p['n_train']:
                raise ValueError(f"{joint['name']}: {len(ds)} training files of {p['set']}, not {p['n_train']}")
        self.joint, self.parts, self.starts = joint, list(parts), np.cumsum([0] + [len(ds) for ds in parts])
        self.img_list = [f for ds in parts for f in ds.img_list]
        bad = held_out(joint, parts[0].data_root) & {os.path.normpath(f) for f in self.img_list}
        if bad:
            raise ValueError(f"{joint['name']}: {len(bad)} files are also test, calibration or gate cubes")
        self.collate_fn, self.config_sha, self.P_y = joint_collate_fn, joint['sha256'], parts[0].P_y
        # stored in the checkpoint's meta as those of a single run, used by no sensor mode: every part floors its own maps
        self.sigma_d, self.prior = parts[0].sigma_d, dict(s=parts[0].prior['s'])

    def __len__(self):
        return int(self.starts[-1])

    def set_epoch(self, e):
        for ds in self.parts:
            ds.set_epoch(e)

    def __getitem__(self, idx):
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        j = int(np.searchsorted(self.starts, idx, side='right')) - 1
        return dict(self.parts[j][idx - int(self.starts[j])], dom=j)

    def checkpoint_extra(self):
        """What the parts' own runs would store: the entries equal in all of them as in a single run's meta, all of them under joint['parts']."""
        own = [ds.checkpoint_extra() for ds in self.parts]
        parts = [dict({k: p[k] for k in ('set', 'world', 'symmetry', 'sha256', 'n_train')}, extra=e) for p, e in zip(self.joint['parts'], own)]
        return dict({k: v for k, v in own[0].items() if all(k in e and e[k] == v for e in own)}, sensor_config_sha=self.config_sha,
                    joint=dict({k: self.joint[k] for k in ('name', 'version', 'fold', 'sha256')}, parts=parts))
