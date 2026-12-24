"""The cube-mean parts that Phase 6 trains (spec 2026-12-23 one-model-three-datasets, section 3), by Phase 5's recipe (p5_networks.RECIPE): that of B_W (--kind B, as train_cube_mean.py) and that
of D_WA (--kind D, as train_cube_mean_regressor.py --sensors device1). Minutes on a GPU. Flowers and HSI-Drive keep the parts of Phase 5.

    O0 O1 O2   an oral fold: its own field and 9,000 training patches, stopped on the 200 monitoring patches of p6_domains.stop_files. The kept step has the lowest mean over their two
               persons of the loss over the field's (ruling 8). For the oral specialists and version S.
    P0 P1 P2   a pooled field, for version P: the 9,000 patches of each of the three datasets, which supply equal shares of every batch and are turned by their own rules (flowers all 8,
               the others left-right), and three times the steps, so every dataset gives as many cubes as in a part of its own. The kept step has the lowest mean over the datasets of the
               loss over the field's, on 96 monitoring cubes of each (p6_domains.pooled_stop). In use its turns are left-right.

The file holds what those of Phase 5 hold (dom = the world), the datasets, and for each of them the training turns and the monitoring loss. Written once.

    python scripts/sensor/p6_parts.py --kind B --world P0 --seed 42 --device cuda:0
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import check_prior_file, load_config, load_file_lists, training_sha  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.cube_mean import CubeMean  # noqa: E402
from model.cube_mean_regressor import CubeMeanRegressor  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor import train_cube_mean as T  # noqa: E402
from scripts.sensor import train_cube_mean_regressor as TR  # noqa: E402
from scripts.sensor.p5_networks import RECIPE  # noqa: E402


def patches(sets, stop, data_root):
    """({set: training patches}, {set: monitoring cubes `stop` that decide the kept step}), absolute paths."""
    path = lambda files: [os.path.normpath(os.path.join(data_root, f)) for f in files]
    train = {s: path(T.train_files(s, data_root) if s in N.DOMS else load_file_lists(D6.lists(s), data_root)[0]['train']) for s in sets}; stop = {s: path(stop[s]) for s in sets}
    for s in sets:
        if len(train[s]) != RECIPE['n_train'] or len(set(train[s])) != RECIPE['n_train'] or set(train[s]) & set(stop[s]):
            raise ValueError(f"{s}: {len(set(train[s]))} training patches, {len(set(train[s]) & set(stop[s]))} of them monitoring cubes; expected {RECIPE['n_train']} and none")
    return train, stop


def by_person(c, files):
    """The coefficients c of the patches `files`, one tensor per person: the loss of one person's strangest patches must not choose the step for both."""
    who = [D6.person(f) for f in files]; return [c[[i for i, p in enumerate(who) if p == q]] for q in sorted(set(who))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--kind', required=True, choices=('B', 'D')); ap.add_argument('--world', required=True); ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv); w = a.world
    if (a.kind, w, a.seed) not in D6.parts():
        raise ValueError(f'no network of Phase 6 uses a new part {a.kind} {w} seed {a.seed}')
    out = D6.part_file(a.kind, w, a.seed); pooled = w in D6.POOLED; t0 = time.time()
    if os.path.exists(out):
        raise FileExistsError(out)
    sets = D6.members(D6.fold_of(w)) if pooled else (w,)
    train, stop = patches(sets, D6.pooled_stop(D6.fold_of(w), a.data_root) if pooled else {w: D6.stop_files(w, a.data_root)}, a.data_root)
    dev = torch.device(a.device); cfg, prior = D6.spatial(w); field = WD.load_field(prior, dev); info = {}
    m = (CubeMean if a.kind == 'B' else CubeMeanRegressor)(field, RECIPE['context'], RECIPE['width'], RECIPE['nets'], RECIPE['drop'], D6.symmetry(w))
    c, monitor = ([T.coefficients(m, q[s], dev) for s in sets] for q in (train, stop))
    how = dict(steps=RECIPE['steps'] * len(sets), far=RECIPE['far']); turns = dict(turns=[D6.symmetry(s) for s in sets]) if pooled else {}
    if not pooled:
        c, monitor = c[0], by_person(monitor[0], stop[w])
    if a.kind == 'B':
        tr = WD.WienerDiffusionTrainer(field, dev, DiffusionTrainer(device=dev, n_timesteps=1000).alpha_bars)
        kept = m.fit(c, monitor, (tr.s[0], tr.s[-1]), a.seed, **how, **turns)
    else:
        config = load_config(cfg); check_prior_file(config, prior); device1 = TR.operators('device1', 1, 0, a.data_root)
        kept = m.fit(c, monitor, device1, device1, config, a.seed, **how, **turns); info = dict(sensors='device1', random_sensor=None, sensor_config_sha=training_sha(config))
    ratios = np.asarray(kept); kept = ratios if pooled else ratios.mean(1, keepdims=True); os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'xb') as f:                   # x: never over a file that was written, and perhaps frozen, meanwhile
        torch.save(dict(m.state(), kind=a.kind, world=w, dom=w, seed=a.seed, monitoring_loss=kept.mean(1).tolist(), stopping=D6.STOPPING[w[0]], monitoring_ratios=ratios.tolist(), **how, **info, prior_sha256=file_sha256(prior),
                        n_train=sum(map(len, train.values())), sets={s: dict(symmetry=D6.symmetry(s), n_train=len(train[s]), n_monitor=len(stop[s]), monitoring_loss=kept[:, i].tolist(),
                                                                              file_lists_sha256=D6.lists(s) and file_sha256(D6.lists(s))) for i, s in enumerate(sets)},
                        git_head=git_head(), seconds=time.time() - t0), f)
    print(f"{out}: monitoring loss over the {'field' if a.kind == 'B' else 'W'}'s " + ', '.join(f'{s} {np.round(kept[:, i], 3).tolist()}' for i, s in enumerate(sets)) + f', {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
