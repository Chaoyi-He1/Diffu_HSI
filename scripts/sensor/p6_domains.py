"""Names, paths and file sets of Phase 6 (spec 2026-12-23 one-model-three-datasets), used by every p6_* script.

Datasets ("sets"): F flowers, V HSI-Drive, O0 O1 O2 the oral images of fold 0, 1, 2 (every fold has its own persons in training, monitoring and test).
Worlds: a world is one Gaussian field with everything that belongs to it (config, prior, basis, turns, factors, cube-mean parts). Every set is a world;
P0 P1 P2 are the pooled fields of version P, one per fold, made of F, V and the fold's oral patches.
Groups: one trained network. 'B' the diffusion prior B_W (mode uncond_w3), 'D' the regressor D_WA (regress_fam, l1, turned cubes, sequential readings). Versions:
    1   a specialist, trained on one set                      B_1_F_s42, D_1_O1_s43
    L   the control: a specialist with 300 epochs             B_L_V_s42
    S   all three sets, every cube in its own set's world     B_S_f0_s42
    P   all three sets, every cube in the pooled world        D_P_f2_s44

ROOT6 is outside git: the oral lists and per-cube records link images to inferred persons and stay on disk (spec, section 4). Nothing here opens a cube.
"""
import collections
import functools
import json
import os

import numpy as np

from data_loader.sensor_config import SENSOR_DIR
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT
from scripts.paired_stats import source_image
from scripts.sensor import dev_wiener_diffusion as DEV
from scripts.sensor import eval_wiener_diffusion as E
from scripts.sensor import spatial_records as N
from scripts.sensor.train_cube_mean import mean_file
from scripts.sensor.train_cube_mean_regressor import regressor_file

ROOT6 = os.path.join(RESULTS_ROOT, 'p6')
FOLDS = (0, 1, 2)
SETS, POOLED = ('F', 'V', 'O0', 'O1', 'O2'), ('P0', 'P1', 'P2')
WORLDS = SETS + POOLED
SETTINGS = E.MAIN                                # device1 at 60, 40, 30, 20 dB (judged as their mean) and device2 at 30 dB
JUDGED = tuple(s for s in SETTINGS if s.startswith('device1'))
CROSS = 'device1_30'                             # the addition: specialists on the other sets
CROSS_SEEDS = (42, 43, 44)                       # of the flower and HSI-Drive specialists there; the oral ones: all
FLOORS = dict(F=0.01, V=0.01, O=0.004)           # s_floor01 of the regressor's error map; the pooled one is decided by the pilot
PILOT_FLOORS = (0.01, 0.004)
FOLD_SEEDS = {0: (42, 45), 1: (43, 46), 2: (44, 47)}                                     # of version S and of the oral specialists
POOLED_SEEDS = {0: (42,), 1: (43,), 2: (44,)}
TEST2 = os.path.join(SENSOR_DIR, 'lists_fresh_test2.json')                               # flowers and HSI-Drive (in git)
N_FACTORS, N_STOP, N_STOP_POOLED = 200, 200, 96  # monitoring cubes: oral factors, oral stopping set, stopping set per dataset of a pooled part
STOPPING = dict(O='mean of the ratios of the two persons', P='mean of the ratios of the three datasets')     # which step of a part is kept (ruling 8); stated in its file
Group = collections.namedtuple('Group', 'kind version where seed')


# ----------------------------------------------------------------------------- worlds
def fold_of(world):
    """0, 1, 2 for O<f> and P<f>, None for F and V."""
    return int(world[1]) if world[0] in 'OP' else None


def members(fold):
    """The sets a joint network of this fold is trained on, in the order of the dataset index of its batches."""
    return ('F', 'V', f'O{fold}')


def tag(world):
    return N.DOMS[world] if world in N.DOMS else f"{dict(O='oral', P='pooled')[world[0]]}_f{world[1]}"


def symmetry(world):
    """The turns in use; in training every cube is turned by its own set's rule, in version P too."""
    return N.SYMMETRY[world] if world in N.SYMMETRY else 'mirror'


def spatial(world):
    """(sensor config, spatial prior) of a world."""
    if world in N.DOMS:
        return N.spatial(world)
    return os.path.join(ROOT6, f'config_spatial_{tag(world)}.json'), os.path.join(ROOT6, f'spatial_prior_{tag(world)}.npz')


def pilot_config(fold, floor):
    """The pooled config of the floor pilot (spec, section 3); the final one is spatial(P<f>)[0]."""
    return os.path.join(ROOT6, f'config_spatial_pooled_f{fold}_floor{floor:g}.json')


def mixture(name):
    """W_mix of a set."""
    return os.path.join(RESULTS_ROOT if name in N.DOMS else ROOT6, f'field_mixture_{tag(name)}.npz')


def lists(name):
    """The file-list json of a set; None: the loader's own split (flowers)."""
    return N.LISTS[name] if name in N.LISTS else os.path.join(ROOT6, f'lists_{tag(name)}.json')


def joint_file(version, fold, floor=None):
    """The description of a joint training (data_loader/joint_sensor_sim.py); floor: that of the pilot."""
    return os.path.join(ROOT6, f"joint_{version}_f{fold}{'' if floor is None else f'_floor{floor:g}'}.json")


# ----------------------------------------------------------------------------- groups
def name_of(g):
    return f'{g.kind}_{g.version}_{g.where}_s{g.seed}'


def parse(name):
    kind, version, where, seed = name.split('_'); g = Group(kind, version, where, int(seed[1:]))
    if g not in groups():
        raise ValueError(f'{name!r} is no network of Phase 6')
    return g


@functools.lru_cache(maxsize=None)
def groups():
    """Every network that is scored, 'B' and 'D' of a run next to each other."""
    out = [('1', d, s) for d in 'FV' for s in E.SEEDS[d]] + [('1', f'O{f}', s) for f in FOLDS for s in FOLD_SEEDS[f]]
    out += [('S', f'f{f}', s) for f in FOLDS for s in FOLD_SEEDS[f]] + [('P', f'f{f}', s) for f in FOLDS for s in POOLED_SEEDS[f]] + [('L', d, 42) for d in 'FV']
    return tuple(Group(k, *g) for g in out for k in 'BD')


def is_new(g):
    """Trained in this phase; the flower and HSI-Drive specialists are Phase 5's frozen runs."""
    return not (g.version == '1' and g.where in N.DOMS)


def worlds_of(g):
    """The worlds a network is used in when the reading picks the right dataset."""
    if g.version in '1L':
        return (g.where,)
    f = int(g.where[1:]); return members(f) if g.version == 'S' else (f'P{f}',)


def sets_of(g):
    """The test sets a network is scored on (the addition aside)."""
    return (g.where,) if g.version in '1L' else members(int(g.where[1:]))


def epochs_of(g):
    return 300 if g.version == 'L' else 100


def run_name(g):
    if not is_new(g):
        return E.run_name(g.where, dict(B='B_W', D='D_WA')[g.kind], g.seed)
    what = {'1': lambda: tag(g.where), 'L': lambda: f'{tag(g.where)}_e300'}.get(g.version, lambda: f'joint{g.version}_{g.where}')()
    return f'uncond_w3_{what}_s{g.seed}_b64' if g.kind == 'B' else f'regress_fam_l1_{what}_spatial_augseq_s{g.seed}_b64'


def part_seed(g, world):
    """Flowers and HSI-Drive have the five parts of Phase 5: seed 47 takes the one of seed 42."""
    return g.seed if world not in N.DOMS or g.seed in E.SEEDS[world] else 42


def part_file(kind, world, seed):
    """The cube-mean part of the networks of `kind` in a world."""
    if world in N.DOMS:
        return mean_file(world, seed) if kind == 'B' else regressor_file(world, 'device1', seed)
    return os.path.join(ROOT6, 'cube_mean', f"cube_mean{'' if kind == 'B' else '_regressor'}_{tag(world)}_s{seed}.pt")


def parts():
    """[(kind, world, seed)] of the cube-mean parts that Phase 6 trains."""
    return sorted({(g.kind, w, part_seed(g, w)) for g in groups() for w in worlds_of(g) if w not in N.DOMS})


# ----------------------------------------------------------------------------- files (relative to the data root)
def read_lists(name):
    with open(lists(name)) as f:
        return json.load(f)


def person(path):
    """'.../G03/G03_<image>-p012.mat' -> 'G03': the cluster of an oral patch."""
    return os.path.basename(os.path.dirname(path))


def clean_files(name, data_root=DATA_ROOT):
    """The clean monitoring cubes of a set: they choose the epoch. Flowers 248, HSI-Drive 800, oral 800 of two persons."""
    if name in N.DOMS:
        return DEV.clean_files(name, data_root)
    return sorted(map(os.path.normpath, read_lists(name)['val']))


def oral_split(name):
    """(stopping set, factor set) of an oral fold: disjoint draws of 200 monitoring patches, 100 from each of its two monitoring persons."""
    rng = np.random.default_rng(0); files = clean_files(name); who = sorted({person(f) for f in files}); out = ([], [])
    if len(who) != 2:
        raise ValueError(f'{name}: {len(who)} monitoring persons, expected 2')
    for p in who:
        own = [f for f in files if person(f) == p]; own = [own[i] for i in rng.permutation(len(own))]; a, b = N_STOP // 2, N_FACTORS // 2
        if len(own) < a + b:
            raise ValueError(f'{name}: only {len(own)} monitoring patches of {p}')
        out[0].extend(own[:a]); out[1].extend(own[a:a + b])
    return out


def stop_files(name, data_root=DATA_ROOT):
    """The cubes that stop the training of a cube-mean part of this set."""
    return DEV.split(DEV.clean_files(name, data_root), 64, 96)[1] if name in N.DOMS else oral_split(name)[0]


def factor_files(name, data_root=DATA_ROOT):
    """The cubes that measure alpha, rho and the regressor's factors for this set."""
    return list(E.rho_files_of(name, data_root)) if name in N.DOMS else oral_split(name)[1]


def some(files, n):
    """n of the files, spread evenly over their clusters (class image, run, person): the draw for the pooled world, where every set counts the same."""
    by = collections.defaultdict(list); rng = np.random.default_rng(0)
    for f in files:
        by[source_image(f)].append(f)
    keys = sorted(by); order = [[by[k][i] for i in rng.permutation(len(by[k]))] for k in (keys[i] for i in rng.permutation(len(keys)))]; out = []
    while len(out) < n:
        live = [q for q in order if q][:n - len(out)]
        if not live:
            raise ValueError(f'only {len(out)} of {n} files')
        out += [q.pop() for q in live]
    return out


def pooled_stop(fold, data_root=DATA_ROOT):
    """{set: 96 cubes}"""
    return {m: some(stop_files(m, data_root), N_STOP_POOLED) for m in members(fold)}


def pooled_factors(fold, data_root=DATA_ROOT):
    """{set: 200 cubes}"""
    return {m: some(factor_files(m, data_root), N_FACTORS) for m in members(fold)}
