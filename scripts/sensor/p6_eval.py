"""The scores of Phase 6 (spec 2026-12-23 one-model-three-datasets, section 6): one record per test set, sensor setting, world and network. Names, worlds and groups: p6_domains.py.

    python scripts/sensor/p6_eval.py --freeze                                            # first: every network and field, once
    python scripts/sensor/p6_eval.py --tasks                                             # the commands that follow, for one process per GPU
    python scripts/sensor/p6_eval.py --pick --set F                                      # which dataset does every reading tell?
    python scripts/sensor/p6_eval.py --set F --world F --settings device1_60 device1_40  # the scores: all networks that the report wants there
    python scripts/sensor/p6_eval.py --picked --set F                                    # the cubes whose reading tells another dataset, in that one's world
    ... --clean 8 --out_dir <dir>                                                        # the same on 8 monitoring cubes, before anything is frozen

Everything is computed by Phase 5's functions (eval_wiener_diffusion.py, E below); this file only says which field, turns, cube-mean part and factors
belong to a network in a world, and which records there are. Of B_W ('B') the estimate from K draws, of D_WA ('D') the one with the additions B_W has.
Every estimate and draw is clamped to [-1, 1]; scores in % of the range, per cube:

  rmse_pct      on the 64-band grid: decides
  rmse31_pct    the error projected to the 31 bands of the cubes by least squares
  crps, cov90   of B's and the mixtures' draws, and of W's posterior
  energy        dev_wiener_diffusion.energies

Records of oral sets go to p6_domains.ROOT6, outside git: they link images to persons. A record is never overwritten; --missing leaves out the ones that
exist. A cube's draws are numbered by its place in the full list of its set, so --picked repeats the noise of the other records.
"""
import argparse
import collections
import contextlib
import functools
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.field_mixture import FieldMixture, check_field_mixture, load_field_mixture  # noqa: E402
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.sensor_config import SENSOR_DIR, TRAIN_KEYS, load_config, training_sha  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import eval_wiener_diffusion as E  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import p6_select_epoch as SEL6  # noqa: E402
from scripts.sensor import select_epoch_clean as SEL  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.p5_networks import RECIPE, frozen_networks  # noqa: E402
from scripts.sensor.p6_make_test_cubes import test_files  # noqa: E402

TURNS = {w: D6.symmetry(w) for w in D6.WORLDS}
KIND5 = dict(B='B_W', D='D_WA')                  # Phase 5's names of the two methods
RECIPES = dict(O=dict(RECIPE, stopping=D6.STOPPING['O']), P=dict(RECIPE, steps=24000, n_train=27000, stopping=D6.STOPPING['P']))       # of the parts of Phase 6
READING = tuple(k for k in TRAIN_KEYS if k not in ('prior_sha256', 's_floor01'))         # of a sensor config: everything a reading can depend on
sha = functools.lru_cache(maxsize=None)(file_sha256)


@contextlib.contextmanager
def swapped(where, **new):
    """Inside, the module `where` uses these values. Phase 6 changes a table or one step of some functions of Phase 5; every other line stays as it was reviewed."""
    old = {k: getattr(where, k) for k in new}
    try:
        for k, v in new.items():
            setattr(where, k, v)
        yield
    finally:
        for k, v in old.items():
            setattr(where, k, v)


# ----------------------------------------------------------------------------- worlds, readings, scores
class World6(E.World):
    """E.World of any world of p6_domains."""

    def __init__(self, name, device, data_root=DATA_ROOT):
        with swapped(N, SYMMETRY=TURNS):
            super().__init__(name, device, data_root, D6.spatial(name), D6.mixture(name))
        self.to31 = torch.linalg.pinv(DEV.N_A(self.device))                              # [31, 64]


class Setting6(E.Setting):
    """A setting of the set `name` read in any world. files: the set's full list, where a cube's place numbers its draws."""

    def __init__(self, world, setting, name, files):
        super().__init__(world, setting); self.place = {f: i for i, f in enumerate(files)}; self.sha = None; own = load_config(D6.spatial(name)[0])
        bad = [f'{k}: {world.cfg[k]!r}, {name} has {own[k]!r}' for k in READING if world.cfg[k] != own[k]]
        if bad:
            raise ValueError(f'the cubes of {name} would be read in another way in the world {world.dom}: ' + '; '.join(bad))
        there = HFDSensorSim(world.data_root, 'test', own, device=self.ds.sensor['device'], setting=self.ds.setting, prior_path=world.prior_path)
        self.ds.img_list = there.img_list = list(files[:1]); a, b = self.ds[0], there[0]
        if self.ds.R_sha256 != there.R_sha256 or a['sigma'] != b['sigma'] or not np.array_equal(a['y'], b['y']):
            raise ValueError(f'{setting}: the reading of a cube of {name} is not the same in the world {world.dom}')

    def batches(self, files, size=E.CHUNK):
        h = hashlib.sha256()
        for b in super().batches(files, size):
            b.j = [self.place[files[i]] for i in b.j]; h.update(b.meas.y.cpu().numpy().tobytes()); yield b
        self.sha = h.hexdigest()                 # of all readings: records of one list must agree on it, whatever the world


def point(w, est, x):
    e = est.double() - x.double(); e31 = torch.einsum('lc,bchw->blhw', w.to31, e)
    return dict(rmse_pct=E.rmse_pct(est, x), rmse31_pct=E.rmse_pct(e31, torch.zeros_like(e31)), energy=DEV.energies(w.field, w.U, e, e))


def spread(d, x):
    """crps and cov90 of the draws d [K, B, C, H, W], one cube at a time as in E.draw_scores."""
    one = [(E.crps_draws(d[:, i:i + 1], x[i:i + 1]), E.covered_draws(d[:, i:i + 1], x[i:i + 1])) for i in range(len(x))]
    return dict(crps=np.concatenate([E.per_cube(c, 50.0) for c, _ in one]), cov90=np.concatenate([E.per_cube(c) for _, c in one]))


# ----------------------------------------------------------------------------- methods
def union(mixtures):
    """The mixture that first draws one of the mixtures, each with the same probability: its evidence is their mean evidence, its posterior theirs, weighted by evidence."""
    a = mixtures
    if any(not np.array_equal(m['bins'], a[0]['bins']) for m in a):
        raise ValueError('mixtures of cubes of different sizes')
    return dict(kind=a[0]['kind'], bins=a[0]['bins'], pi=np.concatenate([m['pi'] / len(a) for m in a]), **{k: np.concatenate([m[k] for m in a]) for k in ('mu', 'C_bins')})


class Classical6:
    """W and the mixtures {method: FieldMixture}, scored as E.Classical scores W and W_mix."""

    def __init__(self, world, mixtures):
        self.world, self.mixtures, self.calls = world, mixtures, dict.fromkeys(('W', *mixtures), 0)

    def score(self, st, b, scale):
        w = self.world; raw, sec = b.W; W, sd = raw.clamp(-1, 1), st.err.sd(); took = dict(W=sec)
        out = dict(W=dict(point(w, W, b.x), crps=E.per_cube(E.crps_gaussian(W, sd, b.x), 50.0), cov90=E.per_cube(E.covered_gaussian(W, sd, b.x))))
        y = b.meas.y + torch.as_tensor(st.b).to(b.meas.y)[None, :, None, None]           # FieldMeasurement holds the reading without its constant
        for m, mix in self.mixtures.items():
            t = w.clock(); post = mix.posterior(st.H, st.b, y, st.sigma); est = post.mean().clamp(-1, 1); took[m] = w.clock() - t
            out[m] = dict(point(w, est, b.x), **spread(torch.stack([post.draw([WD.draw_seed(k, c) for c in b.j]).float() for k in range(E.K)]), b.x))
        return out, took


def weighted(world):
    """Whether every cube counts by 1 / its own error energy in alpha, rho and the regressor's factors: in the worlds of Phase 6, where otherwise one dataset (pooled) or a few patches of one
    person (oral, ruling 9) would decide them. In those of flowers and HSI-Drive the factors are Phase 5's."""
    return world.dom not in N.DOMS


class OwnErrorFactors(WD.Factors):
    """Every cube counts by 1 / its own error energy under W."""

    def add(self, d, y):
        super().add(d, y, 1.0 / (y ** 2).sum((1, 2, 3)))


class Regressor6(E.Regressor):
    """D: E.Regressor's '+cm'. The bare estimate is not wanted, so a network of zeros stands in for it."""

    def __init__(self, world, net, cube_mean, files):
        super().__init__(world, 'D_WA', lambda x, cond, t: torch.zeros_like(x), net, cube_mean, files); self.calls = dict(D=len(self.turns))

    def fit(self, files):
        with swapped(WD, Factors=OwnErrorFactors) if weighted(self.world) else contextlib.nullcontext():
            return super().fit(files)

    def score(self, st, b, scale):
        est, took = self.estimates(b)
        return dict(D=point(self.world, est['D_WA+cm'], b.x)), dict(D=took['D_WA+cm'])


class Prior6(E.Prior):
    """B."""

    def __init__(self, world, net, rho):
        super().__init__(world, net, 'uncond_w3', rho, E.K, E.STEPS); self.calls = dict(B=self.calls['B_W'])

    def score(self, st, b, scale):
        est, d, sec = self.estimate(b, self.K)
        return dict(B=dict(point(self.world, est.clamp(-1, 1), b.x), **spread(d, b.x))), dict(B=sec)


# ----------------------------------------------------------------------------- the files of a network
def rel(path):
    return os.path.relpath(path, RESULTS_ROOT)


def named(path):
    return dict(path=rel(path), sha256=sha(path))


def world_files(world):
    cfg, prior = D6.spatial(world); return dict(config=named(cfg), prior=named(prior), basis=named(WD.basis_file(prior)))


def list_file(name):
    """The file that holds the test cubes of a set."""
    return D6.TEST2 if name in N.DOMS else D6.lists(name)


def joint(version, fold):
    """The description of a joint training, after comparing it with the files in use here."""
    path = D6.joint_file(version, fold); keys = ('config', 'prior', 'basis', 'file_lists')
    with open(path) as f:
        j = json.load(f)
    want = []
    for d in D6.members(fold):
        w = d if version == 'S' else f'P{fold}'; q = {k: v['sha256'] for k, v in world_files(w).items()}
        want.append(dict(set=d, world=w, symmetry=D6.symmetry(d), **q, file_lists=D6.lists(d) and sha(D6.lists(d))))
    have = [dict({k: p[k] for k in ('set', 'world', 'symmetry')}, **{k: p['sha256'].get(k) for k in keys}) for p in j['parts']]
    bad = [f'{w["set"]}: {[k for k in w if h[k] != w[k]]}' for h, w in zip(have, want) if h != w]
    if (j['version'], j['fold'], len(have)) != (version, fold, len(want)) or bad:
        raise ValueError(f'{path} does not describe version {version} of fold {fold} with the files in use: {bad}')
    return named(path)


def cube_mean(world, g):
    """(the part of the network g in this world, its provenance), checked by E.small_networks against the recipe, the world, the seed and the turns."""
    recipe = RECIPES.get(world.dom[0], RECIPE)
    with swapped(N, SYMMETRY=TURNS), swapped(E, cube_mean_file=lambda dom, kind, seed: D6.part_file(g.kind, dom, seed), RECIPE=recipe):
        return E.small_networks(world, KIND5[g.kind], D6.part_seed(g, world.dom))


def epoch_of(g, part):
    """The chosen epoch; part: the sha256 of the cube-mean part a Phase 5 regressor is used with."""
    return SEL6.selected(g) if D6.is_new(g) else SEL.selected(D6.run_name(g), part if g.kind == 'D' else None)


def checkpoint(g, epoch):
    """(checkpoint, provenance) of a network; its meta must be that of the training which the spec asks for."""
    d = g.kind == 'D'; want = dict(mode='regress_fam' if d else 'uncond_w3', seed=g.seed, sensor_device='device1')
    if d:
        want.update(augment_cubes=True, sequential_only=True, random_sensor=False)
    if g.version in 'SP':
        trained = want['sensor_config_sha'] = joint(g.version, int(g.where[1:]))['sha256']
    else:
        cfg, prior = D6.spatial(g.where); trained = sha(prior); want.update(sensor_config_sha=training_sha(load_config(cfg)), symmetry=D6.symmetry(g.where))
    ck, prov = E.checkpoint(SimpleNamespace(prior_sha=trained), D6.run_name(g), epoch, want)
    if g.version in 'SP':
        del prov['options']['symmetry']          # the meta has none: every cube was turned by the rule of its own set, which joint() has checked
    lists = (ck['meta'].get('file_lists') or {}).get('sha256') if g.version in '1L' else None
    if g.version in '1L' and lists != (D6.lists(g.where) and sha(D6.lists(g.where))):
        raise ValueError(f'{D6.run_name(g)} was trained on another file list than that of {g.where}')
    return ck, prov


def network_files(worlds, g):
    """(checkpoint, {world: cube-mean part}, provenance as in the manifest) of a network in the worlds given."""
    parts = {w.dom: cube_mean(w, g) for w in worlds}; ck, prov = checkpoint(g, epoch_of(g, next(iter(parts.values()))[1]['sha256']))
    return ck, {w: p for w, (p, _) in parts.items()}, dict(checkpoint=prov, parts={w: q for w, (_, q) in parts.items()})


# ----------------------------------------------------------------------------- the manifest
def manifest_path():
    return os.path.join(SENSOR_DIR, 'p6_networks.json')


def frozen():
    """(the manifest, the sha256 of its file)"""
    if not os.path.exists(manifest_path()):
        raise ValueError(f'{manifest_path()} does not exist: no test cube is read before the networks are frozen (p6_eval.py --freeze)')
    with open(manifest_path(), 'rb') as f:
        raw = f.read()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def agree(have, want, what):
    """Files (nested dicts with path, sha256 and, for a checkpoint, epoch) that must be the frozen ones."""
    if 'sha256' in have:
        k = ('path', 'epoch', 'sha256'); a, b = ([(q or {}).get(i) for i in k] for q in (have, want))
        if a != b:
            raise ValueError(f'{what} is not what was frozen: {a}, frozen {b}')
    else:
        for q, v in have.items():
            agree(v, (want or {}).get(q), f'{what}, {q}')


def as_phase5(d, g):
    """What Phase 5 froze for one of its specialists."""
    q = frozen_networks(d)[0]['groups'][f'{KIND5[g.kind]}_s{g.seed}']
    return dict(checkpoint=q['checkpoint_cm' if g.kind == 'D' else 'checkpoint'], parts={d: q['cube_mean']})


def freeze():
    """Write the manifest: every file that a score depends on, each checked; no network that did not learn. No cube is read."""
    if os.path.exists(manifest_path()):
        raise FileExistsError(f'{manifest_path()}: the networks of Phase 6 are frozen')
    worlds = {w: World6(w, 'cpu') for w in D6.WORLDS}; groups = {}
    res = dict(worlds={w: world_files(w) for w in worlds}, mixtures={d: mixture(d)[1] for d in D6.SETS}, lists={d: named(list_file(d)) for d in D6.SETS},
               joint={f'{v}_f{f}': joint(v, f) for v in 'SP' for f in D6.FOLDS})
    for g in D6.groups():
        groups[D6.name_of(g)] = q = network_files([worlds[w] for w in D6.worlds_of(g)], g)[2]
        if D6.is_new(g):
            SEL6.confirm(g, q['checkpoint'])
    for d in N.DOMS:
        old = frozen_networks(d)[0]; agree(res['mixtures'][d], old['groups']['classical']['mixture'], f'the mixture of {d} (Phase 5)')
        if [old[k] for k in E.fixed(worlds[d])] != list(E.fixed(worlds[d]).values()):
            raise ValueError(f'the field or the sensor config of {d} is not the one of Phase 5')
        for g in D6.groups():
            if g.where == d and not D6.is_new(g):
                agree(as_phase5(d, g), groups[D6.name_of(g)], f'{D6.name_of(g)} (Phase 5)')
    same = [n for n, k in collections.Counter(q['checkpoint']['sha256'] for q in groups.values()).items() if k > 1]
    if same:
        raise ValueError(f'one checkpoint stands for several networks: {same}')
    E.SE.write_record(manifest_path(), dict(name='p6_networks', phase='p6', groups=groups, **res, git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S')))
    print(f'{manifest_path()}: {len(groups)} networks, {len(worlds)} worlds')


# ----------------------------------------------------------------------------- what is scored
def folds_of(name):
    """The folds whose joint networks and mixtures a set meets: its own, or all three for flowers and HSI-Drive."""
    return D6.FOLDS if name in N.DOMS else (D6.fold_of(name),)


def wanted(name, setting, world):
    """The groups that the report reads for a set in a world: the set's own world (all its networks and the classical methods), the pooled worlds of its folds
    (version P, and W as its start), and for one setting the worlds of the other datasets (their specialists)."""
    if world == name or (world in D6.POOLED and D6.fold_of(world) in folds_of(name)):
        return ['classical'] + [D6.name_of(g) for g in D6.groups() if name in D6.sets_of(g) and world in D6.worlds_of(g)]
    if setting == D6.CROSS and world in D6.SETS and not (name[0] == world[0] == 'O'):
        return [D6.name_of(g) for g in D6.groups() if g.version == '1' and g.where == world and (world[0] == 'O' or g.seed in D6.CROSS_SEEDS)]
    return []


def record_name(name, setting, world, group, picked=False):
    return f"p6_{name}_{setting}_{world}_{group}{'_picked' if picked else ''}"


def picks_name(name, setting):
    return f'p6_picks_{name}_{setting}'


def plan(name, world, settings, groups):
    """{setting: {group: None}} (None: every cube of the set)"""
    every = {s: wanted(name, s, world) for s in D6.SETTINGS}; settings = settings or [s for s in every if every[s]]
    bad = [s for s in settings if not every.get(s)] + [g for g in groups if g != 'all' and not any(g in every[s] for s in settings if s in every)]
    if bad or not settings or len(set(settings)) != len(settings):
        raise ValueError(f'{bad or settings}: not scored for the set {name} in the world {world}, or given twice')
    return {s: {g: None for g in every[s] if 'all' in groups or g in groups} for s in settings}


def concerned(name, setting, picks):
    """{world: {group: places of cubes}} for the cubes whose reading picks another dataset than their own: there version S of the fold and the specialists of that
    dataset ('the switch') work in the wrong world."""
    out = {}
    for f in folds_of(name):
        for i, p in enumerate(picks[str(f)]):
            for g in D6.groups() if p != name else ():
                if (g.version == 'S' and g.where == f'f{f}') or (g.version == '1' and g.where == p):
                    out.setdefault(p, {}).setdefault(D6.name_of(g), set()).add(i)
    return {w: {g: sorted(i) for g, i in q.items()} for w, q in out.items()}


def clean_cubes(name, n):
    """n monitoring cubes, spread over the clusters; none of the cubes that measure the factors if there are enough others."""
    every, taken = D6.clean_files(name, DATA_ROOT), set(D6.factor_files(name, DATA_ROOT)); free = [f for f in every if f not in taken]
    return D6.some(free if len(free) >= n else every, n)


def cubes_of(a):
    """(absolute paths, clusters) of the cubes to score, in the order that numbers their draws."""
    if a.clean:
        files = [os.path.normpath(os.path.join(DATA_ROOT, f)) for f in clean_cubes(a.set, a.clean)]
        return files, [D6.person(f) for f in files]                                      # the folder: class, recording run or person
    return test_files(a.set, DATA_ROOT)


def output_of(a):
    """name -> path. Flowers and HSI-Drive: in git; oral: not."""
    folder = a.out_dir or (E.SE.EVAL_DIR if a.set in N.DOMS else os.path.join(D6.ROOT6, 'eval'))
    return lambda name: os.path.join(folder, name + '.json')


# ----------------------------------------------------------------------------- the run
def factor_files(world):
    """The monitoring cubes that measure alpha, rho and the regressor's factors in a world."""
    return sum(D6.pooled_factors(D6.fold_of(world), DATA_ROOT).values(), []) if world in D6.POOLED else D6.factor_files(world, DATA_ROOT)


def mixture(name):
    """(W_mix of a set, provenance)"""
    path = D6.mixture(name); mix = load_field_mixture(path); check_field_mixture(mix); return mix, named(path)


def classical(world, name):
    """W, W_mix and the mixture over all three datasets in the set's own world, W in the others."""
    mixtures, prov, on = {}, {}, lambda m: FieldMixture(m, world.device)
    if world.dom == name:
        got = {d: mixture(d) for d in dict.fromkeys(m for f in folds_of(name) for m in D6.members(f))}; prov = {d: p for d, (_, p) in got.items()}
        mixtures['W_mix'] = on(got[name][0])
        for f in folds_of(name):
            mixtures[f'W_mix3_f{f}' if name in N.DOMS else 'W_mix3'] = on(union([got[m][0] for m in D6.members(f)]))
    c = Classical6(world, mixtures); c.provenance = dict(mixtures=prov); return c


def make(world, group, name, manifest=None):
    """The group, ready to score in this world. manifest: its files must be the frozen ones."""
    if group == 'classical':
        c = classical(world, name)
        if manifest:
            agree(c.provenance['mixtures'], manifest['mixtures'], 'the mixture')
        return c
    g = D6.parse(group); ck, parts, prov = network_files([world], g); part = parts[world.dom]; files = factor_files(world.dom)
    if manifest:
        agree(prov, manifest['groups'].get(group), group)
        if g.version in 'SP':
            agree(joint(g.version, int(g.where[1:])), manifest['joint'].get(f'{g.version}_{g.where}'), 'the description of the joint training')
    prov = dict(checkpoint=prov['checkpoint'], cube_mean=prov['parts'][world.dom]); net = E.build(world, ck)
    if g.kind == 'D':
        m = Regressor6(world, net, part, files); prov.update(alpha_sha256=E.array_sha(m.alpha.cpu()))
    else:
        with swapped(WD, calibrate=functools.partial(WD.calibrate, weighted=weighted(world))):
            net, rho = DEV.calibrated(WD.amp(net, part), world.trainers['uncond_w3'], files, world.data_root)
        m = Prior6(world, net, rho); prov.update(rho_sha256=E.array_sha(rho.cpu()), alpha_sha256=E.array_sha(net.alpha.cpu()))
    m.provenance = prov; return m


def provenance(a, st, paths, networks_sha, **more):
    """What every record states of its cubes, its readings, the frozen networks and the code."""
    return dict(more, cubes='clean' if a.clean else 'test', files_sha256=E.list_sha(paths), readings_sha256=st.sha, networks_sha256=networks_sha, git_head=git_head(),
                code_sha256=E.code_sha256(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))


def write(rec, output, release):
    path = output(rec['name']); E.SE.write_record(path, rec); release(path)


def evaluate(a, todo, output, release, manifest, networks_sha):
    """todo {world: {setting: {group: places of cubes, or None}}}. In a world first its networks (compared with the manifest), then the cubes."""
    E.code_sha256(); torch.backends.cuda.matmul.allow_tf32 = True; files = None
    for name, settings in todo.items():
        t0 = time.time(); world = World6(name, a.device, DATA_ROOT); factors = factor_files(name)
        if manifest:
            agree(world_files(name), manifest['worlds'][name], f'the world {name}')
        made = {g: make(world, g, a.set, manifest) for g in dict.fromkeys(g for t in settings.values() for g in t)}
        print(f'world {name}: {len(made)} groups ready, {time.time() - t0:.0f} s', flush=True)
        if files is None:
            files, clusters = cubes_of(a)
            if manifest:
                agree(named(list_file(a.set)), manifest['lists'][a.set], f'the list of {a.set}')
        common = dict(E.fixed(world), factor_files_sha256=E.list_sha(factors), n_factor_files=len(factors),
                      gpu=torch.cuda.get_device_name(world.device) if world.device.type == 'cuda' else None)
        for s, groups in settings.items():
            t0 = time.time(); st = Setting6(world, s, a.set, files); alike = {}
            for g, at in groups.items():         # groups that score the same cubes share W and the zero-network draws
                alike.setdefault(tuple(range(len(files)) if at is None else at), []).append(g)
            for at, live in alike.items():
                some = [files[i] for i in at]; paths = [os.path.relpath(f, DATA_ROOT) for f in some]; got = E.score(st, some, [made[g] for g in live], {})
                common.update(provenance(a, st, paths, networks_sha))
                for g, (acc, sec) in zip(live, got):
                    means = {m: {k: float(np.mean(v)) for k, v in d.items() if k != 'energy'} for m, d in acc.items()}
                    write(dict(name=record_name(a.set, s, name, g, a.picked), phase='p6', set=a.set, setting=dict(st.info, sigma=st.sigma), world=name, group=g, n=len(some), files=paths,
                               clusters=[clusters[i] for i in at], K=E.K, steps=E.STEPS, per_cube=acc, means=means, network_calls={m: made[g].calls[m] for m in acc},
                               seconds_per_cube=sec, provenance=dict(made[g].provenance, **common)), output, release)
                    print(record_name(a.set, s, name, g, a.picked), {m: {k: round(v, 4) for k, v in d.items()} for m, d in means.items()}, 'seconds per cube',
                          {m: round(v, 3) for m, v in sec.items()}, flush=True)
            print(f'{s}: {time.time() - t0:.0f} s', flush=True)


def pick(a, settings, output, release, manifest, networks_sha):
    """Per setting the log evidence of every reading under the mixtures of flowers, HSI-Drive and the fold's oral images, and the dataset with the highest."""
    E.code_sha256(); world = World6(a.set, a.device, DATA_ROOT); got = {d: mixture(d) for d in dict.fromkeys(m for f in folds_of(a.set) for m in D6.members(f))}
    if manifest:
        agree(world_files(a.set), manifest['worlds'][a.set], f'the world {a.set}'); agree({d: p for d, (_, p) in got.items()}, manifest['mixtures'], 'the mixture')
        agree(named(list_file(a.set)), manifest['lists'][a.set], f'the list of {a.set}')
    mixtures = {d: FieldMixture(m, world.device) for d, (m, _) in got.items()}; files, clusters = cubes_of(a); paths = [os.path.relpath(f, DATA_ROOT) for f in files]
    for s in settings:
        st = Setting6(world, s, a.set, files); logs = {d: [] for d in mixtures}
        for b in st.batches(files):
            y = b.meas.y + torch.as_tensor(st.b).to(b.meas.y)[None, :, None, None]
            for d, mix in mixtures.items():
                logs[d] += mix.log_evidence(st.H, st.b, y, st.sigma).tolist()
        evidence = {str(f): np.stack([logs[m] for m in D6.members(f)], 1) for f in folds_of(a.set)}
        if not all(np.isfinite(e).all() for e in evidence.values()):
            raise ValueError(f'{s}: an evidence that is not finite')
        picks = {f: [D6.members(int(f))[i] for i in e.argmax(1)] for f, e in evidence.items()}; right = {f: sum(p == a.set for p in q) for f, q in picks.items()}
        write(dict(name=picks_name(a.set, s), phase='p6', set=a.set, setting=dict(st.info, sigma=st.sigma), n=len(files), files=paths, clusters=list(clusters),
                   members={str(f): list(D6.members(f)) for f in folds_of(a.set)}, evidence={f: e.tolist() for f, e in evidence.items()}, pick=picks, right=right,
                   provenance=provenance(a, st, paths, networks_sha, mixtures={d: p for d, (_, p) in got.items()})), output, release)
        margin = min(float(np.diff(np.sort(e, 1)[:, 1:], axis=1).min()) for e in evidence.values())
        print(picks_name(a.set, s), 'right choices per fold', {f: f'{k} of {len(files)}' for f, k in right.items()}, f'smallest margin in log evidence {margin:.1f}', flush=True)


def read_picks(a, settings, output, networks_sha):
    """{world: {setting: {group: places}}} of the wrong choices in the records of --pick, which must be of the same cubes and networks."""
    todo, files = {}, [os.path.relpath(f, DATA_ROOT) for f in cubes_of(a)[0]]
    for s in settings:
        with open(output(picks_name(a.set, s))) as f:
            r = json.load(f)
        if r['files'] != files or r['provenance']['networks_sha256'] != networks_sha or (r['set'], r['setting']['name']) != (a.set, s):
            raise ValueError(f"{output(picks_name(a.set, s))} is of other cubes, another setting or other frozen networks")
        for w, q in concerned(a.set, s, r['pick']).items():
            todo.setdefault(w, {})[s] = q
    return todo


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], allow_abbrev=False); what = ap.add_mutually_exclusive_group()
    what.add_argument('--freeze', action='store_true', help='check every file and write the manifest; scores nothing')
    what.add_argument('--tasks', action='store_true', help='print the commands that score everything')
    what.add_argument('--pick', action='store_true', help='the evidence of every reading under the three mixtures of a fold')
    what.add_argument('--picked', action='store_true', help='only the cubes with a wrong choice, in the world that was chosen')
    ap.add_argument('--set', choices=D6.SETS); ap.add_argument('--world', choices=D6.WORLDS, help='default: that of the set')
    ap.add_argument('--settings', nargs='+', choices=D6.SETTINGS, default=None, help='default: all that are scored in this world')
    ap.add_argument('--groups', nargs='+', default=['all'], help="'all', classical, or networks by name: B_S_f0_s42")
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--missing', action='store_true', help='leave out the records that exist')
    ap.add_argument('--clean', type=int, default=None, metavar='N', help='N monitoring cubes instead of the test cubes; needs no manifest')
    ap.add_argument('--out_dir', default=None, help='for --clean, and only for it')
    return ap


def main(argv=None):
    ap = get_parser(); a = ap.parse_args(argv)
    if a.freeze or a.tasks:
        other = [k for k, v in vars(a).items() if v != ap.get_default(k) and k not in (('freeze',) if a.freeze else ('tasks', 'clean', 'out_dir'))]
        if other:
            raise ValueError(f'--freeze takes no other option, --tasks only --clean and --out_dir: {other}')
        if a.freeze:
            return freeze()
        return print('\n'.join(f'{c}  # {t / 60:.0f} min' for t, c in tasks(f' --clean {a.clean} --out_dir {a.out_dir}' if a.clean else '', a.clean)))
    if not a.set:
        raise ValueError('--set is needed')
    if (a.pick or a.picked) and (a.world or a.groups != ['all']):
        raise ValueError('--pick and --picked know their worlds and networks: no --world, no --groups')
    manifest = networks_sha = None
    if a.clean is not None:
        if a.clean < 1 or not a.out_dir or os.path.realpath(a.out_dir) in map(os.path.realpath, (E.SE.EVAL_DIR, os.path.join(D6.ROOT6, 'eval'))):
            raise ValueError('records of monitoring cubes need a number of cubes and an --out_dir of their own')
    else:
        if a.out_dir:
            raise ValueError('records of test cubes have one place: no --out_dir')
        manifest, networks_sha = frozen(); E.check_tree()
    output = output_of(a); settings = a.settings or list(D6.SETTINGS); skip = lambda n: a.missing and os.path.exists(output(n))
    if len(set(settings)) != len(settings):
        raise ValueError(f'a setting is given twice: {settings}')
    if a.pick:
        settings = [s for s in settings if not skip(picks_name(a.set, s))]; names = [picks_name(a.set, s) for s in settings]
    else:
        todo = read_picks(a, settings, output, networks_sha) if a.picked else {a.world or a.set: plan(a.set, a.world or a.set, a.settings, a.groups)}
        todo = {w: {s: {g: at for g, at in t.items() if not skip(record_name(a.set, s, w, g, a.picked))} for s, t in q.items()} for w, q in todo.items()}
        todo = {w: {s: t for s, t in q.items() if t} for w, q in todo.items() if any(q.values())}
        names = [record_name(a.set, s, w, g, a.picked) for w, q in todo.items() for s, t in q.items() for g in t]
    if not names:
        return print(f'{a.set}: nothing to score' + (', every reading tells its own dataset or its records exist' if a.picked else ', the records exist'))
    with E.claims([output(n) for n in names]) as release:
        (functools.partial(pick, a, settings) if a.pick else functools.partial(evaluate, a, todo))(output, release, manifest, networks_sha)


# ----------------------------------------------------------------------------- the split into processes
def seconds(world, groups, settings, n):
    """The estimated time of a process on an H100 (measured 2026-12-24): the factors of every network, then its scores of n cubes per setting."""
    n, m, turns = n * len(settings), 600 if world in D6.POOLED else 248 if world == 'F' else 200, 8 if TURNS[world] == 'square' else 2      # m: cubes that measure the factors
    b, d = (sum(g.startswith(k) for g in groups) for k in 'BD')
    return 60 + 5 * len(settings) + b * (0.1 * m + 1.95 * n) + (0.25 * n if b else 0) + d * (20 + turns * 0.005 * (8 * m + n))


def tasks(more='', n=None, limit=3600):
    """[(estimated seconds, command)] for every record of the report: the picks, the scores with the longest first, the cubes with a wrong pick. A queue of one process per GPU that starts
    them in this order keeps the GPUs busy. A process holds one set in one world at all its settings, so no network's factors are measured twice for a set; the B networks, which take nearly
    all the time, are dealt out to processes of at most about an hour. What these repeat is W and the zero-network draws (0.25 s per cube; a B network takes 1.95 s). --picked: a minute, but 7
    (HSI-Drive) to 15 (flowers) for every dataset that was picked wrongly, because all its specialists are needed. more: options for every command; n: cubes per set."""
    cmd, out = f'{sys.executable} scripts/sensor/p6_eval.py ', []; size = {d: n or {'F': 152, 'V': 100}.get(d, 50) for d in D6.SETS}
    for d in D6.SETS:
        for w in D6.WORLDS:
            at = [s for s in D6.SETTINGS if wanted(d, s, w)]; every = wanted(d, at[0], w) if at else []
            if any(wanted(d, s, w) != every for s in at):
                raise ValueError(f'the set {d} in the world {w} has other groups in one setting than in another: one command cannot name them')
            parts = [[g for g in every if g[0] != 'B']]
            for g in (g for g in every if g[0] == 'B'):
                if seconds(w, parts[-1] + [g], at, size[d]) > limit and parts[-1]:
                    parts.append([])
                parts[-1].append(g)
            out += [(seconds(w, p, at, size[d]), f"{cmd}--set {d} --world {w}{more}{'' if len(parts) == 1 else ' --groups ' + ' '.join(p)}") for p in parts if p]
    return [(60, f'{cmd}--pick --set {d}{more}') for d in D6.SETS] + sorted(out, reverse=True) + [(60, f'{cmd}--picked --set {d}{more}') for d in D6.SETS]


if __name__ == '__main__':
    main()
