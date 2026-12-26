"""The epochs of the networks that Phase 6 trains (spec 2026-12-23 one-model-three-datasets, section 5): of a run's 100 checkpoints the one with the lowest mean over its datasets of

    the loss on the dataset's clean monitoring cubes / the same loss of the untrained network (zero output) on the same draws.

The loss is that of Phase 5's choice, by its own functions (select_epoch_clean.py): of B the training loss at 4 fixed noise draws per cube, of D the L1 loss at 2 fixed sequential readings per
cube, after the group's cube-mean part has replaced the cube mean of the estimate, of the untrained network's (W) too. Every dataset is seen in the world of the version: its own field, sensor
config and part (specialists, S, L), or the pooled ones (P). The checkpoints of the 300-epoch control are those of epochs 3, 6, ..., 300.

    python scripts/sensor/p6_select_epoch.py --groups B_S_f0_s42 D_S_f0_s42 --device cuda:0         -> <run>/epoch_p6.json, once; read by selected()
    python scripts/sensor/p6_select_epoch.py --groups B_S_f0_s42 --check_epoch 20 --device cuda:0   -> <run>/check_epoch20.json, once: does the run learn (section 5)? The exit code says it too.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import check_prior_file, load_config, training_sha  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from model.cube_mean_regressor import CubeMeanRegressor  # noqa: E402
from model.residual_wrapper import build_residual_model  # noqa: E402
from scripts.sensor import eval_wiener_diffusion as E  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import select_epoch_clean as SEL  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402

N_CANDIDATES = 100


def epoch_file(g):
    return os.path.join(SEL.run_dir(D6.run_name(g)), 'epoch_p6.json')


def check_at(g):
    """The epoch of the check 'does it learn' (section 5): the control's first checkpoint from epoch 20 on is that of epoch 21."""
    return 21 if g.version == 'L' else 20


def check_file(g, epoch=None):
    return os.path.join(SEL.run_dir(D6.run_name(g)), f'check_epoch{epoch or check_at(g)}.json')


def candidates(g):
    """The epochs a network is chosen from: as many for every run."""
    step = D6.epochs_of(g) // N_CANDIDATES; return range(step, D6.epochs_of(g) + 1, step)


def world_of(g, name):
    """The world in which the network sees the cubes of a set."""
    return f'P{g.where[1:]}' if g.version == 'P' else name


def selected(group):
    """The chosen epoch of a new network ('B_S_f0_s42' or its D6.Group). The epoch of a regressor belongs to its cube-mean parts: they must be the files it was chosen with."""
    g = D6.parse(group) if isinstance(group, str) else group; path = epoch_file(g)
    with open(path) as f:
        r = json.load(f)
    if (r['group'], r['run']) != (D6.name_of(g), D6.run_name(g)):
        raise ValueError(f"{path} belongs to {r['group']} ({r['run']}), not to {D6.name_of(g)}")
    now = {w: file_sha256(D6.part_file('D', w, D6.part_seed(g, w))) for w in D6.worlds_of(g)} if g.kind == 'D' else {}
    if {w: p['sha256'] for w, p in r['part'].items()} != now:
        raise ValueError(f"{path}: the epoch was chosen with the cube-mean parts {r['part']}, not with those in use ({now})")
    return int(r['epoch'])


def confirm(g, checkpoint):
    """Before a network is frozen: it learned, and `checkpoint` (epoch, sha256) is the very file its epoch was chosen on, not that of another training in the same folder. That the check saw the
    same training is told by its loss, which the choice computed again on the same cubes and draws: equal to the last bit. The sha256 of the checked file cannot tell it, because the check ran
    before the training rewrote that file without the optimizer's state (--light_checkpoints; ruling 12)."""
    with open(check_file(g)) as f:
        c = json.load(f)
    if (c['group'], c['run'], c['epoch'], c['learns']) != (D6.name_of(g), D6.run_name(g), check_at(g), True):
        raise ValueError(f"{check_file(g)}: {D6.name_of(g)} did not pass the check at epoch {check_at(g)} (learns: {c['learns']}); this needs a ruling (spec, section 5)")
    with open(epoch_file(g)) as f:
        r = json.load(f)
    seen = lambda q: [q['loss'][str(check_at(g))], *(q[k] for k in ('start', 'part', 'files_sha256', 'prior_sha256'))]
    if (r['epoch'], r['checkpoint_sha256']) != (checkpoint['epoch'], checkpoint['sha256']) or seen(c) != seen(r):
        raise ValueError(f'{D6.run_name(g)}: its checkpoints are not the ones on which it was checked and its epoch chosen')


# ----------------------------------------------------------------------------- the run
def files_of(world, name, config=None):
    """The sha256 entries of a set's part in a joint json; config: another one than the world's."""
    (cfg, prior), lists = D6.spatial(world), D6.lists(name)
    return dict(config=file_sha256(config or cfg), prior=file_sha256(prior), basis=file_sha256(WD.basis_file(prior)), file_lists=lists and file_sha256(lists))


def joint_sha(version, fold, floor=None):
    """The sha256 of the description of a joint training, which must name the files in use now; floor: that of a pilot run."""
    path = D6.joint_file(version, fold, floor); world = lambda s: s if version == 'S' else f'P{fold}'; config = None if floor is None else D6.pilot_config(fold, floor)
    with open(path) as f:
        j = json.load(f)
    have = [(p['set'], p['world'], p['symmetry'], p['sha256']) for p in j['parts']]
    if (j['version'], j['fold'], have) != (version, fold, [(s, world(s), D6.symmetry(s), files_of(world(s), s, config)) for s in D6.members(fold)]):
        raise ValueError(f'{path} does not describe version {version} of fold {fold} with the files in use')
    return file_sha256(path)


def training_of(g):
    """What the meta of every checkpoint must say: the data, prior and options of the training that the spec gives this network."""
    want = dict(mode='uncond_w3' if g.kind == 'B' else 'regress_fam', seed=g.seed, num_epochs=D6.epochs_of(g), sensor_device='device1')
    if g.kind == 'D':
        want.update(loss_type='l1', augment_cubes=True, sequential_only=True)
    if g.version in 'SP':
        sha = joint_sha(g.version, int(g.where[1:])); return dict(want, prior_sha256=sha, sensor_config_sha=sha)
    cfg, prior = D6.spatial(g.where); lists = D6.lists(g.where)
    return dict(want, prior_sha256=file_sha256(prior), sensor_config_sha=training_sha(load_config(cfg)), symmetry=D6.symmetry(g.where), file_lists=lists and file_sha256(lists))


def weights(path, epoch, want):
    """(weights, meta) of a checkpoint of the wanted training; it may have been saved without the optimizer's state."""
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True); meta = ck['meta']; args = meta['args']
    have = dict(meta, seed=args['seed'], num_epochs=args['num_epochs'], loss_type=args['loss_type'], symmetry=meta.get('symmetry', 'square'), file_lists=(meta.get('file_lists') or {}).get('sha256'))
    bad = [f'{k}: {have.get(k)!r}, required {v!r}' for k, v in want.items() if have.get(k) != v]
    if bad or ck['epoch'] + 1 != epoch or meta.get('random_sensor'):
        raise ValueError(f"{path} (epoch {ck['epoch'] + 1}) is not of the training that Phase 6 asks for: " + '; '.join(bad))
    return ck['model_state_dict'], meta


# ----------------------------------------------------------------------------- the loss
@contextlib.contextmanager
def in_world(world):
    """Inside, select_epoch_clean reads the config and the prior of this world, whatever dataset it is told: its losses are used as they were reviewed."""
    old, pair = N.spatial, D6.spatial(world); N.spatial = lambda dom: pair
    try:
        yield
    finally:
        N.spatial = old


def part_of(g, world, device):
    """(the regressor's cube-mean part in a world, {path, sha256})"""
    path = D6.part_file('D', world, D6.part_seed(g, world)); st = torch.load(path, map_location='cpu', weights_only=False); prior = D6.spatial(world)[1]
    want = dict(dom=world, seed=D6.part_seed(g, world), sensors='device1', symmetry=D6.symmetry(world), prior_sha256=file_sha256(prior), stopping=D6.STOPPING.get(world[0]))
    if {k: st.get(k) for k in want} != want:
        raise ValueError(f'{path} does not belong to {D6.name_of(g)} in the world {world}')
    return CubeMeanRegressor.load(WD.load_field(prior, device), st), dict(path=os.path.relpath(path, RESULTS_ROOT), sha256=file_sha256(path))


def losses(g, meta, device, data_root):
    """({set: f(net) -> its loss on the set's clean cubes}, {set: the cubes}, {world: the part}); meta: of any checkpoint of the run."""
    fs, files, parts = {}, {s: D6.clean_files(s, data_root) for s in D6.sets_of(g)}, {}
    for s in files:
        w = world_of(g, s); cfg, prior = D6.spatial(w); config = load_config(cfg); check_prior_file(config, prior)
        with in_world(w):
            if g.kind == 'B':
                fs[s] = SEL.diffusion_loss(meta, s, files[s], device, data_root)
            else:                                # a joint run states the sha256 of its joint json, which training_of has compared with the config of this world
                part, parts[w] = part_of(g, w, device); fs[s] = SEL.regressor_loss(dict(meta, sensor_config_sha=training_sha(config)), s, files[s], device, data_root, part)
    return fs, files, parts


def judge(g, epochs, device, data_root):
    """The record of a network at these epochs: every loss over the untrained network's."""
    run, want, val = D6.run_name(g), training_of(g), {}; at = {e: os.path.join(SEL.run_dir(run), f'checkpoint_epoch_{e}.pth') for e in epochs}
    for e, path in at.items():
        state, meta = weights(path, e, want)
        if not val:
            net = build_residual_model(meta['mode'], int(meta['base_channels'])).to(device).eval()
            fs, files, parts = losses(g, meta, device, data_root); start = {s: f(WD.zero_net) for s, f in fs.items()}
        net.load_state_dict(state); val[e] = {s: f(net) / start[s] for s, f in fs.items()}
    return dict(run=run, group=D6.name_of(g), loss=val, mean={e: sum(v.values()) / len(v) for e, v in val.items()}, start=start, part=parts, files_sha256={s: E.list_sha(f) for s, f in files.items()},
                n_files={s: len(f) for s, f in files.items()}, mode=meta['mode'], prior_sha256=want['prior_sha256'], git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--groups', nargs='+', required=True); ap.add_argument('--check_epoch', type=int, help='only this epoch of a run that may still be training: does it learn?')
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--data_root', default=DATA_ROOT)
    a = ap.parse_args(argv); device = torch.device(a.device); torch.backends.cuda.matmul.allow_tf32 = True; jobs, dead = [], []
    for name in a.groups:                        # everything is there before the first loss
        g = D6.parse(name); epochs = candidates(g) if a.check_epoch is None else [a.check_epoch]
        out = epoch_file(g) if a.check_epoch is None else check_file(g, a.check_epoch)
        if not D6.is_new(g):
            raise ValueError(f"{name} is a network of Phase 5: its epoch is chosen (select_epoch_clean.selected)")
        if os.path.exists(out):
            raise FileExistsError(out)
        missing = sorted(set(epochs) - {e for e, _ in SEL.checkpoints(D6.run_name(g))})
        if missing:
            raise ValueError(f'{D6.run_name(g)}: no checkpoint of the epochs {missing}')
        jobs.append((g, epochs, out))
    for g, epochs, out in jobs:
        t0 = time.time(); r = judge(g, epochs, device, a.data_root); finite = all(math.isfinite(x) for v in r['loss'].values() for x in v.values())
        file_of = lambda e: file_sha256(os.path.join(SEL.run_dir(r['run']), f'checkpoint_epoch_{e}.pth'))
        show = lambda e: ', '.join(f'{s} {x:.4f}' for s, x in r['loss'][e].items())
        if a.check_epoch is not None:
            learns = finite and all(x < 1.0 for x in r['loss'][a.check_epoch].values()); E.SE.write_record(out, dict(r, epoch=a.check_epoch, checkpoint_sha256=file_of(a.check_epoch), learns=learns)); dead += [] if learns else [D6.name_of(g)]
            print(f"{r['run']}: epoch {a.check_epoch} {'learns' if learns else 'DOES NOT LEARN'} (loss over the untrained network's: {show(a.check_epoch)}), {time.time() - t0:.0f} s", flush=True)
            continue
        if not finite:
            raise ValueError(f"{r['run']}: losses that are not finite at the epochs {[e for e, v in r['loss'].items() if not all(map(math.isfinite, v.values()))]}: this needs a ruling")
        best = min(r['mean'], key=r['mean'].get); E.SE.write_record(out, dict(r, epoch=best, checkpoint_sha256=file_of(best)))
        print(f"{r['run']}: epoch {best} (mean {r['mean'][best]:.4f}: {show(best)}; epoch {epochs[-1]}: {r['mean'][epochs[-1]]:.4f}), {time.time() - t0:.0f} s", flush=True)
    if dead:
        sys.exit(f'these networks do not learn: {dead}; a change needs a ruling (spec, section 5)')


if __name__ == '__main__':
    main()
