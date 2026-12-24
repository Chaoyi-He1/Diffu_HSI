"""Phase 6: the Gaussian fields, configs and mixtures of the oral folds, the pooled fields of version P, and the descriptions of the joint trainings (spec 2026-12-23
one-model-three-datasets, section 3). Flowers and HSI-Drive use the files of Phase 5. Everything goes to p6_domains.ROOT6; every file is written once, an existing one is refused.

    1. --what oral --fold f           O<f>: the spatial prior of make_spatial_prior.py (its draw of 3,000 training patches; no snapshot tables), config with the oral floor, basis, W_mix
    2. --what pooled --fold f         P<f>: the field of the union of F, V and O<f>, its basis, and the configs of the floor pilot
    3. --what joint --version S       the joint json of version S; needs 1
       --what joint --version pilot   those of the pilot, one per floor; needs 2
    4. --what pooled_config --fold f  the config of P<f> with the floor that won the pilot (ROOT6/floor_pilot.json)
    5. --what joint --version P       needs 4

The basis (model/wiener_diffusion.load_field) fixes the signs of the eigenvectors that the networks' inputs and outputs are coordinates along: it is written here, before any
training, and the joint json holds its sha256.

    python scripts/sensor/p6_make_fields.py --what oral --fold 0 --device cuda:0
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader import field_mixture as FM  # noqa: E402
from data_loader import spatial_mmse as SM  # noqa: E402
from data_loader.linear_estimate import load_prior  # noqa: E402
from data_loader.sensor_config import CONFIG_PATH, check_prior_file, load_config, load_file_lists, training_sha  # noqa: E402
from data_loader.sensor_model import load_sensor  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, PRIOR, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from scripts.fit_linear_prior import atomic_savez, load_cube  # noqa: E402
from scripts.sensor import p6_domains as D6  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.make_field_mixture import moments, training_files  # noqa: E402

N_TRAIN, N_FIT, SEED = 9000, 3000, 0             # patches per set; of them for a spatial prior (make_spatial_prior.py); the seed of both fits
K_MIX, RESTARTS = 256, 3                         # W_mix as Phase 5 chose it for both datasets; not searched again


def train_files(name, data_root):
    """The training patches of a set (absolute paths): the ones its networks see."""
    files = training_files(name, data_root) if name in N.DOMS else load_file_lists(D6.lists(name), data_root)[0]['train']
    if len(files) != N_TRAIN or len(set(files)) != N_TRAIN:
        raise ValueError(f'{name}: {len(set(files))} training patches, expected {N_TRAIN}')
    return files


def list_sha(files, data_root):
    """As make_field_mixture.run."""
    return hashlib.sha256('\n'.join(os.path.relpath(f, data_root) for f in files).encode()).hexdigest()


def refuse(paths):
    for p in paths:
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; the fields are built once')


def write_json(path, obj):
    with open(path, 'x') as f:
        json.dump(obj, f, indent=1)
    print(f'wrote {path} (sha256 {file_sha256(path)})', flush=True)


# ----------------------------------------------------------------------------- fits
def fit_spatial(files, data_root):
    """make_spatial_prior.py's prior of these training patches, without the snapshot tables."""
    base = load_config(CONFIG_PATH); check_prior_file(base, PRIOR)
    files = random.Random(SEED).sample(files, min(N_FIT, len(files))); H, W, L = load_cube(files[0]).shape
    mu, C = SM.fit_moments((load_cube(f) for f in files), H, W, L)
    p = dict(kind=np.array(SM.KIND), mu=mu, C_bins=C, bins=SM.radial_bins(H, W), R=load_sensor('device1', data_root)['R'], s=np.float64(load_prior(PRIOR)['s']), n_fit_files=len(files), seed=SEED)
    SM.check_spatial(p)
    return p


def fit_mixture(files, device, workers):
    """make_field_mixture.py's fit of W_mix with K = 256."""
    dc, S = moments(files, workers); fitter = FM.MixtureFit(dc, S, load_cube(files[0]).shape[:2], device); del dc, S
    m = fitter.fit(K_MIX, SEED, RESTARTS); FM.check_field_mixture(m)
    if m['em_moved_last']:
        raise RuntimeError(f"the EM had not converged: {m['em_moved_last']} cubes moved in its last step")
    return m


def pool(priors):
    """The spatial prior of the union of the priors' samples, which must be equally large: per bin the mean of the second moments about the pooled mean spectrum. The mean spectrum only
    enters bin 0, one coefficient of size sqrt(H W) per cube, so there the covariance of the mean spectra is added H W times (spatial_mmse.fit_moments)."""
    p = priors[0]
    if any(int(q['n_fit_files']) != int(p['n_fit_files']) or not all(np.array_equal(q[k], p[k]) for k in ('kind', 'bins', 'R', 's')) for q in priors):
        raise ValueError('the priors differ in their number of cubes, patch size, response or s')
    mu, C = (np.mean([q[k] for q in priors], 0) for k in ('mu', 'C_bins')); d = np.stack([q['mu'] - mu for q in priors]); C[0] += p['bins'].size * (d.T @ d) / len(priors)
    out = dict(kind=p['kind'], mu=mu, C_bins=C, bins=p['bins'], R=p['R'], s=p['s'], n_fit_files=len(priors) * int(p['n_fit_files']), seed=int(p['seed']))
    SM.check_spatial(out)
    return out


# ----------------------------------------------------------------------------- files
def write_config(path, world, floor, **extra):
    """The Phase 3 config with only the prior and the floor of the regressor's error map replaced."""
    prior = D6.spatial(world)[1]; base = load_config(CONFIG_PATH)
    write_json(path, dict(base, prior_sha256=file_sha256(prior), prior_path=os.path.basename(prior), prior_kind=SM.KIND, domain=D6.tag(world), s_floor01=floor,
                          base_config_sha=training_sha(base), created=time.strftime('%Y-%m-%dT%H:%M:%S'), git_head=git_head(), **extra))
    check_prior_file(load_config(path), prior)


def write_basis(world, device):
    """The basis on `device`; another device must find the same directions, or no network of this world could be used there."""
    prior = D6.spatial(world)[1]; field = WD.load_field(prior, device, first=True); WD.load_field(prior, 'cpu')
    print(f'wrote {WD.basis_file(prior)} (sha256 {file_sha256(WD.basis_file(prior))}): {len(field.lam)} directions', flush=True)


def make_oral(f, a):
    w = f'O{f}'; cfg, prior = D6.spatial(w); mix = D6.mixture(w); refuse([cfg, prior, WD.basis_file(prior), mix]); t0 = time.time()
    train = train_files(w, a.data_root); p = fit_spatial(train, a.data_root); print(f'{w}: spatial prior of {p["n_fit_files"]} patches, {time.time() - t0:.0f} s', flush=True)
    m = fit_mixture(train, torch.device(a.device), a.workers); n = m['n_cubes']                              # both fits are done before the first file is written
    print(f'{w}: mixture of {len(n)} fields, {n.min()} to {n.max()} cubes each, {len(m["em_J"])} EM steps, start {m["seed_kept"]} kept, {time.time() - t0:.0f} s', flush=True)
    atomic_savez(prior, **p); print(f'wrote {prior} (sha256 {file_sha256(prior)})', flush=True)
    write_config(cfg, w, D6.FLOORS['O']); write_basis(w, a.device)
    atomic_savez(mix, **m, train_list_sha256=np.array(list_sha(train, a.data_root)), git_head=np.array(str(git_head()))); print(f'wrote {mix} (sha256 {file_sha256(mix)})', flush=True)


def make_pooled(f, a):
    w = f'P{f}'; prior = D6.spatial(w)[1]; pilots = {q: D6.pilot_config(f, q) for q in D6.PILOT_FLOORS}; refuse([prior, WD.basis_file(prior), *pilots.values()])
    parts = [D6.spatial(m) for m in D6.members(f)]
    for cfg, p in parts:
        check_prior_file(load_config(cfg), p)
    atomic_savez(prior, **pool([load_prior(p) for _, p in parts]), source_files=np.array([os.path.basename(p) for _, p in parts]), source_sha256=np.array([file_sha256(p) for _, p in parts]))
    print(f'wrote {prior} (sha256 {file_sha256(prior)})', flush=True); write_basis(w, a.device)
    for q, path in pilots.items():
        write_config(path, w, q)


def make_pooled_config(f, a):
    cfg = D6.spatial(f'P{f}')[0]; refuse([cfg]); pilot = os.path.join(D6.ROOT6, 'floor_pilot.json')
    with open(pilot) as g:
        floor = json.load(g)['winner']
    if floor not in D6.PILOT_FLOORS:
        raise ValueError(f'{pilot}: the winner {floor!r} is none of {D6.PILOT_FLOORS}')
    write_config(cfg, f'P{f}', floor, floor_pilot_sha256=file_sha256(pilot))


def part(name, world, cfg, floor, data_root):
    """One set of a joint training: its patches, and the files of the world its cubes are seen in."""
    prior = D6.spatial(world)[1]; basis = WD.basis_file(prior); config = load_config(cfg); lists = D6.lists(name); check_prior_file(config, prior); sha = file_sha256(prior)
    with np.load(basis, allow_pickle=False) as z:
        if str(z['prior_sha256']) != sha:
            raise ValueError(f'{basis} belongs to another prior than {prior}')
    if config['s_floor01'] != floor:
        raise ValueError(f"{cfg}: floor {config['s_floor01']}, expected {floor}")
    train = train_files(name, data_root)
    with np.load(D6.mixture(name), allow_pickle=False) as z:
        if str(z['train_list_sha256']) != list_sha(train, data_root):
            raise ValueError(f'{D6.mixture(name)} was fitted on other patches than the training list of {name}')
    path = lambda p: p and os.path.abspath(p)
    return dict(set=name, world=world, config=path(cfg), prior=path(prior), file_lists=path(lists), symmetry=D6.symmetry(name),
                sha256=dict(config=file_sha256(cfg), prior=sha, basis=file_sha256(basis), file_lists=lists and file_sha256(lists)), n_train=len(train))


def make_joint(f, a):
    P = f'P{f}'; runs = {}                                                                                   # {json: (name, version, [(world, config, floor) per set])}
    if a.version == 'S':
        runs[D6.joint_file('S', f)] = f'jointS_f{f}', 'S', [(m, D6.spatial(m)[0], D6.FLOORS[m[0]]) for m in D6.members(f)]
    elif a.version == 'pilot':
        for q in D6.PILOT_FLOORS:
            runs[D6.joint_file('P', f, q)] = f'jointP_f{f}_floor{q:g}', 'P', [(P, D6.pilot_config(f, q), q)] * 3
    else:
        with open(os.path.join(D6.ROOT6, 'floor_pilot.json')) as g:
            q = json.load(g)['winner']
        runs[D6.joint_file('P', f)] = f'jointP_f{f}', 'P', [(P, D6.spatial(P)[0], q)] * 3
    refuse(runs)
    for path, (name, version, worlds) in runs.items():
        parts = [part(m, *w, a.data_root) for m, w in zip(D6.members(f), worlds)]
        write_json(path, dict(name=name, version=version, fold=f, parts=parts, git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S')))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--what', required=True, choices=('oral', 'pooled', 'pooled_config', 'joint')); ap.add_argument('--fold', type=int, required=True, choices=D6.FOLDS)
    ap.add_argument('--version', choices=('S', 'P', 'pilot'), help='with --what joint'); ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--device', default='cuda:0', help='of the mixture fit and the basis'); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args(argv)
    if (a.what == 'joint') != (a.version is not None):
        ap.error('--version belongs to --what joint, which needs it')
    dict(oral=make_oral, pooled=make_pooled, pooled_config=make_pooled_config, joint=make_joint)[a.what](a.fold, a)


if __name__ == '__main__':
    main()
