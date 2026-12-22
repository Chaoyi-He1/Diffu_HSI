"""W_mix, the mixture of stationary Gaussian fields (data_loader/field_mixture.py): fit it, choose K, score it on the development cubes.

Fit: hard EM on the 9,000 training patches of a dataset, the ones the networks are trained on. K is the one with the largest marginal likelihood per cube of
simulated device-1 readings (mean over 60, 40, 30, 20 dB) of the rho half of the clean monitoring cubes (dev_wiener_diffusion.py); it is fixed before the
other half is scored. That half then gives RMSE / W for every K (W and W_mix clamped to [-1, 1]). No calibration and no test cube is opened. The chosen
mixture of each dataset is written to field_mixture_{flower,drive}.npz and all numbers to one json. Existing files are refused.

    python scripts/sensor/make_field_mixture.py --device cuda:6
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch
from threadpoolctl import threadpool_limits

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader import field_mixture as FM  # noqa: E402
from data_loader.HFD_dataset import HFD_data  # noqa: E402
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.sensor_config import SENSOR_DIR, load_config, load_file_lists  # noqa: E402
from data_loader.sensor_forward import guidance_operator  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import wiener_diffusion as WD  # noqa: E402
from scripts.fit_linear_prior import atomic_savez, load_cube  # noqa: E402
from scripts.paired_stats import cluster_se, source_image  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_oral_domain import t_interval  # noqa: E402
from scripts.sensor.dev_wiener_diffusion import clean_files, split  # noqa: E402

SNRS = (60, 40, 30, 20)
SETTINGS = (*(('device1', q) for q in SNRS), ('device2', 30))
CODE = ('data_loader/field_mixture.py', 'scripts/sensor/make_field_mixture.py', 'data_loader/hfd_sensor_sim.py',
        'model/wiener_diffusion.py', 'scripts/sensor/dev_wiener_diffusion.py')


def training_files(dom, data_root):
    if dom == 'V':
        return load_file_lists(N.LISTS['V'], data_root)[0]['train']
    return list(HFD_data(data_root, train_mode='image', split='train', data_format='image', R_n=1).img_list)


def _moments(path):
    dc, S = FM.cube_moments(load_cube(path))
    return dc, S


def moments(files, workers):
    """(dc [N, L], S [N, nb - 1, L (L + 1) / 2]) of the cubes; one BLAS thread per worker."""
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn'), initializer=threadpool_limits, initargs=(1,)) as ex:
        r = list(ex.map(_moments, files, chunksize=50))
    return np.stack([a for a, _ in r]), np.stack([b for _, b in r])


def readings(dom, files, device, snr, data_root, batch=16):
    """Batches (x, H, b, y, sigma) of the simulated sequential readings of the monitoring cubes, the same noise as in dev_wiener_diffusion.py."""
    cfg, prior = N.spatial(dom)
    ds = HFDSensorSim(data_root, 'test', load_config(cfg), device=device, setting=dict(mode='sequential', snr_db=float(snr)), prior_path=prior)
    ds.img_list = [os.path.normpath(os.path.join(data_root, f)) for f in files]
    H, b = (np.asarray(v) for v in guidance_operator(ds.R, ds.A))
    for i in range(0, len(files), batch):
        B = ds.collate_fn([ds[j] for j in range(i, min(i + batch, len(files)))])
        yield B['x'].double(), H, b, B['y'].double(), float(B['sigma'][0])


def evidence(mixes, dom, files, data_root):
    """{K: [SNR, cube]}: the log marginal likelihood of every device-1 reading."""
    out = {K: [] for K in mixes}
    for q in SNRS:
        got = {K: [] for K in mixes}
        for _, H, b, y, sigma in readings(dom, files, 'device1', q, data_root):
            for K, m in mixes.items():
                got[K].append(m.log_evidence(H, b, y, sigma).cpu().numpy())
        for K in mixes:
            out[K].append(np.concatenate(got[K]))
    return {K: np.stack(v) for K, v in out.items()}


def choose(ev):
    """The K with the largest mean log evidence per cube, every SNR counting the same."""
    return max(ev, key=lambda K: float(ev[K].mean(1).mean()))


def rmse(a, x):
    """[B]: % of the range, the estimate clamped to [-1, 1]."""
    return 50.0 * torch.sqrt(((a.clamp(-1.0, 1.0) - x) ** 2).mean((1, 2, 3)))


def interval(d, files):
    """exp(mean d) of log ratios d [n] with the 95 % interval clustered by source image (HSI-Drive: recording run)."""
    se, G = cluster_se(d, files); e = t_interval(float(np.mean(d)), se, G)
    return dict(ratio=e['ratio'], lo=e['ratio_lo'], hi=e['ratio_hi'], clusters=G, wins=int((np.asarray(d) < 0).sum()), n=len(d))


def score(mixes, field, dom, files, data_root):
    """{K: {setting: row}} with W's own RMSE per setting, and the mean over device 1's SNRs."""
    out, dev = {K: {} for K in mixes}, field.mu.device; logs = {K: [] for K in mixes}
    for device, q in SETTINGS:
        w, e, used = [], {K: [] for K in mixes}, {K: [] for K in mixes}
        for x, H, b, y, sigma in readings(dom, files, device, q, data_root):
            x, y = x.to(dev), y.to(dev); w.append(rmse(WD.wiener(field, WD.FieldMeasurement(H, b, y, sigma)), x))
            for K, m in mixes.items():
                p = m.posterior(H, b, y, sigma); e[K].append(rmse(p.mean(), x)); used[K].append(torch.exp(torch.special.entr(p.w).sum(1)))
        gm = lambda v: float(np.exp(np.mean(np.log(v)))); w = torch.cat(w).cpu().numpy()
        for K in mixes:
            r = torch.cat(e[K]).cpu().numpy(); d = np.log(r / w)
            out[K][f'{device}:{q}'] = dict(interval(d, files), rmse=gm(r), rmse_W=gm(w), components_used=float(torch.cat(used[K]).mean()),
                                           log_ratio=[round(float(v), 5) for v in d])
            logs[K] += [d] if device == 'device1' else []
    for K in mixes:
        out[K]['device1 mean'] = interval(np.mean(logs[K], 0), files)
    return out


def run(dom, a):
    t0 = time.time(); dev = torch.device(a.device); train = training_files(dom, a.data_root)
    if a.limit:
        train = train[:a.limit]
    score_files, rho_files = split(clean_files(dom, a.data_root), a.n_dev, a.n_rho)
    dc, S = moments(train, a.workers); print(f'{dom}: moments of {len(train)} training cubes, {time.time() - t0:.0f} s', flush=True)
    size = load_cube(train[0]).shape[:2]; fitter = FM.MixtureFit(dc, S, size, dev); del dc, S; priors, fits = {}, {}
    for K in a.K:
        t1 = time.time(); p = priors[K] = fitter.fit(K, a.seed, a.restarts); n = p['n_cubes']
        fits[K] = dict(components=len(n), cubes_min=int(n.min()), cubes_median=float(np.median(n)), cubes_max=int(n.max()),
                       em_steps=len(p['em_J']), em_moved_last=int(p['em_moved_last']), seed_kept=int(p['seed_kept']),
                       em_J_per_cube_first=float(p['em_J'][0] / len(train)), em_J_per_cube_restarts=[float(v) / len(train) for v in p['em_J_restarts']],
                       sec=round(time.time() - t1, 1))
        print(f'{dom} K={K}: {fits[K]}', flush=True)
    del fitter; mixes = {K: FM.FieldMixture(p, dev) for K, p in priors.items()}
    ev = evidence(mixes, dom, rho_files, a.data_root); best = choose(ev); likelihood = {}
    for K in a.K:
        gain = (ev[best] - ev[K]).mean(0)                                                # per cube, over the SNRs
        likelihood[K] = dict(mean=float(ev[K].mean(1).mean()), per_snr={str(q): float(v.mean()) for q, v in zip(SNRS, ev[K])}, below_best=float(gain.mean()),
                             below_best_se=None if K == best else cluster_se(gain, rho_files)[0], cubes_better_under_best=int((gain > 0).sum()))
        print(f'{dom} K={K}: log evidence per cube {likelihood[K]["mean"]:.1f}, {likelihood[K]["below_best"]:.1f} below the best', flush=True)
    print(f'{dom}: K = {best} by the marginal likelihood', flush=True)
    with np.load(N.spatial(dom)[1], allow_pickle=False) as z:
        field = WD.WienerField({k: z[k] for k in ('kind', 'mu', 'C_bins', 'bins')}, dev)
    rows = score(mixes, field, dom, score_files, a.data_root)
    for K in a.K:
        print(f'{dom} K={K}{" (chosen)" if K == best else ""}: RMSE / W ' + '  '.join(f'{s} {r["ratio"]:.3f}' for s, r in rows[K].items()), flush=True)
    out = os.path.join(a.out_dir, f'field_mixture_{N.DOMS[dom]}.npz')
    rel = '\n'.join(os.path.relpath(f, a.data_root) for f in train); sha = hashlib.sha256(rel.encode()).hexdigest()
    atomic_savez(out, **priors[best], train_list_sha256=np.array(sha), git_head=np.array(str(git_head())))
    return dict(K_chosen=best, file=os.path.basename(out), sha256=file_sha256(out), W_prior_sha256=file_sha256(N.spatial(dom)[1]), n_train=len(train),
                train_list_sha256=sha, fits=fits, likelihood=likelihood, scores=rows, rho_files=rho_files, rho_clusters=len(set(map(source_image, rho_files))),
                dev_files=score_files, dev_clusters=len(set(map(source_image, score_files))), sec=round(time.time() - t0, 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--doms', nargs='+', default=['F', 'V'], choices=('F', 'V')); ap.add_argument('--K', nargs='+', type=int, default=[1, 32, 128, 256])
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--restarts', type=int, default=3, help='k-means starts; the largest objective is kept')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--n_dev', type=int, default=64); ap.add_argument('--n_rho', type=int, default=96); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--max_gb', type=float, default=16.0, help='hard limit of the GPU memory taken: other jobs share the card')
    ap.add_argument('--out_dir', default=RESULTS_ROOT); ap.add_argument('--diag', default=os.path.join(SENSOR_DIR, 'diag__p5_field_mixture.json'))
    ap.add_argument('--limit', type=int, default=0, help='debug: the first N training cubes; write to another --out_dir and --diag')
    a = ap.parse_args(argv)
    for p in [a.diag] + [os.path.join(a.out_dir, f'field_mixture_{N.DOMS[d]}.npz') for d in a.doms]:
        if os.path.exists(p):
            raise FileExistsError(f'{p} exists; the mixture is made once')
    if a.device.startswith('cuda'):
        d = torch.device(a.device); torch.cuda.set_per_process_memory_fraction(a.max_gb * 1e9 / torch.cuda.get_device_properties(d).total_memory, d)
    out = dict(what='W_mix: K stationary Gaussian fields, hard EM on the training patches; K by the marginal likelihood of device-1 readings of '
                    'the rho half of the clean monitoring cubes; '
                    'RMSE / W on the development half, both clamped to [-1, 1]. ratio: geometric mean over cubes, 95 % interval '
                    'clustered by source image. K = 1 is W refitted on all the training patches.',
               seed=a.seed, restarts=a.restarts, split_seed=0, K_grid=a.K, shrink=FM.SHRINK, shrink0=FM.SHRINK0, floor=FM.FLOOR,
               git_head=git_head(), git_head_note='files changed since that commit are identified by code_sha256',
               code_sha256={c: file_sha256(os.path.join(REPO, c)) for c in CODE}, created=time.strftime('%Y-%m-%dT%H:%M:%S'), datasets={})
    for dom in a.doms:
        out['datasets'][N.DOMS[dom]] = run(dom, a)
    if a.device.startswith('cuda'):
        out['gpu_peak_gb'] = round(torch.cuda.max_memory_reserved(torch.device(a.device)) / 1e9, 2)
    with open(a.diag, 'x') as f:
        json.dump(out, f, indent=1)
    print(f'wrote {a.diag}', flush=True)


if __name__ == '__main__':
    main()
