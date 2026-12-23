"""Section 4 of the Wiener-centred diffusion spec (2026-12-22, rulings 4-10): one record per dataset, cube set, sensor setting and method group.

    python scripts/sensor/eval_wiener_diffusion.py --dom F --freeze                                                  # first: the networks, once
    python scripts/sensor/eval_wiener_diffusion.py --dom F --cubes fresh old --settings primary --device cuda:2      # the test cubes, once
    python scripts/sensor/eval_wiener_diffusion.py --dom F --settings device1_60 dead_50 --groups classical B_W_s42 --limit 16 --out_dir <dir>

Cube sets: fresh (make_fresh_test_cubes.load_fresh), old (the 50 cubes of the earlier records), clean (monitoring cubes, for tests and timing: never
written next to the others, and the only set that takes other options than the spec's). A record sensor/eval/p5_<cubes>_<dataset>_<setting>_<group>.json
is never overwritten; --missing leaves out the ones that exist. A run claims its records with a .lock file next to each of them.

Test cubes need an open gate, the manifest of --freeze, which every loaded file must agree with, and committed code. A run loads its networks and
measures all error scales before it scores the first cube.

Groups: classical (W, W_mix); D_W_s42, D_WA_s42, D_WR_s42 ..., one regressor run without and with the additions B_W has ('+cm': the average over the
dataset's turns, its cube-mean part and factors for its correction to W), each at the epoch chosen for it; B_W_s42 ..., one diffusion prior with the
cube-mean part of its seed. Run a setting with all groups and both cube sets at once: the zero-network draws of the point estimate are the same for
every B_W run, and the error energies on the monitoring cubes the same for both sets.

Every estimate, draw and Gaussian is clamped to [-1, 1]; all scores are in % of the range. Metrics per cube:
  rmse_pct, energy         dev_wiener_diffusion.energies
  crps, cov90              the method's own distribution. W: its posterior; W_mix and B_W: K draws (fair CRPS)
  crps_moved               B_W's draws moved to its point estimate (M5)
  crps_field, cov90_field  a Gaussian around the method's estimate with covariance c_b P_b in frequency bin b. P_b: the posterior covariance of W's field
                           in this setting; c_b: the method's error energy over P_b's, on the cubes that measure rho read in this setting (SCALED only)
  crps_8x8, crps_field_8x8, ...   the same for the means of blocks (M6)

With missing entries (pixel patterns, snapshot) the sampler is still model.wiener_diffusion.sample, but MaskedSolver solves its linear systems.
"""
import argparse
import contextlib
import functools
import glob
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.field_mixture import FieldMixture, as_mixture, check_field_mixture, load_field_mixture  # noqa: E402
from data_loader.hfd_sensor_sim import HFDSensorSim  # noqa: E402
from data_loader.scenarios import has_pixels, scenario_sha  # noqa: E402
from data_loader.sensor_config import check_prior_file, load_config, load_file_lists, training_sha  # noqa: E402
from data_loader.sensor_forward import guidance_operator  # noqa: E402
from data_loader.warmstart_paths import DATA_ROOT, RESULTS_ROOT, file_sha256, git_head  # noqa: E402
from model import u2net_hyperspectral, wiener_diffusion as WD  # noqa: E402,F401      (the first: build_residual_model's own import, for code_sha256)
from model.cube_mean import CubeMean  # noqa: E402
from model.cube_mean_regressor import CubeMeanRegressor  # noqa: E402
from model.diffusion_trainer import DiffusionTrainer  # noqa: E402
from model.residual_wrapper import W_MODES, build_residual_model, compose, regress_forward  # noqa: E402
from scripts.eval_warmstart import load_subset  # noqa: E402
from scripts.sensor import dev_wiener_diffusion as DEV  # noqa: E402
from scripts.sensor import pilot_wiener_diffusion as P  # noqa: E402
from scripts.sensor import sd_eval as SE  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS  # noqa: E402
from scripts.sensor.make_fresh_test_cubes import FRESH, load_fresh  # noqa: E402
from scripts.sensor.p5_networks import RECIPE, frozen_networks, manifest_path, refuse_if_frozen  # noqa: E402
from scripts.sensor.scenarios_3b import SCENARIOS  # noqa: E402
from scripts.sensor.select_epoch_clean import part_means, run_dir, selected  # noqa: E402
from scripts.sensor.train_cube_mean import mean_file  # noqa: E402
from scripts.sensor.train_cube_mean_regressor import regressor_file  # noqa: E402
from scripts.uq.metrics import Z  # noqa: E402

K, STEPS, K_RHO, BLOCKS = P.K, P.STEPS, 8, (8, 16)
SEEDS = dict.fromkeys('FV', (42, 43, 44, 45, 46))          # the runs of every method of a dataset (ruling 13)
CUBES, TEST_CUBES = ('fresh', 'old', 'clean'), ('fresh', 'old')
MAIN = tuple(f'{d}_{q}' for d, q in SETTINGS)
SNAPSHOT = tuple(f'{d}_snapshot_{q}' for d, q in N.SNAPSHOTS)
PRIMARY = dict(F=MAIN + N.CLOSED, V=MAIN)
SECONDARY = dict(F=N.PIXELS + SNAPSHOT, V=())                                             # W and B_W only
SCALED = MAIN                                    # the settings of M5 and M6: B_W's error energy costs K_RHO draws of every rho cube
KINDS = dict(F=('D_W', 'D_WA', 'D_WR'), V=('D_W', 'D_WA'))
# (augment_cubes, random_sensor, sequential_only) in the checkpoint's meta; the third: ruling 15
OPTIONS = dict(D_W=(False, False, False), D_WA=(True, False, True), D_WR=(True, True, False))
RUNS = dict(D_W='regress_fam_l1_{}_spatial_s{}_b64', D_WA='regress_fam_l1_{}_spatial_augseq_s{}_b64', D_WR='regress_fam_l1_{}_spatial_rand_s{}_b64')
FLAGS = ('augment_cubes', 'random_sensor', 'sequential_only')
NOT_AVERAGED = (('D_W', 'V'),)                   # trained without turns: the average helps it on flowers and hurts it here (development cubes, ruling 11)
CHUNK, BATCH = 16, 64                            # cubes per pass (K draws of each are held on the GPU), draws per network call
FACTOR_SNRS, WORKERS = np.linspace(60.0, 20.0, 8), 8                                      # where the regressors' factors are fitted (dB); data loaders


# ----------------------------------------------------------------------------- names
def groups_of(dom, setting):
    """The method groups that a complete section 4 holds for a setting."""
    d = [f'{k}_s{s}' for k in KINDS[dom] for s in SEEDS[dom]] if setting in PRIMARY[dom] else []
    return ['classical'] + d + [f'B_W_s{s}' for s in SEEDS[dom]]


def parse_group(group):
    """'D_WA_s43' -> ('D_WA', 43)"""
    kind, _, seed = group.rpartition('_s')
    if kind not in ('B_W',) + tuple(RUNS) or not seed.isdigit():
        raise ValueError(f'unknown method group {group!r}')
    return kind, int(seed)


def run_name(dom, kind, seed):
    """B_W: the design the pilot was fixed on, with another seed."""
    return P.B_W[dom].replace('_s42_', f'_s{seed}_') if kind == 'B_W' else RUNS[kind].format(N.DOMS[dom], seed)


def record_name(cubes, dom, setting, group):
    return f'p5_{cubes}_{dom}_{setting}_{group}'


def cube_mean_file(dom, kind, seed):
    return mean_file(dom, seed) if kind == 'B_W' else regressor_file(dom, 'random' if kind == 'D_WR' else 'device1', seed)


def list_sha(files):
    return hashlib.sha256(''.join(f + '\n' for f in files).encode()).hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.float64)).tobytes()).hexdigest()


# ----------------------------------------------------------------------------- scores
def _ndtr2(u):
    """The integral of Phi^2 from -infinity to u."""
    p = torch.special.ndtr(u)
    return u * p ** 2 + 2.0 * p * torch.exp(-0.5 * u ** 2) / math.sqrt(2.0 * math.pi) - torch.special.ndtr(math.sqrt(2.0) * u) / math.sqrt(math.pi)


def crps_gaussian(m, sd, x):
    """CRPS of clamp(N(m, sd^2), -1, 1) at x in [-1, 1], elementwise: the integral of (F - 1{z >= x})^2 over [-1, 1]. The draws are clamped too; a
    Gaussian that was not would pay for mass where no cube can be."""
    m, x = m.double(), x.double(); s = sd.double().clamp(min=1e-12).expand_as(x); u = (x - m) / s
    return s * (_ndtr2(u) - _ndtr2((-1.0 - m) / s) + _ndtr2(-u) - _ndtr2((m - 1.0) / s))


def crps_draws(d, x, centre=None):
    """The fair CRPS (uq.metrics.crps_samples) of the K draws d [K, ...], clamped to [-1, 1]. centre: the draws are first moved so that their mean is
    centre. Their own mean is then taken out of each of them, which leaves them sqrt(1 - 1 / K) too narrow around the centre (1.6 % of the CRPS at
    K = 32, in the draws' favour), so the distance to x is taken with the deviations scaled back; the distance between two draws needs no correction."""
    k = len(d); x = x.double(); d = d.double(); near = d
    if centre is not None:
        v = d - d.mean(0); d, near = centre + v, centre + v * math.sqrt(k / (k - 1.0))
    s = torch.sort(d.clamp(-1, 1), 0).values; w = 2.0 * torch.arange(k, device=d.device, dtype=torch.float64) - k + 1.0
    return (near.clamp(-1, 1) - x).abs().mean(0) - torch.tensordot(w, s, 1) / (k * (k - 1.0))


def covered_draws(d, x, level=0.9):
    """uq.metrics.coverage_samples, elementwise: x between the Weibull quantiles of the K clamped draws."""
    s = torch.sort(d.double().clamp(-1, 1), 0).values; k = len(s); out = []
    for q in ((1.0 - level) / 2.0, (1.0 + level) / 2.0):
        p = min(max(q * (k + 1.0) - 1.0, 0.0), k - 1.0); i = min(int(p), k - 2)
        out.append(s[i] + (p - i) * (s[i + 1] - s[i]))
    x = x.double().clamp(-1, 1)
    return ((x >= out[0]) & (x <= out[1])).double()


def covered_gaussian(m, sd, x):
    m, x, h = m.double(), x.double().clamp(-1, 1), Z[0.9] * sd.double()
    return ((x >= (m - h).clamp(-1, 1)) & (x <= (m + h).clamp(-1, 1))).double()


def pool(a, n):
    """Means of the n x n blocks of the last two axes."""
    return a.unflatten(-2, (a.shape[-2] // n, n)).unflatten(-1, (a.shape[-1] // n, n)).mean((-3, -1))


def blocks_of(field):
    return [n for n in BLOCKS if field.H % n == 0 and n < field.H]


def per_cube(a, scale=1.0):
    return (scale * a.double().mean((1, 2, 3))).cpu().numpy()


def rmse_pct(est, x):
    return (50.0 * torch.sqrt(((est.double() - x.double()) ** 2).mean((1, 2, 3)))).cpu().numpy()


def point_scores(field, U, est, x):
    e = est.double() - x.double()
    return dict(rmse_pct=rmse_pct(est, x), energy=DEV.energies(field, U, e, e), **{f'rmse_{n}x{n}': rmse_pct(pool(est.double(), n), pool(x.double(), n)) for n in blocks_of(field)})


def gaussian_scores(err, est, x, scale=None, tag=''):
    """crps<tag> and cov90<tag> of the Gaussian field around est, and the CRPS of its block means."""
    out = {f'crps{tag}': per_cube(crps_gaussian(est, err.sd(scale), x), 50.0), f'cov90{tag}': per_cube(covered_gaussian(est, err.sd(scale), x))}
    out.update({f'crps{tag}_{n}x{n}': per_cube(crps_gaussian(pool(est, n), err.sd(scale, n), pool(x, n)), 50.0) for n in blocks_of(err.field)})
    return out


def draw_scores(field, d, x, est=None):
    """crps, cov90 and, with est, crps_moved of the draws d [K, B, C, H, W]; one cube at a time, the K draws of a cube are 32 MB in float32."""
    out = {}
    for i in range(len(x)):
        a, t = d[:, i:i + 1], x[i:i + 1]; r = dict(crps=per_cube(crps_draws(a, t), 50.0), cov90=per_cube(covered_draws(a, t)))
        if est is not None:
            r['crps_moved'] = per_cube(crps_draws(a, t, est[i:i + 1].double()), 50.0)
        r.update({f'crps_{n}x{n}': per_cube(crps_draws(pool(a.double().clamp(-1, 1), n), pool(t.double(), n)), 50.0) for n in blocks_of(field)})
        for q, v in r.items():
            out.setdefault(q, []).append(v)
    return {q: np.concatenate(v) for q, v in out.items()}


class ErrorField:
    """Stationary Gaussian error fields of one sequential setting: covariance c_b P_b in frequency bin b, P_b the posterior covariance of W's field, so
    c = 1 is W's posterior."""

    def __init__(self, field, H, sigma):
        f = field; H = torch.as_tensor(np.asarray(H)).to(f.mu); S = (f.V * f.w[:, None]) @ f.V.transpose(1, 2); PHt = S @ H.T
        G = torch.linalg.solve(H @ PHt + float(sigma) ** 2 * torch.eye(len(H)).to(H), PHt.transpose(1, 2))
        self.field, self.var = f, (torch.diagonal(S, dim1=1, dim2=2) - torch.einsum('nco,noc->nc', PHt, G)).clamp(min=0.0)       # [nb, C]: diag P_b
        self.energy = f.count * self.var.sum(1)                                           # [nb]: expected error energy per cube
        self.bins = torch.nn.functional.one_hot(f.idx, f.nb).to(f.mu).T.reshape(f.nb, f.H, f.W)

    def sd(self, scale=None, n=1):
        """[C, H / n, W / n]: SD of a pixel (n = 1: SpatialPosterior's phi2) or of the mean of an n x n block. Its variance is the sum over the bins of
        the squared DCT coefficients of the block's indicator (over its size) times the bin's covariance."""
        f = self.field; h, w = (D.unflatten(1, (D.shape[1] // n, n)).mean(2) ** 2 for D in (f.Dh, f.Dw))
        v = self.var if scale is None else self.var * torch.as_tensor(np.asarray(scale)).to(self.var)[:, None]
        return torch.sqrt(torch.einsum('bij,iu,jv,bc->cuv', self.bins, h, w, v))


# ----------------------------------------------------------------------------- readings with missing entries
class MaskedSolver:
    """model.wiener_diffusion.condition for a batch that shares one mask: a pixel pattern (all states of a pixel or none) or one state per pixel.

    Plain conjugate gradients need up to 5000 iterations per step at 60 dB (the condition number is the readings' variance over sigma^2). Here the
    covariance of the N readings (pixel p, state u)
        K[(p, u), (q, v)] = sum_b Q_b[u, v] sum_{k in b} phi_k(p) phi_k(q),    Q_b = R^T H P_b H^T R,
    is built from one table per pair of states (phi_k(p) phi_k(q) is a sum of cosines of p - q and p + q + 1) and factorised, up to DIRECT readings.
    For a pixel pattern the states are first rotated (R) to the principal states of their prior covariance, and those below DROP sigma^2, which carry
    nothing, are left out. Beyond DIRECT: conjugate gradients on the same system, preconditioned by the exact inverse of each principal state's own
    block: about 20 iterations. (No start from the previous step's solution: every step draws its noise anew.)"""

    DIRECT, DROP, TOL = 8000, 1e-10, 1e-7

    def __init__(self, field, meas):
        f = field; d = dict(device=f.mu.device, dtype=torch.float64)

        def cosines(n):                          # phi_i(p) phi_i(q) = a_i (cos(pi i (p - q) / n) + cos(pi i (p + q + 1) / n))
            a = torch.full((n,), 1.0 / n, **d); a[0] = 0.5 / n
            return a, torch.cos(math.pi / n * torch.arange(n, **d)[:, None] * torch.arange(2 * n, **d)[None])
        (ah, ch), (aw, cw) = cosines(f.H), cosines(f.W)
        bins = torch.nn.functional.one_hot(f.idx, f.nb).double().T.reshape(f.nb, f.H, f.W) * ah[:, None] * aw[None]
        self.table = torch.einsum('bij,ix,jy->bxy', bins, ch, cw)                         # [nb, 2H, 2W]
        self.HV = torch.einsum('oc,ncj->noj', meas.H, f.V); self.iterations, self.mask = [], None
        w, R = torch.linalg.eigh(torch.einsum('n,noj,nj,npj->op', f.count / f.count.sum(), self.HV, f.w, self.HV))
        self.principal = R[:, w > self.DROP * meas.sigma2].flip(1)

    def set_mask(self, mask):
        """The readings (state st, pixel px) of a mask [O, H, W], in the order of the states; on: the places of each state's readings."""
        self.mask, self.whole = mask, bool((mask == mask[:1]).all())
        if self.whole:
            self.R = self.principal; n = self.R.shape[1]; self.on_px = torch.nonzero(mask[0].reshape(-1))[:, 0]
            count = [len(self.on_px)] * n; self.px = self.on_px.repeat(n)
            self.st = torch.arange(n, device=mask.device).repeat_interleave(len(self.on_px))
        else:
            self.R = torch.eye(len(mask)).to(self.principal); self.st, self.px = torch.nonzero(mask.flatten(1), as_tuple=True)
            count = torch.bincount(self.st, minlength=len(mask)).tolist()
        self.on = torch.arange(len(self.px), device=mask.device).split(count)

    def rows(self, T, px, st, qx):
        """[len(px), len(qx)]: K between the pixels px of one state and the readings (st, qx); T [r, 2H, 2W]: that state's table with every state."""
        W = self.table.shape[2] // 2; h, w, i, j = px[:, None] // W, px[:, None] % W, qx // W, qx % W
        return sum(T[st[None], a, b] for a in ((h - i).abs(), h + i + 1) for b in ((w - j).abs(), w + j + 1))

    def __call__(self, field, meas, x0, g, noise=None, **_):
        f, s2, mask = field, meas.sigma2, meas.mask; new = self.mask is None or self.mask.shape != mask.shape[1:]
        known = torch.tensor(False).to(mask.device) if new else (mask[0] == self.mask).all()
        same = torch.stack([(mask == mask[:1]).all(), (g == g[:1]).all(), known]).tolist()                       # one flag transfer for all three
        if not (same[0] and same[1]):
            raise ValueError('the cubes of a batch must share their mask and their prior covariance')
        if not same[2]:
            self.set_mask(mask[0])
        r = meas.resid(x0) if noise is None else meas.resid(x0) + meas.m(noise) * s2 ** 0.5
        F = torch.einsum('or,noj->nrj', self.R, self.HV); Q = torch.einsum('nij,nj,nkj->nik', F, g[0], F)
        y = torch.einsum('or,bohw->brhw', self.R, r).flatten(2); a = torch.zeros_like(y)
        table = lambda u: torch.einsum('nj,nxy->jxy', Q[:, u], self.table)
        if len(self.px) <= self.DIRECT:
            C = y.new_empty(len(self.px), len(self.px))
            for u, i in enumerate(self.on):
                C[i] = self.rows(table(u), self.px[i], self.st, self.px)
            C.diagonal().add_(s2); a[:, self.st, self.px] = torch.cholesky_solve(y[:, self.st, self.px].T, torch.linalg.cholesky(C)).T
        elif self.whole:
            a[:, :, self.on_px] = self.pcg(f, Q, y[:, :, self.on_px], s2, table)
        else:
            raise ValueError(f'{len(self.px)} readings of a mosaic: only pixel patterns may exceed {self.DIRECT}')
        back = torch.einsum('ncj,nj,nrj->ncr', f.V, g[0], F)[f.idx]
        return x0 + f.idct(torch.einsum('kcr,brk->bck', back, f.dct(a.unflatten(2, (f.H, f.W)))))

    def pcg(self, f, Q, y, s2, table):
        px, zero, eye, Qk = self.on_px, torch.zeros_like(self.on_px), torch.eye(len(self.on_px), device=y.device, dtype=y.dtype), Q[f.idx]
        # the blocks of the others are sigma^2 to 5 %
        strong = torch.nonzero(torch.diagonal(Q, dim1=1, dim2=2).amax(0) > 0.05 * s2)[:, 0].tolist()
        if strong:
            L = torch.linalg.cholesky(torch.stack([self.rows(table(u)[u:u + 1], px, zero, px) + s2 * eye for u in strong]))
            inv = torch.linalg.solve_triangular(L, eye.expand_as(L), upper=False); inv = inv.transpose(1, 2) @ inv

        def pre(v):
            z = v / s2
            if strong:
                z[:, strong] = (inv @ v[:, strong].permute(1, 2, 0)).permute(2, 0, 1)
            return z

        def op(v):
            full = v.new_zeros(*v.shape[:2], f.H * f.W); full[:, :, px] = v
            return f.idct(torch.einsum('kij,bjk->bik', Qk, f.dct(full.unflatten(2, (f.H, f.W))))).flatten(2)[:, :, px] + s2 * v
        dot = lambda p, q: (p * q).sum((1, 2), keepdim=True)
        a, r = torch.zeros_like(y), y; z = p = pre(r); rz, stop = dot(r, z), self.TOL ** 2 * dot(r, r)
        for it in range(2000):
            if it % 3 == 0 and bool((dot(r, r) <= stop).all()):                          # reading the flag back costs as much as an iteration
                self.iterations.append(it)
                return a
            q = op(p); t = rz / dot(p, q).clamp(min=1e-300); a = a + t * p; r = r - t * q
            z = pre(r); new = dot(r, z); p = z + new / rz.clamp(min=1e-300) * p; rz = new
        raise RuntimeError('the preconditioned conjugate gradients did not converge')


@contextlib.contextmanager
def solver(field, meas):
    """Inside, model.wiener_diffusion conditions on a reading with missing entries through MaskedSolver. Swapping that one function leaves every other
    line of the sampler, the seeds and the order of the noise as they were reviewed."""
    if meas.mask is None:
        yield; return
    old, WD.condition = WD.condition, MaskedSolver(field, meas)
    try:
        yield
    finally:
        WD.condition = old


def same_mask(meas):
    return meas.mask is None or bool((meas.mask == meas.mask[:1]).all())


@torch.no_grad()
def wiener(field, meas):
    """W, not clamped."""
    with solver(field, meas):
        return WD.wiener(field, meas) if same_mask(meas) else torch.cat([WD.wiener(field, meas.take([i])) for i in range(len(meas.y))])


@torch.no_grad()
def draws(net, trainer, meas, n_draws, steps, rho, cubes, batch=None):
    """[K, B, C, H, W] float32, not clamped: the draws of model.wiener_diffusion.posterior (draw k of cube c has the seed draw_seed(k, c)). Cubes with
    masks of their own go one by one."""
    # a solve with missing entries costs the same for 64 and 256 draws
    batch = batch or (BATCH if meas.mask is None else 4 * BATCH)
    n, f = len(meas.y), trainer.field; out = torch.empty((n_draws, n, f.C, f.H, f.W), device=meas.y.device)
    jobs = [(k, i) for k in range(n_draws) for i in range(n)]
    parts = [jobs[a:a + batch] for a in range(0, len(jobs), batch)] if same_mask(meas) else \
        [[(k, i) for k in range(a, min(a + batch, n_draws))] for i in range(n) for a in range(0, n_draws, batch)]
    with solver(f, meas):
        for job in parts:
            k, i = (torch.tensor(q, device=out.device) for q in zip(*job))
            out[k, i] = WD.sample(net, trainer, meas.take(i), [WD.draw_seed(q, cubes[c]) for q, c in job], steps, rho, None).float()
    return out


# ----------------------------------------------------------------------------- datasets, settings, readings
class World:
    """What the settings of one dataset share."""

    def __init__(self, dom, device, data_root=DATA_ROOT, spatial=None, mixture=None):
        self.dom, self.device, self.data_root = dom, torch.device(device), data_root
        self.cfg_path, self.prior_path = spatial or N.spatial(dom); self.cfg = load_config(self.cfg_path); check_prior_file(self.cfg, self.prior_path)
        self.field = WD.load_field(self.prior_path, self.device)
        self.prior_sha = file_sha256(self.prior_path); ab = DiffusionTrainer(device=self.device, n_timesteps=1000).alpha_bars
        self.trainers = {m: T(self.field, self.device, ab, symmetry=N.SYMMETRY[dom]) for m, T in WD.W_TRAINERS.items()}; self.U = self.trainers['uncond_w3'].U
        self.mixture_path = mixture or os.path.join(RESULTS_ROOT, f'field_mixture_{N.DOMS[dom]}.npz')

    def clock(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()


class Setting:
    """One sensor setting: its response, noise level and the readings of any list of cubes (HFDSensorSim's: the noise is keyed by the cube's file)."""

    def __init__(self, world, name):
        self.world, self.name, scen, s = world, name, None, SCENARIOS.get(name)
        if s is not None:
            device, mode, snr, scen = s['sensor_device'], 'sequential', s['snr_db'], s['scenario']
        elif name in MAIN + SNAPSHOT:
            device, snr = name.split('_')[0], float(name.split('_')[-1]); mode = 'snapshot' if '_snapshot_' in name else 'sequential'
        else:
            raise ValueError(f'unknown setting {name!r}')
        if scen is not None and scen['noise']['kind'] != 'gaussian':
            raise ValueError(f'{name}: only white Gaussian noise is evaluated here')
        self.ds = HFDSensorSim(world.data_root, 'test', world.cfg, device=device, setting=dict(mode=mode, snr_db=float(snr)),
                               prior_path=world.prior_path,
                               scenario=scen)
        self.pixels = scen is not None and has_pixels(scen); self.closed = mode == 'sequential' and not self.pixels
        if self.pixels:                          # its W is a slow numpy solve per cube and is not read here
            self.ds.post.pixels = lambda y, measured, sigma: np.zeros((*y.shape[:2], world.field.C), np.float32)
        self.H, self.b = (np.asarray(a) for a in guidance_operator(self.ds.R, self.ds.A)); self.sigma = self.err = None
        self.info = dict(name=name, sensor_device=device, mode=mode, snr_db=float(snr), scenario=scen, R_sha256=self.ds.R_sha256,
                         scenario_sha=None if scen is None else scenario_sha(scen), seed_scheme=self.ds.checkpoint_extra()['seed_scheme'])

    def batches(self, files, size=CHUNK):
        w, ds = self.world, self.ds; ds.img_list = list(files); dev = w.device
        for a in range(0, len(files), size):
            j = list(range(a, min(a + size, len(files)))); B = ds.collate_fn([ds[i] for i in j])
            s = {float(v) for v in B['sigma']} | ({self.sigma} if self.sigma else set())
            if len(s) != 1:
                raise ValueError(f'{self.name}: more than one noise level')
            self.sigma = s.pop()
            m = WD.FieldMeasurement(self.H, self.b, B['y'].double().to(dev), self.sigma, None if self.closed else B['mask'].to(dev))
            if self.closed and self.err is None:
                self.err = ErrorField(w.field, self.H, self.sigma)
            yield Batch(w, m, j, B['x'].double().to(dev), B['x0_hat'].float().to(dev), B['s_post'].float().to(dev), B['s_raw'].double().to(dev))


class Batch(SimpleNamespace):
    """The readings of some cubes, their W, and the zero-network draws, which every B_W run shares."""

    def __init__(self, world, meas, j, x, x0, s_post, s_raw):
        super().__init__(world=world, meas=meas, j=j, x=x, x0=x0, s_post=s_post, s_raw=s_raw, _zero={}, _W=None)

    @property
    def W(self):
        if self._W is None:
            t = self.world.clock(); w = wiener(self.world.field, self.meas); self._W = w, self.world.clock() - t
        return self._W

    def zero(self, trainer, n_draws, steps):
        """(the zero-network draws, seconds)."""
        if (n_draws, steps) not in self._zero:
            t = self.world.clock(); d = draws(WD.zero_net, trainer, self.meas, n_draws, steps, None, self.j)
            self._zero[n_draws, steps] = d, self.world.clock() - t
        return self._zero[n_draws, steps]


# ----------------------------------------------------------------------------- the files of a method group
def checkpoint(world, run, epoch, want):
    """(checkpoint, provenance); its meta must agree with `want`."""
    path = os.path.join(run_dir(run), f'checkpoint_epoch_{epoch}.pth')
    ck = torch.load(path, map_location='cpu', weights_only=False, mmap=True); meta = ck['meta']      # mmap: two thirds of a file is the optimizer
    have = dict(meta, seed=meta['args']['seed'], symmetry=meta.get('symmetry', 'square'), **{k: bool(meta.get(k)) for k in FLAGS})
    bad = [f'{k}: {have.get(k)!r}, required {v!r}' for k, v in dict(want, prior_sha256=world.prior_sha).items() if have.get(k) != v]
    if bad:
        raise ValueError(f'{run} does not fit this evaluation: ' + '; '.join(bad))
    return ck, dict(run=run, path=os.path.relpath(path, RESULTS_ROOT), epoch=int(epoch), sha256=file_sha256(path), mode=meta['mode'],
                    git_head=meta.get('git_head'), options=dict({k: meta.get(k) for k in FLAGS}, symmetry=have['symmetry']))


def small_networks(world, kind, seed):
    """(cube-mean part, provenance) of a file that was made for this method, dataset and seed by the one recipe."""
    dom, cls = world.dom, CubeMean if kind == 'B_W' else CubeMeanRegressor; path = cube_mean_file(dom, kind, seed)
    file = torch.load(path, map_location='cpu', weights_only=False); st = dict(file, nets=len(file['nets']))
    want = dict(RECIPE, dom=dom, seed=seed, symmetry=N.SYMMETRY[dom], prior_sha256=world.prior_sha)
    if kind != 'B_W':
        want.update(sensors='random' if kind == 'D_WR' else 'device1', sensor_config_sha=training_sha(world.cfg))
    bad = [f'{k}: {st.get(k)!r}, required {v!r}' for k, v in want.items() if st.get(k) != v]
    if bad:
        raise ValueError(f'{os.path.basename(path)} does not fit {kind} seed {seed} on {dom}: ' + '; '.join(bad))
    prov = dict(path=os.path.relpath(path, RESULTS_ROOT), sha256=file_sha256(path), options={k: v for k, v in want.items() if k != 'prior_sha256'},
                monitoring_loss=st['monitoring_loss'], git_head=st.get('git_head'))
    return cls.load(world.field, file), prov


def group_files(world, group, epoch=None):
    """{role: (content, provenance)} of every file that a group loads, each checked against the group. Roles: mixture; or checkpoint, cube_mean and, for a
    regressor, checkpoint_cm: the network that gets the additions, chosen with this very cube-mean file."""
    if group == 'classical':
        path = world.mixture_path; mix = as_mixture(load_field_mixture(path)); check_field_mixture(mix)
        return dict(mixture=(mix, dict(path=os.path.relpath(path, RESULTS_ROOT), sha256=file_sha256(path))))
    kind, seed = parse_group(group); run = run_name(world.dom, kind, seed); part = small_networks(world, kind, seed)
    sym, at = N.SYMMETRY[world.dom], lambda part=None: selected(run, part) if epoch is None else epoch
    if kind == 'B_W':
        ck = checkpoint(world, run, at(), dict(seed=seed, symmetry=sym))
        if ck[1]['mode'] not in W_MODES:
            raise ValueError(f"{run}: mode {ck[1]['mode']!r}")
        return dict(checkpoint=ck, cube_mean=part)
    aug, rand, seq = OPTIONS[kind]; e, e_cm = at(), at(part[1]['sha256'])
    want = dict(mode='regress_fam', seed=seed, augment_cubes=aug, symmetry=sym if aug else 'square', random_sensor=rand, sequential_only=seq,
                sensor_device='device1',
                sensor_config_sha=training_sha(world.cfg))
    ck = checkpoint(world, run, e, want)
    return dict(checkpoint=ck, checkpoint_cm=ck if e_cm == e else checkpoint(world, run, e_cm, want), cube_mean=part)


def fixed(world):
    """What the manifest and the records state besides the files of the groups."""
    return dict(spatial_prior_sha256=world.prior_sha, basis_sha256=file_sha256(WD.basis_file(world.prior_path)), sensor_config_sha=training_sha(world.cfg))


def freeze(dom, data_root=DATA_ROOT):
    """Write the manifest: the files of every group of the dataset. No cube is read."""
    refuse_if_frozen(dom); check_gate(dom); world = World(dom, 'cpu', data_root)
    groups = {g: {role: prov for role, (_, prov) in group_files(world, g).items()} for g in groups_of(dom, MAIN[0])}
    SE.write_record(manifest_path(dom), dict(dom=dom, seeds=SEEDS[dom], **fixed(world), groups=groups, git_head=git_head(),
                                             created=time.strftime('%Y-%m-%dT%H:%M:%S')))
    print(f'{manifest_path(dom)}: {len(groups)} groups')


def check_frozen(manifest, group, prov):
    """The files just read (their provenance) must be the ones of the manifest."""
    have, want = ({r: [f.get(k) for k in ('path', 'epoch', 'sha256')] for r, f in q.items()} for q in (prov, manifest['groups'].get(group, {})))
    bad = [f'{r}: {have.get(r)}, frozen {want.get(r)}' for r in sorted({*have, *want}) if have.get(r) != want.get(r)]
    if bad:
        raise ValueError(f'{group} is not what was frozen: ' + '; '.join(bad))


# ----------------------------------------------------------------------------- method groups
def build(world, ck):
    """The checkpoint's network in float32 on the device."""
    net = build_residual_model(ck['meta']['mode'], int(ck['meta']['base_channels'])); net.load_state_dict(ck['model_state_dict'], strict=True)
    return net.float().to(world.device).eval()


class Classical:
    calls = dict(W=0, W_mix=0)

    def __init__(self, world, mixture, n_draws=K):
        self.world, self.K, self.mixture, self.mix = world, n_draws, mixture, None

    def score(self, st, b, scale):
        f, U = self.world.field, self.world.U; raw, sec = b.W; W = raw.clamp(-1, 1); out = dict(W=point_scores(f, U, W, b.x)); took = dict(W=sec)
        if not st.closed:
            if not st.pixels:                    # with a pixel pattern only the mean of W exists
                out['W'].update(crps=per_cube(crps_gaussian(W, b.s_raw, b.x), 50.0), cov90=per_cube(covered_gaussian(W, b.s_raw, b.x)))
            return out, took
        out['W'].update(gaussian_scores(st.err, W, b.x))
        self.mix = self.mix or FieldMixture(self.mixture, self.world.device)
        y = b.meas.y + torch.as_tensor(st.b).to(b.meas.y)[None, :, None, None]           # FieldMeasurement holds the reading without its constant
        t = self.world.clock(); post = self.mix.posterior(st.H, st.b, y, st.sigma); est = post.mean().clamp(-1, 1)
        took['W_mix'] = self.world.clock() - t
        d = torch.stack([post.draw([WD.draw_seed(k, c) for c in b.j]).float() for k in range(self.K)])
        out['W_mix'] = dict(point_scores(f, U, est, b.x), **draw_scores(f, d, b.x))
        return out, took


class Regressor:
    """The bare regressor (net), and '+cm': net_cm, the network chosen with the cube-mean part, with everything B_W has (ruling 10): its output averaged
    over the dataset's turns, the cube mean from its own part, and its correction to W scaled by factors alpha per noise level, frequency bin and
    eigen-direction. They belong to the training: fitted here, once, on the clean cubes `files` read by the sensors it was trained for, and not again
    for a changed sensor."""

    def __init__(self, world, kind, net, net_cm, cube_mean, files):
        self.world, self.kind, self.net, self.net_cm, self.cm = world, kind, net, net_cm, cube_mean
        every = torch.cartesian_prod(*[torch.arange(2, device=world.device)] * 3)
        self.turns = every[:1].bool() if (kind, world.dom) in NOT_AVERAGED else torch.unique(world.trainers['uncond_w3'].allowed(every), dim=0)
        self.calls = {kind: 1, kind + '+cm': len(self.turns)}; self.log_sigma, self.alpha = self.fit(files)

    def averaged(self, W, s):
        """W + s (the network's output averaged over the turns), not clamped."""
        r = 0.0
        for k in self.turns:
            k = k.expand(len(W), 3); o = regress_forward(self.net_cm, dict(sensor=None, x0_hat=WD.turn(W, k), s_post=WD.turn(s, k)))
            r = r + WD.turn(o, k, back=True).double() / len(self.turns)
        return W.double() + s.double() * r

    @torch.no_grad()
    def fit(self, files):
        """(log sigma [n], ascending; alpha [n, nb, r]) at FACTOR_SNRS. D_WR: every cube is read at every level by a sensor of its own, drawn by the rule
        of its training; the others: by device 1."""
        w, rand = self.world, OPTIONS[self.kind][1]; setting = lambda snr: dict(mode='sequential', snr_db=float(snr)); logs, alpha = [], []
        ds = HFDSensorSim(w.data_root, 'train' if rand else 'test', w.cfg, setting=setting(60), prior_path=w.prior_path, random_sensor=rand)
        ds.img_list = [os.path.normpath(os.path.join(w.data_root, f)) for f in files]
        for i, snr in enumerate(FACTOR_SNRS):
            ds.setting = setting(snr); ds.set_epoch(i + 1); acc = WD.Factors(w.field)     # every level has its own noise and sensors; the scores' noise is epoch 0
            for j, B in enumerate(torch.utils.data.DataLoader(ds, batch_size=CHUNK, num_workers=WORKERS, collate_fn=ds.collate_fn)):
                x, W, s = (B[q].to(w.device) for q in ('x', 'x0_hat', 's_post')); e = self.averaged(W, s)
                e = e + (part_means(self.cm, ds, j * CHUNK, B, w.device) - e.mean((2, 3)))[:, :, None, None]; acc.add(e - W, x.double() - W)
            logs.append(math.log(float(B['sigma'][0]))); alpha.append(acc.alpha())
        return logs, torch.stack(alpha)

    def factors(self, sigma):
        """[nb, r]: alpha at the noise SD sigma, linear in log sigma between the levels of the fit, constant outside them."""
        n = len(self.log_sigma); u = float(np.interp(math.log(sigma), self.log_sigma, np.arange(n))); i = min(int(u), n - 2)
        return torch.lerp(self.alpha[i], self.alpha[i + 1], u - i)

    @torch.no_grad()
    def estimates(self, b):
        """({method: estimate}, {method: seconds}); b.x0 is W, the raw posterior mean."""
        f, clock = self.world.field, self.world.clock; t0 = clock()
        e = compose(b.x0, b.s_post, regress_forward(self.net, dict(sensor=None, x0_hat=b.x0, s_post=b.s_post))).double(); t1 = clock()
        d = self.cm.replace(self.averaged(b.x0, b.s_post), b.meas) - b.x0
        c = (b.x0 + f.idct(f.spectral(f.dct(d), self.factors(math.sqrt(b.meas.sigma2))[None]))).clamp(-1, 1)
        return {self.kind: e, self.kind + '+cm': c}, {self.kind: t1 - t0, self.kind + '+cm': clock() - t1}

    def error_energy(self, b):
        return {m: bin_energy(self.world.field, e - b.x) for m, e in self.estimates(b)[0].items()}

    def score(self, st, b, scale):
        est, took = self.estimates(b); w = self.world; out = {m: point_scores(w.field, w.U, e, b.x) for m, e in est.items()}
        for m in set(est) & set(scale):
            out[m].update(gaussian_scores(st.err, est[m], b.x, scale[m], '_field'))
        return out, took


class Prior:
    """B_W."""

    def __init__(self, world, net, mode='uncond_w3', rho=None, n_draws=K, steps=STEPS, k_rho=K_RHO):
        self.world, self.net, self.K, self.k_rho, self.steps, self.trainer, self.rho = world, net, n_draws, k_rho, steps, world.trainers[mode], rho
        self.calls = dict(B_W=n_draws * len(WD.step_grid(self.trainer, steps)))

    def estimate(self, b, n_draws):
        """(point estimate, not clamped; the draws; seconds). W + mean(draws - zero-network draws), as in model.wiener_diffusion.posterior."""
        (W, t0), (z, t1) = b.W, b.zero(self.trainer, n_draws, self.steps); t = self.world.clock()
        d = draws(self.net, self.trainer, b.meas, n_draws, self.steps, self.rho, b.j)
        est = W + d.mean(0, dtype=torch.float64) - z.mean(0, dtype=torch.float64)
        return est, d, t0 + t1 + self.world.clock() - t

    def error_energy(self, b):
        """That of the estimate from K draws, measured with k_rho: the sampling noise V / k_rho of its mean is replaced by V / K."""
        f = self.world.field; est, d, _ = self.estimate(b, self.k_rho); z = b.zero(self.trainer, self.k_rho, self.steps)[0]; k = self.k_rho
        e = bin_energy(f, est.clamp(-1, 1) - b.x); v = sum(bin_energy(f, b.W[0] + d[i].double() - z[i].double() - est) for i in range(k)) / (k - 1)
        return dict(B_W=e - v * (1.0 / k - 1.0 / self.K))

    def score(self, st, b, scale):
        w = self.world; raw, d, sec = self.estimate(b, self.K); est = raw.clamp(-1, 1); out = point_scores(w.field, w.U, est, b.x)
        out.update(rmse_plain_mean_pct=rmse_pct(d.clamp(-1, 1).mean(0, dtype=torch.float64), b.x), **draw_scores(w.field, d, b.x, est))
        if 'B_W' in scale:
            out.update(gaussian_scores(st.err, est, b.x, scale['B_W'], '_field'))
        return dict(B_W=out), dict(B_W=sec)


def make_group(world, group, epoch=None, rho_files=(), n_draws=K, steps=STEPS, manifest=None):
    """The group, ready to score. manifest: its files must be the frozen ones. B_W's alpha and rho and a regressor's factors come from the monitoring
    cubes `rho_files`."""
    got = group_files(world, group, epoch); prov = {r: p for r, (_, p) in got.items()}; f = {r: c for r, (c, _) in got.items()}
    if manifest is not None:
        check_frozen(manifest, group, prov)
    if group == 'classical':
        g = Classical(world, f['mixture'], n_draws)
    elif 'checkpoint_cm' in f:
        net = build(world, f['checkpoint']); net_cm = net if f['checkpoint_cm'] is f['checkpoint'] else build(world, f['checkpoint_cm'])
        g = Regressor(world, parse_group(group)[0], net, net_cm, f['cube_mean'], rho_files); prov.update(alpha_sha256=array_sha(g.alpha.cpu()))
    else:
        net, mode = WD.amp(build(world, f['checkpoint']), f['cube_mean']), prov['checkpoint']['mode']
        net, rho = DEV.calibrated(net, world.trainers[mode], list(rho_files), world.data_root); g = Prior(world, net, mode, rho, n_draws, steps)
        prov.update(rho_sha256=array_sha(rho.cpu()), alpha_sha256=array_sha(net.alpha.cpu()))
    g.provenance = prov
    return g


# ----------------------------------------------------------------------------- the run
def bin_energy(field, e):
    """[nb]: the energy of the error fields e [B, C, H, W] per frequency bin, summed over cubes and bands."""
    return torch.zeros(field.nb).to(field.mu).index_add_(0, field.idx, (field.dct(e) ** 2).sum((0, 1)))


def measured_scale(st, groups, files):
    """{method: c [nb]}: error energy over that of W's posterior, per frequency bin, on the monitoring cubes `files` read in this setting."""
    tot, live = {}, [g for g in groups if hasattr(g, 'error_energy')]
    for b in st.batches(files) if live else ():
        for g in live:
            for m, e in g.error_energy(b).items():
                tot[id(g), m] = tot.get((id(g), m), 0.0) + e
    return {id(g): {m: (e / (len(files) * st.err.energy)).cpu().numpy() for (i, m), e in tot.items() if i == id(g)} for g in groups}


def score(st, files, groups, scales):
    """[(per-cube metrics {method: {metric: list}}, seconds per cube {method: s})] of the groups on the cubes `files`."""
    acc, sec = [{} for _ in groups], [{} for _ in groups]
    for b in st.batches(files):
        for g, a, t in zip(groups, acc, sec):
            out, took = g.score(st, b, scales.get(id(g), {}))
            for m, d in out.items():
                t[m] = t.get(m, 0.0) + took[m] / len(files); q = a.setdefault(m, {})
                for k, v in d.items():
                    if k == 'energy':
                        for n, u in v.items():
                            q.setdefault(k, {}).setdefault(n, []).extend(u.tolist())
                    else:
                        q.setdefault(k, []).extend(v.tolist())
    return list(zip(acc, sec))


def clean_split(dom, limit, n_rho, data_root=DATA_ROOT):
    """(scored, rho) monitoring cubes from disjoint clusters."""
    return DEV.split(DEV.clean_files(dom, data_root), limit, n_rho)


def rho_files_of(dom, data_root=DATA_ROOT):
    """The monitoring cubes that measure rho and the error energies for the test cubes. Flowers: pilot_wiener_diffusion.rho_sets (its two draws of up to
    200 cubes hold all 248 clean ones). HSI-Drive: its draw of 200 cubes over all monitoring runs, since the test cubes share none of them."""
    if dom == 'F':
        return P.rho_sets('F', [], data_root)[0][1]
    a, b = DEV.split(DEV.clean_files('V', data_root), P.N_RHO // 2, P.N_RHO // 2)
    return a + b


def test_files(cubes, dom, data_root=DATA_ROOT):
    """Absolute paths of a test set."""
    if cubes == 'fresh':
        return load_fresh(dom, data_root=data_root)[0]
    files = load_subset(data_root, 'ddpm1000_subset') if dom == 'F' else load_file_lists(N.LISTS['V'], data_root)[0]['test']
    return [os.path.normpath(f) for f in files]


def check_gate(dom, path=P.OUT):
    if not os.path.exists(path):
        raise ValueError('the pilot has not been judged: no test cube is scored before it (spec, section 3)')
    with open(path) as f:
        if dom not in json.load(f)['gate']:
            raise ValueError(f'the pilot closed the gate for dataset {dom}: section 4 is not run on it')


def check_tree(repo=REPO):
    """Test cubes are scored by committed code: an export (a GIT_HEAD file, no .git) or a checkout without changed or untracked python files."""
    if os.path.isfile(os.path.join(repo, 'GIT_HEAD')) and not os.path.exists(os.path.join(repo, '.git')):
        return
    r = subprocess.run(['git', '--no-optional-locks', '-C', repo, 'status', '--porcelain', '--untracked-files=all', '--', '*.py'], capture_output=True, text=True)
    if r.returncode or r.stdout.strip():
        raise ValueError(f'test cubes are not scored by uncommitted code ({repo}): {(r.stderr if r.returncode else r.stdout).strip()}')


_sha_once = functools.lru_cache(maxsize=None)(file_sha256)


def code_sha256(root=REPO):
    """{relative path: sha256} of every python file below root that this process has imported so far. A file is hashed when it is first seen: a later
    change on disk is not a change of the running code."""
    top = os.path.realpath(root) + os.sep; files = {os.path.realpath(m.__file__) for m in list(sys.modules.values()) if getattr(m, '__file__', None)}
    return {f[len(top):]: _sha_once(f) for f in sorted(files) if f.startswith(top) and f.endswith('.py') and os.path.isfile(f)}


def owner(lock):
    """What a claim says: 'pid N on host'; '' if it is gone."""
    with contextlib.suppress(FileNotFoundError), open(lock) as f:
        return f.read()
    return ''


def gone(who):
    """Whether the claim is of a process of this host that no longer exists."""
    m = re.fullmatch(r'pid (\d+) on (.*)', who)
    if m and m[2] == socket.gethostname():
        try:
            os.kill(int(m[1]), 0)
        except ProcessLookupError:
            return True
        except PermissionError:                  # another user's
            pass
    return False


def take_over(lock, who):
    """Remove the claim of a process that is gone. If another run was faster, the claim moved here is a live one: it is put back."""
    old = f'{lock}.{os.getpid()}'
    with contextlib.suppress(FileNotFoundError):
        os.rename(lock, old)
        if owner(old) == who:
            os.remove(old); print(f'{lock}: taken over from {who}, which no longer exists', flush=True)
        else:
            os.rename(old, lock)


@contextlib.contextmanager
def claims(paths):
    """Claims records before they are computed: <path>.lock, made with O_EXCL, holds the pid and the host. Gives release(path), for a record that is
    written; the other claims go when the block ends, also by an error, SIGTERM or SIGHUP."""
    held, me = [], f'pid {os.getpid()} on {socket.gethostname()}'

    def release(p):
        with contextlib.suppress(FileNotFoundError):
            os.remove(p + '.lock')
        held.remove(p)

    def stop(*_):
        for q in before:
            signal.signal(q, signal.SIG_IGN)     # a second signal must not keep the claims from being given back
        sys.exit('terminated')
    before = {q: h for q in (signal.SIGTERM, signal.SIGHUP) if (h := signal.getsignal(q)) != signal.SIG_IGN}               # nohup: a hangup stays ignored
    try:
        for q in before:
            signal.signal(q, stop)
        for p in paths:
            os.makedirs(os.path.dirname(p), exist_ok=True); who = owner(p + '.lock')
            if gone(who):
                take_over(p + '.lock', who)
            try:
                fd = os.open(p + '.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                who = owner(p + '.lock'); n = sum(owner(q) == who for q in glob.glob(os.path.join(glob.escape(os.path.dirname(p)), '*.lock')))
                raise FileExistsError(f'{p} is being computed by {who}, which holds {n} records; if that process is gone, delete its .lock files') from None
            held.append(p)
            with os.fdopen(fd, 'w') as f:
                f.write(me)
            if os.path.exists(p):                # written since plan() looked
                raise FileExistsError(f'{p} exists; records are never overwritten')
        yield release
    finally:
        for p in list(held):
            release(p)
        for q, h in before.items():
            signal.signal(q, h)


def expand(names, dom):
    out = []
    for n in names:
        out += PRIMARY[dom] if n == 'primary' else SECONDARY[dom] if n == 'secondary' else (n,)
    bad = [n for n in out if n not in PRIMARY[dom] + SECONDARY[dom]]
    if bad or len(set(out)) != len(out):
        raise ValueError(f'settings {bad or out}: unknown for {dom}, or given twice')
    return out


def plan(dom, cubes, settings, groups, exists, missing=False):
    """[(setting, {group: cube sets to score})]; a record that exists is refused, or left out with missing=True."""
    out, old = [], []
    for s in expand(settings, dom):
        every = groups_of(dom, s); todo = {}
        for g in every:
            if groups == ['all'] or g in groups or g.rpartition('_s')[0] in groups:
                have = [c for c in cubes if exists(record_name(c, dom, s, g))]; old += [record_name(c, dom, s, g) for c in have]
                todo[g] = [c for c in cubes if c not in have]
        out.append((s, {g: c for g, c in todo.items() if c}))
    known = {'all'} | {g for s in PRIMARY[dom] + SECONDARY[dom] for g in groups_of(dom, s)} | {'B_W', *KINDS[dom]}
    if set(groups) - known:
        raise ValueError(f'unknown groups {sorted(set(groups) - known)} for {dom}')
    if old and not missing:
        raise FileExistsError(f'{len(old)} of these records exist, e.g. {old[0]}; records are never overwritten (--missing runs the others)')
    return [(s, t) for s, t in out if t]


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dom', required=True, choices=('F', 'V')); ap.add_argument('--cubes', nargs='+', choices=CUBES, default=['clean'])
    ap.add_argument('--settings', nargs='+', default=['primary'], help="'primary', 'secondary' or names")
    ap.add_argument('--groups', nargs='+', default=['all'], help="'all', classical, D_W, B_W, or one run: B_W_s43")
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--data_root', default=DATA_ROOT)
    ap.add_argument('--missing', action='store_true', help='score only the records that do not exist')
    ap.add_argument('--freeze', action='store_true', help='check the networks of every group of --dom and write their manifest; scores nothing')
    t = ap.add_argument_group('monitoring cubes only'); t.add_argument('--out_dir', default=None)
    t.add_argument('--limit', type=int, default=None); t.add_argument('--n_rho', type=int, default=None)
    t.add_argument('--K', type=int, default=None)
    t.add_argument('--steps', type=int, default=None)
    t.add_argument('--epoch', type=int, default=None, help='of every network, instead of select_epoch_clean.selected')
    return ap


def main(argv=None):
    ap = get_parser(); a = ap.parse_args(argv)
    if a.freeze:
        other = [k for k, v in vars(a).items() if v != ap.get_default(k) and k not in ('dom', 'freeze', 'data_root')]
        if other:
            raise ValueError(f'--freeze takes every group as the spec fixes it; not allowed: {other}')
        return freeze(a.dom, a.data_root)
    free = {k: v for k, v in vars(a).items() if k in ('out_dir', 'limit', 'n_rho', 'K', 'steps', 'epoch') and v is not None}
    clean, manifest, manifest_sha = a.cubes == ['clean'], None, None
    if clean:
        if not a.out_dir or os.path.realpath(a.out_dir) == os.path.realpath(SE.EVAL_DIR):
            raise ValueError('records of monitoring cubes need an --out_dir of their own')
        output = lambda name: os.path.join(a.out_dir, name + '.json')
    else:
        if 'clean' in a.cubes or free:
            raise ValueError(f'test cubes are scored on their own and as the spec fixes it; not allowed: clean, {sorted(free)}')
        if os.path.realpath(a.data_root) != os.path.realpath(DATA_ROOT):
            raise ValueError(f'test cubes are read from {DATA_ROOT} only')
        check_gate(a.dom); manifest, manifest_sha = frozen_networks(a.dom); check_tree(); output = SE.output_path
    todo = plan(a.dom, a.cubes, a.settings, a.groups, lambda n: os.path.exists(output(n)), a.missing)
    with claims([output(record_name(c, a.dom, s, g)) for s, t in todo for g, cubes in t.items() for c in cubes]) as release:
        evaluate(a, todo, output, release, manifest, manifest_sha)


def evaluate(a, todo, output, release, manifest, manifest_sha):
    """Networks (compared with the manifest), then the cube lists, then every error scale, then the scores."""
    code_sha256(); full = lambda f: os.path.normpath(os.path.join(a.data_root, f)); clean, n_draws, steps = a.cubes == ['clean'], a.K or K, a.steps or STEPS
    if clean:
        scored, rho_files = clean_split(a.dom, a.limit or 16, a.n_rho or 32, a.data_root); files = dict(clean=[full(f) for f in scored])
    else:
        rho_files = rho_files_of(a.dom, a.data_root)
    torch.backends.cuda.matmul.allow_tf32 = True; world = World(a.dom, a.device, a.data_root); gpu = world.device.type == 'cuda'
    if not clean and [manifest[k] for k in ('seeds', *fixed(world))] != [list(SEEDS[a.dom]), *fixed(world).values()]:
        raise ValueError(f'{manifest_path(a.dom)} was written for other seeds, another prior or another sensor config')
    common = dict(**fixed(world), rho_files_sha256=list_sha(rho_files), n_rho_files=len(rho_files), k_rho=K_RHO,
                  epoch_rule='given' if a.epoch else 'select_epoch_clean', networks_sha256=manifest_sha,
                  git_head=git_head(), gpu=torch.cuda.get_device_name(world.device) if gpu else None)
    names = dict.fromkeys(g for _, t in todo for g in t)
    made = {g: make_group(world, g, a.epoch, rho_files, n_draws, steps, manifest) for g in names}
    if not clean:
        files = {c: test_files(c, a.dom, a.data_root) for c in a.cubes}
    t0, rho_full = time.time(), [full(f) for f in rho_files]
    scales = {s: measured_scale(Setting(world, s), [made[g] for g in t], rho_full) if s in SCALED else {} for s, t in todo}      # before the first score
    print(f'error scales: {time.time() - t0:.0f} s', flush=True)
    for s, t in todo:
        t0 = time.time(); st = Setting(world, s)
        for c in a.cubes:
            live = [g for g in t if c in t[g]]; rel = [os.path.relpath(f, a.data_root) for f in files[c]]
            for g, (acc, sec) in zip(live, score(st, files[c], [made[g] for g in live], scales[s]) if live else ()):
                m = made[g]; means = {q: {k: float(np.mean(v)) for k, v in d.items() if k != 'energy'} for q, d in acc.items()}
                prov = dict(m.provenance, **common, code_sha256=code_sha256(), files_sha256=list_sha(rel), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
                if c == 'fresh':
                    prov['fresh_list_file_sha256'] = file_sha256(FRESH)
                rec = dict(name=record_name(c, a.dom, s, g), phase='p5', cubes=c, dom=a.dom, group=g, setting=dict(st.info, sigma=st.sigma),
                           n=len(rel),
                           files=rel, K=n_draws, steps=steps, per_cube=acc, means=means, network_calls={q: m.calls[q] for q in acc},
                           seconds_per_cube=sec,
                           error_scale={q: v.tolist() for q, v in scales[s].get(id(m), {}).items()}, provenance=prov)
                SE.write_record(output(rec['name']), rec); release(output(rec['name']))
                short = {q: {k: round(d[k], 4) for k in ('rmse_pct', 'crps', 'cov90', 'crps_moved', 'crps_field') if k in d} for q,
                         d in means.items()}
                print(rec['name'], short, 'seconds per cube', {q: round(v, 3) for q, v in sec.items()}, flush=True)
        print(f'{s}: {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
