"""Two training options of the regressor D_W, which give B_W (spec 2026-12-22) fairer opponents. Both are off by default, belong to --mode regress_fam
and touch training items only: the monitoring set stays device 1, unturned, so its loss is comparable between runs.

    python main_2d_residual_fsdp.py --mode regress_fam --ds 1 --prediction_type direct ... [--augment_cubes] [--random_sensor]

--augment_cubes   the cube is flipped / flipped / transposed at random BEFORE it is measured (turn), so the reading, W's estimate and its error map
                  all belong to the turned cube; the snapshot mosaic stays fixed in the sensor frame.
--random_sensor   "D_WR", one regressor for many sensors: a sequential item is read by device 1 with probability 1/2, else by a response matrix
                  drawn for it (draw_sensor, RULE). Snapshot items keep device 1. Device 2 is never read: it stays an unseen sensor. The network
                  does not see R, only W's estimate and error map, which posterior_of computes for the drawn matrix.

Each option has its own rng, default_rng([config seed + STREAM, epoch, file key]), next to the two of HFDSensorSim (+0 the setting, +1 the noise), so
switching one on changes neither the settings nor the noise of the items it leaves alone. numpy / scipy only.

--symmetry        which turns --augment_cubes and the uncond_w modes use: 'square' (default), all 8 symmetries of the square, or 'mirror', left-right only,
                  for images with an up and a down (HSI-Drive: road below, sky above).
"""
import copy

import numpy as np

from data_loader.scenarios import _shift

SYMMETRIES = ('square', 'mirror')
TURN_STREAM, SENSOR_STREAM = 2, 3                # added to the config seed
# the rule is stored in the checkpoint: a run is not resumed under another one. Uniform ranges; gain_sd: the SD of a state's log gain
RULE = dict(base='device1', p_base=0.5, partner='ph5', blend=[0.0, 1.0], shift_bands=[-4.0, 4.0], gain_sd=0.3, n_states=[5, 30])


def turn(x, rng, symmetry='square'):
    """One of the 8 symmetries of the square, each with probability 1/8, applied to the cube x [H, H, L]; 'mirror': left-right (axis 1) or nothing."""
    if x.shape[0] != x.shape[1]:
        raise ValueError(f'only square cubes are turned, got {x.shape}')
    k = rng.integers(0, 2, 3)
    if symmetry == 'mirror':
        k[[0, 2]] = 0
    x = x[::-1] if k[0] else x
    x = x[:, ::-1] if k[1] else x
    return np.ascontiguousarray(x.transpose(1, 0, 2) if k[2] else x)


def draw_sensor(R1, R2, rng):
    """None (the item keeps the base sensor) or (R [L, S], kept [S]): R1 blended with R2, shifted along the wavelength axis, each state's gain
    changed, and the random subset `kept` of the states, in increasing order."""
    if rng.random() < RULE['p_base']:
        return None
    a = rng.uniform(*RULE['blend'])
    R = _shift((1.0 - a) * R1 + a * R2, rng.uniform(*RULE['shift_bands']))
    n = R.shape[1]
    R = R * np.exp(RULE['gain_sd'] * rng.standard_normal(n))
    kept = np.sort(rng.choice(n, int(rng.integers(RULE['n_states'][0], RULE['n_states'][1] + 1)), replace=False))
    return np.ascontiguousarray(R[:, kept]), kept


def posterior_of(post, R):
    """SpatialPosterior(prior, R, A) for another matrix R, from the one that exists: only the arrays that depend on R are computed (a few ms), the
    rest (phi2, var0: more than a second) is shared. The three lines of algebra are the constructor's; the tests hold them equal bit for bit."""
    q = copy.copy(post)
    q.R, q.S, q._snap, q._chol = np.asarray(R, np.float64), R.shape[1], None, None       # tables and factors belong to post's R
    lam, q.U = np.linalg.eigh(q.R.T @ q.C @ q.R)
    q.lam, q.CRU = np.maximum(lam, 0.0), q.C @ q.R @ q.U
    q.F2 = (q.A @ q.CRU) ** 2
    return q


def pad_states(a, kept, n):
    """[H, W, S] -> [H, W, n]: the kept states at their own places, 0 elsewhere (for a mask: not measured), so batches have one shape."""
    out = np.zeros(a.shape[:2] + (n,), a.dtype)
    out[..., kept] = a
    return out
