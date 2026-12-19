"""Seed repeat of the six sensor regressors of Phases 3d and 3e (spec 2026-12-19 seed-repeat): seed variation (S1), the centre
control on two seeds (S2) and the earlier verdicts on two seeds (S3). Reads the seed-42 records of each regressor, its seed-43 records
and the records of D_F's seed-42 rerun on this machine, pairs them per cube and applies the pre-registered rules. Written once.

    python scripts/sensor/compare_seed_repeat.py
"""
import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import git_head  # noqa: E402
from scripts.sensor.compare_centre_control import N_BOOT, SEED, control_name, entry, share_interval, verdict  # noqa: E402
from scripts.sensor.compare_mixture_prior import mixture_name  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, q1, record_names, sign  # noqa: E402

NETS = dict(F=('F',), V=('V',), M=('F', 'V'), PF=('F',), PV=('V',), X=('F', 'V'))     # network -> the domains it is scored on
SIGMA_PAIRS = dict(F=('F', 'M', 'PF', 'X'), V=('V', 'M', 'PV', 'X'))                  # per domain: four independent training pairs
SEEDS = (42, 43)
RERUN = 'Fr'                                     # D_F's seed-42 recipe retrained on this machine (spec 2)
L_ATOL = 1e-4                                    # % of the range: L of two records of one prior, per cube
Z = 1.96
P1_D, P1_SIGMA, P2_RANGE = 0.02, 0.01, (0.45, 0.65)   # predictions 1 and 2 (spec 4)


def seed_name(net, dom, dev, snr, seed):
    """The record of L and D of network `net` (spec 2) with seed `seed` on domain `dom`'s test cubes ('Fr': the rerun, seed 42)."""
    if seed == 43 or net == RERUN:
        return f'p3s_{net}_on_{dom}_{dev}_{snr}_main'
    if net in ('F', 'V', 'M'):
        return record_names(net, dom, dev, snr)[0]
    if net in ('PF', 'PV'):
        return control_name(dom, dev, snr)
    return mixture_name(dom, dev, snr)


def combined_interval(s, sigma, T):
    """Spec 3, S2: the bootstrap interval s['lo'], s['hi'] around the share widened by the seed variation of the seed-averaged share,
    sd = sigma * sqrt((1 + share^2 + (1 - share)^2) / 2) / T (delta method; each network's seed-averaged mean log RMSE has seed
    variance sigma^2 / 2), added in quadrature to each side's half-width."""
    sh = s['share']
    sd = sigma * np.sqrt((1 + sh ** 2 + (1 - sh) ** 2) / 2) / T
    lo = sh - np.sqrt((sh - s['lo']) ** 2 + (Z * sd) ** 2)
    hi = sh + np.sqrt((s['hi'] - sh) ** 2 + (Z * sd) ** 2)
    return dict(share=sh, lo=float(lo), hi=float(hi), sd_seed=float(sd), sigma_used=float(sigma))


def load_pair(load, net, dom, dev, snr, files_of, logD, ckpts, pair=None):
    """Load the records of `pair` = ((net, seed), (net, seed)) (default: net's two seeds), check that they share noise, cubes and L,
    and store each one's per-cube log RMSE of D and its checkpoint (one checkpoint per network and seed)."""
    pair = pair or tuple((net, s) for s in SEEDS)
    recs = [load(seed_name(n, dom, dev, snr, s)) for n, s in pair]
    if len({r['setting']['sigma'] for r in recs}) != 1:
        raise ValueError(f"{net} on {dom} at {dev} {snr}: the two seeds' records have different noise")
    files = files_of.setdefault(dom, recs[-1]['files'])
    if recs[-1]['files'] != files or not all(set(files) <= set(r['files']) for r in recs):
        raise ValueError(f'{net} on {dom} at {dev} {snr}: the records are not of the same cubes')
    Ls = [rmse_by_file(r, 'L') for r in recs]
    worst = max(abs(Ls[0][f] - Ls[1][f]) for f in files)
    if worst > L_ATOL:                           # same prior, same noise: one linear estimate
        raise ValueError(f'{net} on {dom} at {dev} {snr}: L of the two records differs by up to {worst:.2e}')
    for (n, s), r in zip(pair, recs):
        d = rmse_by_file(r, 'D')
        logD[(n, dom, dev, snr, s)] = np.log(np.array([d[f] for f in files]))
        ck = {k: r['provenance']['checkpoints']['regress'][k] for k in ('path', 'epoch', 'sha256')}
        key = f'{n}_s{s}'
        if ckpts.setdefault(key, ck) != ck:
            raise ValueError(f'{key}: records of different checkpoints ({ckpts[key]} vs {ck})')


def compare(load):
    res = dict(S1={}, S2={}, S3={}, checkpoints={})
    logD, files_of, ck = {}, {}, res['checkpoints']      # (net, dom, dev, snr, seed) -> per-cube log RMSE of D [n]
    for net, doms in NETS.items():
        for dom in doms:
            for dev, snr in SETTINGS:
                load_pair(load, net, dom, dev, snr, files_of, logD, ck)
        if ck[f'{net}_s42']['sha256'] == ck[f'{net}_s43']['sha256']:
            raise ValueError(f'{net}: the seed-42 and seed-43 records name the same checkpoint')
    for dev, snr in SETTINGS:                    # the rerun pairs with D_F's seed-42 records
        load_pair(load, RERUN, 'F', dev, snr, files_of, logD, ck, pair=(('F', 42), (RERUN, 42)))
    if ck[f'{RERUN}_s42']['sha256'] in (ck['F_s42']['sha256'], ck['F_s43']['sha256']):
        raise ValueError('the rerun records name the checkpoint of another D_F run')
    Bp = {}                                      # (model, dom, dev, snr) -> per-cube log RMSE of B+, model F / V / M
    for dom in ('F', 'V'):
        for dev, snr in SETTINGS:
            for m in (dom, 'M'):
                bp = load(record_names(m, dom, dev, snr)[1])
                if bp['setting']['sigma'] != load(seed_name(m, dom, dev, snr, 43))['setting']['sigma'] or not set(files_of[dom]) <= set(bp['files']):
                    raise ValueError(f'B+ of {m} on {dom} at {dev} {snr} does not pair with the regressor records')
                v = rmse_by_file(bp, 'Bp')
                Bp[(m, dom, dev, snr)] = np.log(np.array([v[f] for f in files_of[dom]]))

    avg = lambda net, dom, dev, snr: 0.5 * (logD[(net, dom, dev, snr, 42)] + logD[(net, dom, dev, snr, 43)])
    one = lambda s: (lambda net, dom, dev, snr: logD[(net, dom, dev, snr, s)])
    snr_mean = lambda f: np.mean([f(s) for s in SNRS], axis=0)
    diff = lambda a, sa, b, sb, dom: (lambda s: logD[(a, dom, 'device1', s, sa)] - logD[(b, dom, 'device1', s, sb)])

    # S1: seed variation
    d = {}
    for net, doms in NETS.items():
        for dom in doms:
            files = files_of[dom]
            cells = {f'{dev}_{snr}': entry(logD[(net, dom, dev, snr, 43)] - logD[(net, dom, dev, snr, 42)], files) for dev, snr in SETTINGS}
            m = entry(snr_mean(diff(net, 43, net, 42, dom)), files)
            res['S1'][f'{net}_on_{dom}'] = dict(device1_mean=m, cells=cells)
            d[(net, dom)] = m['log']
    sig = lambda keys: float(np.sqrt(np.mean([d[k] ** 2 for k in keys]) / 2))
    sigma = dict(pooled=sig(list(d)), pooled_without_D_F=sig([k for k in d if k != ('F', 'F')]),
                 F=sig([(n, 'F') for n in SIGMA_PAIRS['F']]), F_without_D_F=sig([(n, 'F') for n in SIGMA_PAIRS['F'] if n != 'F']),
                 V=sig([(n, 'V') for n in SIGMA_PAIRS['V']]), n_values=len(d), n_training_pairs=len(NETS))
    res['S1_sigma_seed'] = sigma
    filesF = files_of['F']
    res['S1_D_F_machine'] = dict(rerun_vs_other_machine=entry(snr_mean(diff(RERUN, 42, 'F', 42, 'F')), filesF),
                                 seed43_vs_rerun=entry(snr_mean(diff('F', 43, RERUN, 42, 'F')), filesF),
                                 cells={f'{dev}_{snr}': entry(logD[(RERUN, 'F', dev, snr, 42)] - logD[('F', 'F', dev, snr, 42)], filesF)
                                        for dev, snr in SETTINGS})
    maxd = float(np.max(np.abs(list(d.values()))))
    maxd_wo = float(np.max(np.abs([v for k, v in d.items() if k != ('F', 'F')])))
    res['prediction_1'] = dict(max_abs_d=maxd, sigma_seed=sigma['pooled'], held=bool(maxd <= P1_D and sigma['pooled'] <= P1_SIGMA),
                               without_D_F=dict(max_abs_d=maxd_wo, sigma_seed=sigma['pooled_without_D_F'],
                                                held=bool(maxd_wo <= P1_D and sigma['pooled_without_D_F'] <= P1_SIGMA)))

    # S2: the centre control on two seeds
    def split(dom, spec_f, ctl_f, mix_f, dev='device1', snrs=SNRS):
        c = np.mean([ctl_f('P' + dom, dom, dev, s) - spec_f(dom, dom, dev, s) for s in snrs], axis=0)
        t = np.mean([mix_f('M', dom, dev, s) - spec_f(dom, dom, dev, s) for s in snrs], axis=0)
        return c, t
    settled = {}
    for dom in ('F', 'V'):
        files = files_of[dom]
        c, t = split(dom, avg, avg, avg)
        boot = share_interval(c, t, files)
        comb = combined_interval(boot, sigma[dom], float(t.mean()))
        v, v_boot = verdict(comb), verdict(boot)
        combos = {}
        for a, b, m in itertools.product(SEEDS, repeat=3):
            cc, tt = split(dom, one(a), one(b), one(m))
            combos[f'spec{a}_ctl{b}_joint{m}'] = float(cc.mean() / tt.mean())
        side = (lambda x: x > 0.5) if v == 'centre' else (lambda x: x < 0.5)
        settled[dom] = bool(v in ('centre', 'mixing') and all(side(x) for x in combos.values()))
        cells = {}
        for dev, snr in SETTINGS:
            cc, tt = split(dom, avg, avg, avg, dev, (snr,))
            cells[f'{dev}_{snr}'] = dict(C=entry(cc, files), X=entry(tt - cc, files), T=entry(tt, files))
        res['S2'][dom] = dict(C=entry(c, files), X=entry(t - c, files), T=entry(t, files), share_bootstrap=boot, verdict_bootstrap_only=v_boot,
                              share=comb, verdict=v, seed_combinations=combos, settled=settled[dom],
                              larger_part=(v if settled[dom] else 'not settled'), cells=cells)
    res['prediction_2'] = dict(range=list(P2_RANGE), held=bool(all(P2_RANGE[0] <= res['S2'][d_]['share']['share'] <= P2_RANGE[1] for d_ in 'FV')
                                                               and not all(settled.values())))

    # S3: Phase 3d's Q1 / Q2 and Phase 3e's QX1 / QX2 with seed-averaged regressors (B+ unchanged), next to seed 42 alone
    for label, f in (('two_seeds', avg), ('seed_42', one(42))):
        out = dict(Q1={}, QX1={}, Q2={}, QX2={})
        for dom in ('F', 'V'):
            files = files_of[dom]
            for dev, snr in SETTINGS:
                key = f'{dom}_{dev}_{snr}'
                for q, net in (('Q1', 'M'), ('QX1', 'X')):
                    p = entry(f(net, dom, dev, snr) - f(dom, dom, dev, snr), files)
                    out[q][key] = dict(p, verdict=q1(p) if dev == 'device1' else 'reported only')
            for q, net in (('Q2', 'M'), ('QX2', 'X')):
                delta = snr_mean(lambda s: (Bp[('M', dom, 'device1', s)] - f(net, dom, 'device1', s))
                                 - (Bp[(dom, dom, 'device1', s)] - f(dom, dom, 'device1', s)))
                p = entry(delta, files)
                out[q][dom] = dict(p, verdict=sign(p, 'diffusion gains', 'regression gains', 'no detectable change'))
        for q in ('Q1', 'QX1'):
            v = [c['verdict'] for k, c in out[q].items() if 'device1' in k]
            out[q + '_answer'] = 'no' if 'no' in v else 'yes' if all(x == 'yes' for x in v) else 'undecided'
        res['S3'][label] = out
    s3 = res['S3']
    unchanged = bool(all(s3['two_seeds']['QX2'][d_]['verdict'] == s3['seed_42']['QX2'][d_]['verdict'] for d_ in 'FV')
                     and s3['two_seeds']['QX1_answer'] == s3['seed_42']['QX1_answer'])
    res['prediction_3'] = dict(predicted="QX1's answer and both QX2 verdicts unchanged on two seeds", held=unchanged,
                               Q2_still_diffusion_gains=bool(all(s3['two_seeds']['Q2'][d_]['verdict'] == 'diffusion gains' for d_ in 'FV')),
                               note='the Q2 part is expected by construction and not graded')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'report__p3s_seed_repeat.json'))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = compare(load)
    res.update(spec='docs/superpowers/specs/2026-12-19-seed-repeat-design.md', git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'),
               n_boot=N_BOOT, boot_seed=SEED)
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for k, r in res['S1'].items():
        d = r['device1_mean']
        print(f"S1 {k:8s} seed 43 / 42 {d['ratio']:.4f} (log {d['log']:+.4f} +- {d['se']:.4f})")
    m = res['S1_D_F_machine']
    print(f"S1 D_F rerun / other machine {m['rerun_vs_other_machine']['ratio']:.4f}; seed 43 / rerun {m['seed43_vs_rerun']['ratio']:.4f}")
    print('S1 sigma_seed', {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res['S1_sigma_seed'].items()})
    for dom, r in res['S2'].items():
        s, b = r['share'], r['share_bootstrap']
        print(f"S2 {dom}: share {s['share']:.3f} [{s['lo']:.3f}, {s['hi']:.3f}] (bootstrap only [{b['lo']:.3f}, {b['hi']:.3f}]) -> {r['verdict']}; "
              f"seed combinations {min(r['seed_combinations'].values()):.3f}..{max(r['seed_combinations'].values()):.3f}; larger part: {r['larger_part']}")
    for label, o in res['S3'].items():
        print(f"S3 {label}: Q1 {o['Q1_answer']} QX1 {o['QX1_answer']} | Q2 " + ', '.join(f"{d} {o['Q2'][d]['verdict']}" for d in 'FV')
              + ' | QX2 ' + ', '.join(f"{d} {o['QX2'][d]['verdict']}" for d in 'FV'))
    print('predictions held:', {k: res[k]['held'] for k in ('prediction_1', 'prediction_2', 'prediction_3')}, '| wrote', a.out)


if __name__ == '__main__':
    main()
