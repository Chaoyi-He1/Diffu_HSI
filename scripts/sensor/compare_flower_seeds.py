"""Four seeds of the regressors scored on the flower cubes (spec 2026-12-19 flower-seeds): the joint regressors' loss (F1), Q1 and QX1
per cell (F2), Q2 and QX2 (F3, the main question) and the split of the joint loss (F4) on the flowers, each with an interval that
counts both the cube sampling and the regressors' seed variation. Replicates are paired by seed; the primary set uses D_F's seed-42
rerun on this machine, the sensitivity set D_F's original seed-42 run. Written once.

    python scripts/sensor/compare_flower_seeds.py                       # k = 4: seeds 42-45
    python scripts/sensor/compare_flower_seeds.py --new_seeds 44 45 46 47   # the optional extension (spec section 2), k = 6
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy import stats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import git_head  # noqa: E402
from scripts.paired_stats import cluster_se  # noqa: E402
from scripts.sensor.compare_seed_repeat import RERUN, seed_name as seed_name_p3s  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, TOL, record_names  # noqa: E402

NETS = dict(F=('F',), PF=('F',), M=('F', 'V'), X=('F', 'V'))       # network -> the domains it is scored on
NEW_SEEDS = (44, 45)                                              # k = 4; the optional extension adds 46 and 47 (spec section 2)
OLD_SEEDS = (42, 43)
SEEDS = OLD_SEEDS + NEW_SEEDS
SETS = dict(primary='rerun', sensitivity='original')               # which seed-42 run of D_F each set uses
L_ATOL = 1e-4                                                     # % of the range: L of two records of one prior, per cube
K_MAX = 200                                                       # 'seeds needed' is searched up to this


def seed_name(net, dom, dev, snr, seed, f42='rerun'):
    """The record of L and D of network `net` with seed `seed` on domain `dom`. D_F's seed 42 is its rerun on this machine
    (f42='rerun') or its original run from the other machine (f42='original')."""
    if seed not in OLD_SEEDS:
        return f'p3f_{net}_s{seed}_on_{dom}_{dev}_{snr}_main'
    if net == 'F' and seed == 42 and f42 == 'rerun':
        return seed_name_p3s(RERUN, dom, dev, snr, 42)
    return seed_name_p3s(net, dom, dev, snr, seed)


def interval(vals, files, df_seed_only=False):
    """vals [k seeds, n cubes]: the estimate r = mean over seeds of each seed's cube mean, its SE from the seed part (SD of the k
    cube means / sqrt(k), k - 1 df) and the cube part (clustered SE of the per-cube seed mean, G - 1 df), Welch-Satterthwaite df and
    the 95 % t interval (spec section 3). df_seed_only: df = k - 1, the conservative check of spec section 3."""
    vals = np.asarray(vals, np.float64)
    k = vals.shape[0]
    c = vals.mean(axis=1)
    r = float(c.mean())
    se_seed = float(c.std(ddof=1) / np.sqrt(k)) if k > 1 else 0.0
    se_cube, G = cluster_se(vals.mean(axis=0), files)
    a, b = se_cube ** 2, se_seed ** 2
    se = float(np.sqrt(a + b))
    den = (a ** 2 / (G - 1) if a > 0 else 0.0) + (b ** 2 / (k - 1) if b > 0 else 0.0)
    df = float((a + b) ** 2 / den) if den > 0 else float('inf')
    if df_seed_only and k > 1:
        df = float(k - 1)
    t = float(stats.t.ppf(0.975, df)) if np.isfinite(df) else 1.959963984540054
    return dict(log=r, ratio=float(np.exp(r)), se=se, se_seed=se_seed, se_cube=float(se_cube), df=df, t=t, lo=r - t * se, hi=r + t * se,
                k=k, n_clusters=G, per_seed=[float(x) for x in c])


def seeds_needed(e):
    """Spec section 5: the smallest k >= 4 with t(0.975, df_k) * sqrt(SE_cube^2 + SD^2 / k) <= |r|, df_k by Welch-Satterthwaite with
    k - 1 for the seed part. 'none' if even infinitely many seeds would not do (t(0.975, G - 1) * SE_cube >= |r|), '> 200' if the k is
    finite but above K_MAX."""
    sd = e['se_seed'] * np.sqrt(e['k'])
    a, r, G = e['se_cube'] ** 2, abs(e['log']), e['n_clusters']
    if stats.t.ppf(0.975, G - 1) * np.sqrt(a) >= r:
        return 'none'
    for k in range(max(4, e['k']), K_MAX + 1):          # k >= 4, or >= 6 with the extension (spec sections 2 and 5)
        b = sd ** 2 / k
        den = (a ** 2 / (G - 1) if a > 0 else 0.0) + (b ** 2 / (k - 1) if b > 0 else 0.0)
        df = (a + b) ** 2 / den if den > 0 else float('inf')
        t = stats.t.ppf(0.975, df) if np.isfinite(df) else 1.959963984540054
        if t * np.sqrt(a + b) <= r:
            return k
    return f'> {K_MAX}'


def sigma_b_star(e):
    """Spec section 3, F3: the seed SD per diffusion run (two independent runs, B+_M and B+_F) at which the interval would reach 0:
    sqrt(((|r| / t)^2 - SE^2) / 2); 0 if the interval already contains 0."""
    v = (abs(e['log']) / e['t']) ** 2 - e['se'] ** 2
    return float(np.sqrt(v / 2)) if v > 0 else 0.0


def established(e):
    return bool(e['lo'] > 0)


def q1_cell(e):
    return 'yes' if e['hi'] <= TOL else ('no' if e['lo'] > TOL else 'undecided')


def answer(verdicts):
    return 'no' if 'no' in verdicts else ('yes' if all(v == 'yes' for v in verdicts) else 'undecided')


def widening(e):
    return 'diffusion gains' if e['hi'] < 0 else ('regression gains' if e['lo'] > 0 else 'no detectable change')


def split(e, T):
    """F4: 'centre' / 'mixing' only if T is established in the same set (spec section 3, ruling 1); otherwise 'both'. Returns
    (verdict, the verdict S alone would give)."""
    v = 'centre' if e['lo'] > 0 else ('mixing' if e['hi'] < 0 else 'both')
    return (v if established(T) else 'both'), v


def load_all(load, seeds=SEEDS):
    """Per-cube log RMSE of D of every run on every setting, keyed (net, seed, dom, dev, snr) with seed 42 of D_F given twice
    ('42r' rerun, '42o' original); B+ of the flower specialist and of the joint prior on the flowers; checkpoints. Checks that every
    record of a network has the cubes, the noise and the L of that network's seed-42 record, and that each run names one checkpoint."""
    logD, Bp, ck = {}, {}, {}
    files_of = {dom: load(seed_name('M', dom, 'device1', SNRS[0], 43))['files'] for dom in ('F', 'V')}   # the 50 test cubes, in order
    runs = [(net, s, 'rerun') for net in NETS for s in seeds] + [('F', 42, 'original')]
    for net, s, f42 in runs:
        key = f'{net}_s{s}' + ('_original' if (net, s, f42) == ('F', 42, 'original') else ('_rerun' if (net, s) == ('F', 42) else ''))
        for dom in NETS[net]:
            files = files_of[dom]
            for dev, snr in SETTINGS:
                ref = load(seed_name(net, dom, dev, snr, 42, 'original'))
                rec = load(seed_name(net, dom, dev, snr, s, f42))
                if rec['setting']['sigma'] != ref['setting']['sigma']:
                    raise ValueError(f'{key} on {dom} at {dev} {snr}: noise differs from the seed-42 record')
                if not set(files) <= set(rec['files']):
                    raise ValueError(f'{key} on {dom} at {dev} {snr}: the record lacks test cubes')
                L, L0 = rmse_by_file(rec, 'L'), rmse_by_file(ref, 'L')
                worst = float(np.max(np.abs([L[f] - L0[f] for f in files])))
                if not np.isfinite(worst) or worst > L_ATOL:      # NaN must not pass
                    raise ValueError(f'{key} on {dom} at {dev} {snr}: L differs from the seed-42 record by up to {worst:.2e}')
                d = rmse_by_file(rec, 'D')
                v = np.array([d[f] for f in files], np.float64)
                if not np.all(np.isfinite(v)) or np.any(v <= 0):
                    raise ValueError(f'{key} on {dom} at {dev} {snr}: D has a non-finite or non-positive RMSE')
                sk = ('42o' if f42 == 'original' else '42r') if (net, s) == ('F', 42) else s
                logD[(net, sk, dom, dev, snr)] = np.log(v)
                c = {k: rec['provenance']['checkpoints']['regress'][k] for k in ('path', 'epoch', 'sha256')}
                if ck.setdefault(key, c) != c:
                    raise ValueError(f'{key}: records of different checkpoints ({ck[key]} vs {c})')
    shas = [c['sha256'] for c in ck.values()]
    if len(set(shas)) != len(shas):
        raise ValueError('two runs name the same checkpoint')
    files = files_of['F']
    for dev, snr in SETTINGS:
        for m in ('F', 'M'):
            bp = load(record_names(m, 'F', dev, snr)[1])
            if bp['setting']['sigma'] != load(seed_name('F', 'F', dev, snr, 43))['setting']['sigma'] or not set(files) <= set(bp['files']):
                raise ValueError(f'B+ of {m} on F at {dev} {snr} does not pair with the regressor records')
            v = np.array([rmse_by_file(bp, 'Bp')[f] for f in files], np.float64)
            if not np.all(np.isfinite(v)) or np.any(v <= 0):
                raise ValueError(f'B+ of {m} on F at {dev} {snr}: a non-finite or non-positive RMSE')
            Bp[(m, dev, snr)] = np.log(v)
    return logD, Bp, ck, files_of


def flower(logD, Bp, files, seeds, f42, df_seed_only=False):
    """F1-F4 and the reported contrasts on the flowers for one set of replicates (`seeds`, D_F's seed 42 = `f42`)."""
    sk = lambda net, s: ('42r' if f42 == 'rerun' else '42o') if (net, s) == ('F', 42) else s
    D = lambda net, s, snr: logD[(net, sk(net, s), 'F', 'device1', snr)]
    b = lambda snr: Bp[('M', 'device1', snr)] - Bp[('F', 'device1', snr)]
    con = dict(T=lambda s, q: D('M', s, q) - D('F', s, q), X1=lambda s, q: D('X', s, q) - D('F', s, q),
               Q2=lambda s, q: b(q) - (D('M', s, q) - D('F', s, q)), QX2=lambda s, q: b(q) - (D('X', s, q) - D('F', s, q)),
               S=lambda s, q: 2 * D('PF', s, q) - D('F', s, q) - D('M', s, q), C=lambda s, q: D('PF', s, q) - D('F', s, q),
               X=lambda s, q: D('M', s, q) - D('PF', s, q), XM=lambda s, q: D('X', s, q) - D('M', s, q))
    avg = {k: interval([np.mean([f(s, q) for q in SNRS], axis=0) for s in seeds], files, df_seed_only) for k, f in con.items()}
    cells = {k: {f'device1_{q}': interval([con[k](s, q) for s in seeds], files, df_seed_only) for q in SNRS} for k in ('T', 'X1')}
    q1 = {f'device1_{q}': dict(cells['T'][f'device1_{q}'], verdict=q1_cell(cells['T'][f'device1_{q}'])) for q in SNRS}
    qx1 = {f'device1_{q}': dict(cells['X1'][f'device1_{q}'], verdict=q1_cell(cells['X1'][f'device1_{q}'])) for q in SNRS}
    out = dict(
        F1=dict(T=dict(avg['T'], established=established(avg['T'])), X1=dict(avg['X1'], established=established(avg['X1']))),
        F2=dict(Q1=q1, Q1_answer=answer([v['verdict'] for v in q1.values()]), QX1=qx1, QX1_answer=answer([v['verdict'] for v in qx1.values()])),
        F3=dict(Q2=dict(avg['Q2'], verdict=widening(avg['Q2'])), QX2=dict(avg['QX2'], verdict=widening(avg['QX2']))),
        F4=dict(S=dict(avg['S'], verdict=split(avg['S'], avg['T'])[0], verdict_S_alone=split(avg['S'], avg['T'])[1],
                       T_established=established(avg['T'])), C=avg['C'], X=avg['X'],
                share=float(avg['C']['log'] / avg['T']['log']) if avg['T']['log'] != 0 else None),
        reported=dict(D_X_vs_D_M=avg['XM']), seeds=list(seeds), D_F_seed_42=f42)
    for q in ('Q2', 'QX2'):
        out['F3'][q]['seeds_needed'] = seeds_needed(avg[q])
        out['F3'][q]['sigma_B_star'] = sigma_b_star(avg[q])
    return out


def verdicts(r):
    return dict(T=r['F1']['T']['established'], X1=r['F1']['X1']['established'], Q1=r['F2']['Q1_answer'], QX1=r['F2']['QX1_answer'],
                Q2=r['F3']['Q2']['verdict'], QX2=r['F3']['QX2']['verdict'], S=r['F4']['S']['verdict'])


def _need_max(a, b):
    """The larger of two 'seeds needed' values (an int, '> 200' or 'none')."""
    rank = lambda v: (2, 0) if v == 'none' else ((1, 0) if isinstance(v, str) else (0, v))
    return max(a, b, key=rank)


def compare(load, new_seeds=NEW_SEEDS):
    seeds = OLD_SEEDS + tuple(new_seeds)
    logD, Bp, ck, files_of = load_all(load, seeds)
    files = files_of['F']
    res = dict(sets={}, two_seeds={}, df_k_minus_1={}, checkpoints=ck, k=len(seeds), seeds=list(seeds))
    for label, f42 in SETS.items():
        res['sets'][label] = flower(logD, Bp, files, seeds, f42)
        res['two_seeds'][label] = flower(logD, Bp, files, OLD_SEEDS, f42)
        cons = flower(logD, Bp, files, seeds, f42, df_seed_only=True)
        res['df_k_minus_1'][label] = dict(verdicts=verdicts(cons), result=cons)
    vp, vs = verdicts(res['sets']['primary']), verdicts(res['sets']['sensitivity'])
    res['settled'] = {k: dict(primary=vp[k], sensitivity=vs[k], settled=vp[k] == vs[k]) for k in vp}
    res['seeds_needed_max'] = {q: _need_max(res['sets']['primary']['F3'][q]['seeds_needed'], res['sets']['sensitivity']['F3'][q]['seeds_needed'])
                               for q in ('Q2', 'QX2')}

    # reported: each network's seed SD of its SNR-averaged mean log RMSE, on the flowers (and V for D_M, D_X)
    m = lambda net, s, dom: float(np.mean([logD[(net, s, dom, 'device1', q)] for q in SNRS]))
    sd = {}
    for net, doms in NETS.items():
        for dom in doms:
            runs = {('42r' if (net, s) == ('F', 42) else s): m(net, '42r' if (net, s) == ('F', 42) else s, dom) for s in seeds}
            if net == 'F':
                runs['42o'] = m('F', '42o', 'F')
            prim = [runs['42r' if (net, s) == ('F', 42) else s] for s in seeds]
            sd[f'{net}_on_{dom}'] = dict(sd=float(np.std(prim, ddof=1)), means={str(k): v for k, v in runs.items()})
            if net == 'F':
                sd['F_on_F']['sd_all_five'] = float(np.std(list(runs.values()), ddof=1))
    res['seed_sd'] = sd
    filesV = files_of['V']
    res['V_reported'] = dict(D_X_vs_D_M=interval([np.mean([logD[('X', s, 'V', 'device1', q)] - logD[('M', s, 'V', 'device1', q)]
                                                           for q in SNRS], axis=0) for s in seeds], filesV))

    # predictions (spec section 4), each a statement about named fields
    p, st = res['sets']['primary'], res['settled']
    q1 = p['F2']['Q1']
    flower_only = min(sd['F_on_F']['sd'], sd['PF_on_F']['sd'])
    joint = max(sd['M_on_F']['sd'], sd['X_on_F']['sd'])
    res['predictions'] = {
        '1': dict(predicted='primary: F1 T and X1 established', held=bool(p['F1']['T']['established'] and p['F1']['X1']['established'])),
        '2': dict(predicted="primary: Q1 flower answer 'no' with the 40 dB cell the only 'no' cell; QX1 flower answer 'undecided'",
                  held=bool(p['F2']['Q1_answer'] == 'no' and [k for k, v in q1.items() if v['verdict'] == 'no'] == ['device1_40']
                            and p['F2']['QX1_answer'] == 'undecided')),
        '3': dict(predicted="primary: Q2 and QX2 both 'diffusion gains' (QX2 a coin flip)",
                  held=bool(p['F3']['Q2']['verdict'] == 'diffusion gains' and p['F3']['QX2']['verdict'] == 'diffusion gains')),
        '4': dict(predicted="primary: F4 'both'", held=bool(p['F4']['S']['verdict'] == 'both')),
        '5': dict(predicted='settled: Q1 answer settled; X1 not settled; Q2 not settled (T not predicted)',
                  held=bool(st['Q1']['settled'] and not st['X1']['settled'] and not st['Q2']['settled'])),
        '6': dict(predicted='primary, flowers: both flower-only networks (D_F, D_F|P) have larger seed SDs than both joint ones (D_M, D_X)',
                  held=bool(flower_only > joint)),
    }
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'report__p3f_flower_seeds.json'))
    ap.add_argument('--new_seeds', type=int, nargs='+', default=list(NEW_SEEDS), help='44 45, or 44 45 46 47 for the optional extension')
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = compare(load, tuple(a.new_seeds))
    res.update(spec='docs/superpowers/specs/2026-12-19-flower-seeds-design.md', git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for label, r in res['sets'].items():
        f1, f3 = r['F1'], r['F3']
        print(f"{label:11s} T {f1['T']['ratio']:.3f} [{np.exp(f1['T']['lo']):.3f}, {np.exp(f1['T']['hi']):.3f}] est {f1['T']['established']} | "
              f"X1 {f1['X1']['ratio']:.3f} est {f1['X1']['established']} | Q1 {r['F2']['Q1_answer']} QX1 {r['F2']['QX1_answer']} | "
              f"Q2 {f3['Q2']['log']:+.3f} [{f3['Q2']['lo']:+.3f}, {f3['Q2']['hi']:+.3f}] {f3['Q2']['verdict']} | "
              f"QX2 {f3['QX2']['log']:+.3f} [{f3['QX2']['lo']:+.3f}, {f3['QX2']['hi']:+.3f}] {f3['QX2']['verdict']} | F4 {r['F4']['S']['verdict']}")
    print('settled:', {k: v['settled'] for k, v in res['settled'].items()}, '| seeds needed (max over sets):', res['seeds_needed_max'])
    print('df = k - 1 check:', {k: v['verdicts'] for k, v in res['df_k_minus_1'].items()})
    print('seed SD (flowers):', {k: round(v['sd'], 4) for k, v in res['seed_sd'].items()})
    print('predictions held:', {k: v['held'] for k, v in res['predictions'].items()}, '| wrote', a.out)


if __name__ == '__main__':
    main()
