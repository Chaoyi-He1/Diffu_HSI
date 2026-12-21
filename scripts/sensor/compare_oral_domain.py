"""Phase 4: the oral dataset (spec 2026-12-21 oral-dataset), analysis of the cross-validated records.

Networks: per fold f the oral specialists D_O and B_O with seeds 42-44 (part 1), and the joint networks of all three
datasets, D_X3 and B_M3, one run per fold with seed 42 + f (part 2). Each fold's oral test patches are cut from person
groups that no network of the fold saw. Every value is a log ratio of per-patch RMSEs, averaged over patches, then runs,
then folds; its interval counts the person groups (clustered SE over all folds' patches) and the variation between runs.

    python scripts/sensor/compare_oral_domain.py --part 1      # O1: which specialist is better on the oral images
    python scripts/sensor/compare_oral_domain.py --part 2      # O2-O5: one model for three datasets

Each report is written once.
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
from data_loader.warmstart_paths import RESULTS_ROOT, git_head  # noqa: E402
from scripts.paired_stats import cluster_se  # noqa: E402
from scripts.sensor import compare_flower_seeds as CFS  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, TOL, record_names  # noqa: E402

FOLDS, SEEDS = (0, 1, 2), (42, 43, 44)
NF, NS = len(FOLDS), len(SEEDS)
X_SEEDS = (42, 43, 44, 45, 46, 47)               # D_X, the two-dataset joint regressor (Phases 3e, seed repeat, flower seeds)
ZERO_D = dict(F=X_SEEDS, V=(42, 43), M=X_SEEDS, X=X_SEEDS)
ZERO_B = ('F', 'M')                              # the diffusion priors of Phase 3 / 3d, one run each
KEYS = [f'{d}_{s}' for d, s in SETTINGS]
MEAN = 'mean_of_4_snrs'
OVERFIT = 1.05                                   # B_O: monitoring loss at epoch 100 over its minimum (spec section 3)
SPEC = 'docs/superpowers/specs/2026-12-21-oral-dataset-design.md'
REPORTS = {1: 'report__p4_oral_specialists.json', 2: 'report__p4_three_datasets.json'}


def oral_run(net, f, s):
    return dict(D='regress_fam_l1', B='uncond_x0')[net] + f'_oral_f{f}_s{s}_b64'


def joint_run(net, f):
    return dict(D='regress_fam_l1_threesets_mixprior', B='uncond_x0_threesets')[net] + f'_f{f}_s{42 + f}_b64'


def spec_name(f, s, dev, snr, kind='main'):
    """The record of the oral specialists of fold f, seed s: kind 'main' holds L and D, 'Bp' holds B and B+."""
    return f'p4_O_f{f}_s{s}_{dev}_{snr}_{kind}'


def joint_name(f, dom, dev, snr, kind='main'):
    return f'p4_J_f{f}_on_{dom}_{dev}_{snr}_{kind}'


def zero_name(net, s, dev, snr, kind='main'):
    """A network that never saw an oral image, on the oral test patches of all folds."""
    return f'p4_Z_{net}_s{s}_{dev}_{snr}_{kind}'


# ----------------------------------------------------------------------------- estimates
def t_interval(r, se_cube, G, runs=()):
    """r with SE sqrt(se_cube^2 + sum of the run terms), its Welch-Satterthwaite df and the 95 % t interval. runs: the run
    terms as (variance of r, df)."""
    terms = [(se_cube ** 2, G - 1)] + [(float(v), df) for v, df in runs]
    var = sum(v for v, _ in terms)
    den = sum(v ** 2 / df for v, df in terms if v > 0)
    df = var ** 2 / den if den > 0 else float('inf')
    t = float(stats.t.ppf(0.975, df)) if np.isfinite(df) else 1.959963984540054
    se = float(np.sqrt(var))
    lo, hi = float(r - t * se), float(r + t * se)
    return dict(log=float(r), ratio=float(np.exp(r)), ratio_lo=float(np.exp(lo)), ratio_hi=float(np.exp(hi)), lo=lo, hi=hi, half_width=float(t * se),
                se=se, se_cube=float(se_cube), se_run=float(np.sqrt(var - terms[0][0])), df=float(df), n_clusters=G)


def run_variance(per_run):
    """Pooled variance between the runs of one fold: per_run [folds][seeds] of patch means -> (s^2, df)."""
    v = np.asarray(per_run, np.float64)
    return float(np.mean(v.var(axis=1, ddof=1))), v.shape[0] * (v.shape[1] - 1)


def nested(patch, files, runs=()):
    """patch: per fold, the run-averaged per-patch values; files: per fold, its patches. The estimate is the mean over folds
    (all folds hold equally many patches). fold_check: the interval from the SD of the three folds alone (2 df), not judged."""
    if len({len(p) for p in patch}) != 1 or [len(p) for p in patch] != [len(f) for f in files]:
        raise ValueError('every fold needs the same number of patches')
    d, fs = np.concatenate(patch), [x for f in files for x in f]
    se, G = cluster_se(d, fs)
    m = np.array([np.mean(p) for p in patch])
    h = float(stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m)))
    return dict(t_interval(d.mean(), se, G, runs), per_fold=m.tolist(), fold_check=[float(np.exp(m.mean() - h)), float(np.exp(m.mean() + h))])


def better(e):
    """O1 / O4: which of the two is more accurate; e is log(B+ / D). An interval on one side of 1 decides before the 5 % band."""
    if e['hi'] < 0:
        return 'diffusion'
    if e['lo'] > 0:
        return 'regression'
    return 'equal within 5 %' if e['lo'] > -TOL and e['hi'] < TOL else 'undecided'


def kept(e):
    """O2 / O5: does the wider model keep the narrower one's accuracy (5 % tolerance); e is log(wider / narrower)."""
    return 'yes' if e['hi'] <= TOL else 'no' if e['lo'] > TOL else 'undecided'


def trend(e):
    """O1b: e is log(B+ / D) at 20 dB minus at 60 dB."""
    return 'diffusion gains with noise' if e['hi'] < 0 else 'regression gains with noise' if e['lo'] > 0 else 'no detectable trend'


def outcome(v20, v60):
    """O1: the name of the pair of verdicts at 20 and 60 dB (spec section 4)."""
    if v20 == 'diffusion':
        return 'crossing' if v60 == 'regression' else 'flower-like'
    return 'HSI-Drive-like' if v60 == 'regression' else 'neither'


# ----------------------------------------------------------------------------- records
class Records:
    """log RMSE per patch by record; checks noise and patches, that a run is read from one checkpoint and that two runs are
    never the same checkpoint."""

    def __init__(self, load):
        self.load, self.ck, self.sigma, self.cov = load, {}, {}, {}

    def log(self, name, method, files, run, setting):
        r = self.load(name)
        if self.sigma.setdefault(setting, r['setting']['sigma']) != r['setting']['sigma']:
            raise ValueError(f'{name}: another noise level than the other records at {setting}')
        if not set(files) <= set(r['files']):
            raise ValueError(f'{name}: the record lacks test patches')
        flag = {'D': 'regress', 'Bp': 'uncond', 'B': 'uncond'}.get(method)
        if flag:
            c = r['provenance']['checkpoints'][flag]
            c = dict(run=os.path.basename(os.path.dirname(c['path'])), epoch=c['epoch'], sha256=c['sha256'])
            if self.ck.setdefault(run, c) != c:
                raise ValueError(f'{name}: {run} is read from two checkpoints')
            twin = [k for k, v in self.ck.items() if k != run and v['sha256'] == c['sha256']]
            if twin:
                raise ValueError(f'{name}: {run} and {twin[0]} are the same checkpoint')
        if method == 'Bp':
            self.cov[name] = {k: float(r['means']['Bp'][k]) for k in ('crps', 'cov90')}
        d = rmse_by_file(r, method)
        v = np.array([d[f] for f in files], np.float64)
        if not np.all(np.isfinite(v)) or np.any(v <= 0):
            raise ValueError(f'{name}: {method} has a non-finite or non-positive RMSE')
        return np.log(v)


def specialists(R, files):
    """{(method, dev, snr): [fold][seed] arrays [patches]} of the oral specialists (L is the same for every seed)."""
    out = {}
    for st in SETTINGS:
        for m, kind in (('D', 'main'), ('Bp', 'Bp'), ('L', 'main')):
            out[(m,) + st] = [[R.log(spec_name(f, s, *st, kind), m, files[f], f'{m}_O_f{f}_s{s}', st) for s in SEEDS] for f in FOLDS]
    return out


def with_mean(get):
    """[(key, value)] of get(setting) for the five settings and for the per-patch mean over the four device-1 SNRs; get gives
    nested lists of arrays."""
    def avg(xs):
        return [avg(list(t)) for t in zip(*xs)] if isinstance(xs[0], list) else np.mean(xs, axis=0)
    return [(k, get(st)) for k, st in zip(KEYS, SETTINGS)] + [(MEAN, avg([get(('device1', q)) for q in SNRS]))]


def minus(a, b):
    return [[x - y for x, y in zip(p, q)] for p, q in zip(a, b)]


def spec_term(per_run):
    """The run term of a mean over all specialist runs: s^2 / (folds x seeds)."""
    s2, df = run_variance([[x.mean() for x in p] for p in per_run])
    return s2 / (NF * NS), df


def over_seeds(e):
    return [np.mean(p, axis=0) for p in e]


def geo(v):
    return float(np.exp(np.mean([x.mean() for p in v for x in p])))


def sd_runs(v):
    return float(np.sqrt(run_variance([[x.mean() for x in p] for p in v])[0]))


# ----------------------------------------------------------------------------- part 1
def part1(load, files):
    R = Records(load)
    S = specialists(R, files)
    T = {m: dict(with_mean(lambda st, m=m: S[(m,) + st])) for m in ('L', 'D', 'Bp')}
    res = dict(O1={}, geometric_mean_rmse={}, sd_between_seeds={}, against_linear={}, per_run={})
    for key in KEYS + [MEAN]:
        L, D, B = (T[m][key] for m in ('L', 'D', 'Bp'))
        e = minus(B, D)
        o = nested(over_seeds(e), files, [spec_term(e)])
        res['O1'][key] = dict(o, verdict=better(o) if key != MEAN else 'reported only')
        res['per_run'][key] = [[float(x.mean()) for x in p] for p in e]
        res['geometric_mean_rmse'][key] = dict(L=geo(L), D=geo(D), Bp=geo(B))
        res['sd_between_seeds'][key] = dict(D=sd_runs(D), Bp=sd_runs(B))
        res['against_linear'][key] = {m: nested(over_seeds(minus(v, L)), files, [spec_term(minus(v, L))]) for m, v in (('D', D), ('Bp', B))}
    e = minus(minus(T['Bp']['device1_20'], T['D']['device1_20']), minus(T['Bp']['device1_60'], T['D']['device1_60']))
    o = nested(over_seeds(e), files, [spec_term(e)])
    res['O1b_trend_20_minus_60'] = dict(o, verdict=trend(o))
    res['O1_outcome'] = outcome(res['O1']['device1_20']['verdict'], res['O1']['device1_60']['verdict'])
    res['zero_shot'] = zero_shot(R, S, files)
    q, z, sd = res['O1'], res['zero_shot'], res['sd_between_seeds'][MEAN]
    res['predictions'] = {
        '1': 1.0 <= q['device1_60']['ratio'] <= 1.2 and 0.8 <= q['device1_20']['ratio'] <= 0.97 and res['O1b_trend_20_minus_60']['hi'] < 0,
        '2': q['device2_30']['verdict'] == 'diffusion' and q['device2_30']['ratio'] <= 0.85,
        '3': 0.02 <= sd['D'] <= 0.06 and sd['Bp'] <= 0.02,
        '4': min(v['ratio'] for v in z.values()) >= 1.5 and all(z[f'{m}_M_{k}']['ratio'] < z[f'{m}_F_{k}']['ratio'] for m in ('D', 'Bp') for k in KEYS)}
    return res, R


def zero_shot(R, S, files):
    """Reported only: log(network that never saw an oral image / oral specialist of the same method), mean over patches and runs."""
    out, allf = {}, [x for f in files for x in f]
    for st, key in zip(SETTINGS, KEYS):
        spec = {m: np.concatenate(over_seeds(S[(m,) + st])) for m in ('D', 'Bp')}
        for m, nets in (('D', ZERO_D), ('Bp', {n: (42,) for n in ZERO_B})):
            for net, seeds in nets.items():
                v = [R.log(zero_name(net, s, *st, 'main' if m == 'D' else 'Bp'), m, allf, f'{m}_{net}_s{s}', st) - spec[m] for s in seeds]
                se, _ = cluster_se(np.mean(v, axis=0), allf)
                out[f'{m}_{net}_{key}'] = dict(ratio=float(np.exp(np.mean(v))), se_cube=se, per_run=[float(np.exp(x.mean())) for x in v])
    return out


def overfit_check(runs_dir):
    """B_O keeps epoch 100: its monitoring loss there over the lowest one of the run (spec section 3); flagged above OVERFIT."""
    out = {}
    for f in FOLDS:
        for s in SEEDS:
            with open(os.path.join(runs_dir, oral_run('B', f, s), 'train_log.jsonl')) as h:
                v = {r['epoch']: r['val_loss'] for r in map(json.loads, filter(str.strip, h)) if r.get('val_loss') is not None}
            best = min(v, key=v.get)
            out[oral_run('B', f, s)] = dict(last=v[max(v)], best=v[best], best_epoch=best, ratio=v[max(v)] / v[best], flagged=bool(v[max(v)] > OVERFIT * v[best]))
    return out


# ----------------------------------------------------------------------------- part 2
def part2(load, files, files_of):
    """files_of: the test cubes of the flowers (F) and HSI-Drive (V)."""
    R = Records(load)
    S = specialists(R, files)
    T = {m: dict(with_mean(lambda st, m=m: S[(m,) + st])) for m in ('D', 'Bp')}
    J = {(m, dom): dict(with_mean(lambda st, m=m, dom=dom, kind=kind: [
        R.log(joint_name(f, dom, *st, kind), m, files[f] if dom == 'O' else files_of[dom], f'{m}_J_f{f}', st) for f in FOLDS]))
        for dom in ('O', 'F', 'V') for m, kind in (('D', 'main'), ('Bp', 'Bp'))}
    X = {dom: dict(with_mean(lambda st, dom=dom: [R.log(CFS.seed_name('X', dom, *st, s), 'D', files_of[dom], f'D_X_s{s}', st) for s in X_SEEDS]))
         for dom in ('F', 'V')}
    BM = {dom: dict(with_mean(lambda st, dom=dom: R.log(record_names('M', dom, *st)[1], 'Bp', files_of[dom], 'Bp_M', st))) for dom in ('F', 'V')}
    res = dict(O2={}, O3={}, O4={}, O5={}, sensitivity={}, sd_joint_runs={}, geometric_mean_rmse={}, reported_only={})

    def joint_term(get):
        """The run term of a mean over the three joint runs, s_J^2 / 3 with 2 df: s_J^2 is the variance between the three runs' means
        on the flower and on the HSI-Drive cubes (the same cubes for every run), averaged over the two."""
        return float(np.mean([np.var([get(dom, f).mean() for f in FOLDS], ddof=1) for dom in ('F', 'V')])) / NF, NF - 1
    for key in KEYS + [MEAN]:
        D, B = T['D'][key], T['Bp'][key]
        jd, jb = ({dom: J[(m, dom)][key] for dom in ('O', 'F', 'V')} for m in ('D', 'Bp'))
        ej = lambda dom, f: jb[dom][f] - jd[dom][f]
        for m, sp, jo in (('D', D, jd), ('Bp', B, jb)):
            term = joint_term(lambda dom, f: jo[dom][f])
            res['sd_joint_runs'][f'{m}_{key}'] = float(np.sqrt(term[0] * NF))
            o = nested([jo['O'][f] - np.mean(sp[f], axis=0) for f in FOLDS], files, [spec_term(sp), term])
            res['O2'][f'{m}_{key}'] = dict(o, verdict=kept(o) if key.startswith('device1') else 'reported only')
            for dom in ('O', 'F', 'V'):
                res['geometric_mean_rmse'][f'{m}_{dom}_{key}'] = float(np.exp(np.mean([x.mean() for x in jo[dom]])))
        es, term = minus(B, D), joint_term(ej)
        res['sd_joint_runs'][f'Bp_over_D_{key}'] = float(np.sqrt(term[0] * NF))
        borrowed = (spec_term(es)[0] * NS, spec_term(es)[1])     # sensitivity: joint runs vary as much as the specialists (s^2 / 3)
        d3 = [ej('O', f) - np.mean(es[f], axis=0) for f in FOLDS]
        o = nested(d3, files, [spec_term(es), term])
        res['O3'][key] = dict(o, verdict=CFS.widening(o) if key == MEAN else 'reported only')
        o4 = nested([ej('O', f) for f in FOLDS], files, [term])
        res['O4'][f'O_{key}'] = dict(o4, verdict=better(o4) if key != MEAN else 'reported only')
        for name, vals, runs, rule in ((f'O3_{key}', d3, [(spec_term(es)[0] + borrowed[0], borrowed[1])], CFS.widening),
                                       (f'O4_O_{key}', [ej('O', f) for f in FOLDS], [borrowed], better)):
            s = nested(vals, files, runs)
            res['sensitivity'][name] = dict(s, would_be=rule(s))
        for dom in ('F', 'V'):                   # the same test cubes in every fold: the folds' runs are three replicates
            o = CFS.interval([ej(dom, f) for f in FOLDS], files_of[dom])
            res['O4'][f'{dom}_{key}'] = dict(o, verdict=better(o) if key != MEAN else 'reported only')
            x, d = X[dom][key], jd[dom]          # O5: what the third dataset costs on the first two, 3 runs against 6
            se, G = cluster_se(np.mean(d, axis=0) - np.mean(x, axis=0), files_of[dom])
            v = lambda runs: float(np.var([r.mean() for r in runs], ddof=1))
            o = t_interval(float(np.mean(d) - np.mean(x)), se, G, [(v(d) / len(d), len(d) - 1), (v(x) / len(x), len(x) - 1)])
            res['O5'][f'{dom}_{key}'] = dict(o, verdict=kept(o) if key.startswith('device1') else 'reported only')
            s = CFS.interval([d[f] - x[f] for f in FOLDS], files_of[dom])
            res['sensitivity'][f'O5_paired_{dom}_{key}'] = dict(s, would_be=kept(s))
            b = [jb[dom][f] - BM[dom][key] for f in FOLDS]       # B_M has one run: no verdict
            se, _ = cluster_se(np.mean(b, axis=0), files_of[dom])
            res['reported_only'][f'Bp_J_over_Bp_M_{dom}_{key}'] = dict(ratio=float(np.exp(np.mean(b))), se_cube=se, per_run=[float(np.exp(y.mean())) for y in b])
    res['O2_answer'] = {m: CFS.answer([res['O2'][f'{m}_device1_{q}']['verdict'] for q in SNRS]) for m in ('D', 'Bp')}
    res['O5_answer'] = {dom: CFS.answer([res['O5'][f'{dom}_device1_{q}']['verdict'] for q in SNRS]) for dom in ('F', 'V')}
    res['predictions'] = {
        '5': 1.05 <= res['O2'][f'D_{MEAN}']['ratio'] <= 1.25 and 0.97 <= res['O2'][f'Bp_{MEAN}']['ratio'] <= 1.05,
        '6': 0.80 <= res['O3'][MEAN]['ratio'] <= 0.97,
        '7': all(0.95 <= res['O5'][f'{dom}_{MEAN}']['ratio'] <= 1.05 for dom in ('F', 'V'))}
    return res, R


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--part', type=int, choices=(1, 2), required=True)
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval')); ap.add_argument('--lists_dir', default=SENSOR_DIR)
    ap.add_argument('--runs_dir', default=os.path.join(RESULTS_ROOT, 'runs')); ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(SENSOR_DIR, REPORTS[a.part])
    if os.path.exists(out):
        raise FileExistsError(f'{out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    files = []
    for f in FOLDS:
        with open(os.path.join(a.lists_dir, f'lists_oral_f{f}.json')) as h:
            files.append(json.load(h)['test'])
    if a.part == 1:
        res, R = part1(load, files)
        res['overfit_check_B_O'] = overfit_check(a.runs_dir)
    else:
        files_of = {dom: load(CFS.seed_name('M', dom, 'device1', SNRS[0], 43))['files'] for dom in ('F', 'V')}
        res, R = part2(load, files, files_of)
    res.update(calibration_of_Bp=R.cov, checkpoints=R.ck, spec=SPEC, git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(out + '.tmp', out)
    show = lambda q, k, e: print(f"{q} {k:24s} {np.exp(e['log']):.3f} [{np.exp(e['lo']):.3f}, {np.exp(e['hi']):.3f}] {e['verdict']}")
    for q in ('O1', 'O2', 'O3', 'O4', 'O5'):
        for k, e in res.get(q, {}).items():
            show(q, k, e)
    if a.part == 1:
        show('O1b', '20 dB / 60 dB', res['O1b_trend_20_minus_60'])
    print({k: res[k] for k in ('O1_outcome', 'O2_answer', 'O5_answer', 'predictions') if k in res}, '| wrote', out)


if __name__ == '__main__':
    main()
