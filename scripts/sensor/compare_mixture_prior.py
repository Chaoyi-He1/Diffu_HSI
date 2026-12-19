"""Phase 3e (spec 2026-12-19 mixture-prior regressor): does a joint regressor centred on a mixture prior still lose to the
specialists, and does widening the data still favour the guided prior?

Reads, per domain and setting, the records of the specialists (D and B+), of the Phase 3d joint models (D_M on the pooled
Gaussian prior, B+_M) and of the mixture-prior joint regressor D_X, pairs them per cube and applies the pre-registered rules
to QX1 (D_X against the specialist), QX2 (the change of log(B+ / D) from the specialists to the joint models) and QX3
(B+_M against D_X per setting). Written once.

    python scripts/sensor/compare_mixture_prior.py
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import git_head  # noqa: E402
from scripts.sensor.compare_centre_control import N_BOOT, SEED, entry, share_interval  # noqa: E402
from scripts.sensor.compare_trained_regressor import rmse_by_file  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, SNRS, q1, record_names, sign  # noqa: E402

DOMAIN_INDEX = dict(F=0, V=1)                    # the mixture prior's component of each domain (make_mixture_prior.NAMES)
L_ATOL = 1e-4                                    # % of the range: L of D_X's record against the specialist's, per cube of weight 1
BOUND = dict(F=1.05, V=1.08)                     # prediction 1 (spec 6): D_X / D_specialist, geometric mean over the device-1 SNRs
SOFT = 1e-6                                      # an own weight in (SOFT, 1 - SOFT) counts as soft (spec 3 and 5)
TIE_OR_REG = ('tie', 'regression')
P4 = {('F', 60): TIE_OR_REG, ('F', 40): TIE_OR_REG, ('F', 30): ('diffusion',), ('F', 20): ('diffusion',),   # prediction 4: QX3 per
      ('V', 60): TIE_OR_REG, ('V', 40): TIE_OR_REG, ('V', 30): TIE_OR_REG, ('V', 20): ('diffusion',)}       # device-1 cell


def mixture_name(dom, dev, snr):
    return f'p3e_X_on_{dom}_{dev}_{snr}_main'


def weights_by_file(rec):
    """{file: [w_flower, w_drive]} of a mixture-prior record."""
    w = rec.get('mix_weights')
    if w is None or len(w) != len(rec['files']):
        raise ValueError(f"{rec['name']}: no mixture weights for its {len(rec['files'])} cubes")
    if [str(n) for n in rec['mix_names']] != ['flower', 'drive']:
        raise ValueError(f"{rec['name']}: mixture components {rec['mix_names']} are not ['flower', 'drive']")
    return dict(zip(rec['files'], w))


def compare(load):
    res = dict(cells={}, domains={}, means={}, weights={}, checkpoint=None)
    for dom in ('F', 'V'):
        files, per = None, {}
        for dev, snr in SETTINGS:
            (sm, sb), (mm, mb) = ([load(n) for n in record_names(m, dom, dev, snr)] for m in (dom, 'M'))
            xr = load(mixture_name(dom, dev, snr))
            recs = (sm, sb, mm, mb, xr)
            if len({r['setting']['sigma'] for r in recs}) != 1:
                raise ValueError(f'{dom} at {dev} {snr}: the records have different noise')
            files = files or xr['files']
            if any(r['files'] != files for r in (mm, mb, xr)) or not set(files) <= set(sm['files']) or not set(files) <= set(sb['files']):
                raise ValueError(f'{dom} at {dev} {snr}: the records are not of the same cubes')
            if xr.get('prior_kind') != 'cube_mixture':
                raise ValueError(f"{xr['name']}: not a mixture-prior record (prior_kind {xr.get('prior_kind')!r})")
            D = dict(spec=rmse_by_file(sm, 'D'), joint=rmse_by_file(mm, 'D'), mix=rmse_by_file(xr, 'D'))
            Bp = dict(spec=rmse_by_file(sb, 'Bp'), joint=rmse_by_file(mb, 'Bp'))
            L = dict(spec=rmse_by_file(sm, 'L'), joint=rmse_by_file(mm, 'L'), mix=rmse_by_file(xr, 'L'))
            w = weights_by_file(xr)
            own = np.array([w[f][DOMAIN_INDEX[dom]] for f in files])
            sure = [f for f, o in zip(files, own) if o == 1.0]
            worst = max((abs(L['mix'][f] - L['spec'][f]) for f in sure), default=0.0)
            if worst > L_ATOL:                   # weight 1 on the own component: the centre is the specialist's, so is L
                raise ValueError(f'{dom} at {dev} {snr}: L of D_X and of the specialist differ by up to {worst:.2e} on cubes of weight 1')
            lg = lambda a, b: np.log(np.array([a[f] / b[f] for f in files]))
            key = f'{dom}_{dev}_{snr}'
            qx1 = entry(lg(D['mix'], D['spec']), files)
            qx3 = entry(lg(Bp['joint'], D['mix']), files)
            wrong = own < 0.5
            res['cells'][key] = dict(
                QX1=dict(qx1, verdict=q1(qx1) if dev == 'device1' else 'reported only'),
                QX3=dict(qx3, verdict=sign(qx3, 'diffusion', 'regression', 'tie'),
                         joint_3d=entry(lg(Bp['joint'], D['joint']), files), specialist=entry(lg(Bp['spec'], D['spec']), files),
                         specialist_Bp_vs_D_X=entry(lg(Bp['spec'], D['mix']), files)),
                gain_over_joint=entry(lg(D['mix'], D['joint']), files),
                L_mix_vs_specialist=entry(lg(L['mix'], L['spec']), files), L_mix_vs_joint=entry(lg(L['mix'], L['joint']), files))
            res['weights'][key] = dict(n=len(files), n_own_weight_1=len(sure), n_wrong=int(wrong.sum()),
                                       n_soft=int(((own > SOFT) & (own < 1 - SOFT)).sum()), n_not_exact=int(((own > 0) & (own < 1)).sum()),
                                       min_own=float(own.min()),
                                       wrong_files=[f for f, b in zip(files, wrong) if b],
                                       QX1_on_wrong=float(lg(D['mix'], D['spec'])[wrong].mean()) if wrong.any() else None)
            res['means'][key] = dict(L_specialist=float(np.mean([L['spec'][f] for f in files])), L_joint=float(np.mean([L['joint'][f] for f in files])),
                                     L_mix=float(np.mean([L['mix'][f] for f in files])),
                                     **{f'D_{k}': float(np.mean([v[f] for f in files])) for k, v in D.items()},
                                     **{f'Bp_{k}': float(np.mean([v[f] for f in files])) for k, v in Bp.items()})
            if dev == 'device1':
                per[snr] = dict(x=lg(D['mix'], D['spec']), t=lg(D['joint'], D['spec']),
                                delta=lg(Bp['joint'], D['mix']) - lg(Bp['spec'], D['spec']))
            ck = {k: xr['provenance']['checkpoints']['regress'][k] for k in ('path', 'epoch', 'sha256')}
            if res['checkpoint'] not in (None, ck):
                raise ValueError(f'{key}: D_X records of different checkpoints ({res["checkpoint"]} vs {ck})')
            res['checkpoint'] = ck
        avg = {k: np.mean([per[s][k] for s in SNRS], axis=0) for k in ('x', 't', 'delta')}
        qx2 = entry(avg['delta'], files)
        remain = share_interval(avg['x'], avg['t'], files)
        qx1_dom = entry(avg['x'], files)
        v = [res['cells'][f'{dom}_device1_{s}']['QX1']['verdict'] for s in SNRS]
        res['domains'][dom] = dict(
            QX1=dict(qx1_dom, cells=v), QX2=dict(qx2, verdict=sign(qx2, 'diffusion gains', 'regression gains', 'no detectable change')),
            remaining_share=dict(remain, note='mean log(D_X / D_specialist) / mean log(D_M / D_specialist); 1 - this = share of the 3d loss recovered'),
            prediction_1=dict(bound=BOUND[dom], geometric_mean_ratio=qx1_dom['ratio'], held=bool(qx1_dom['ratio'] <= BOUND[dom])))
    v = [c['QX1']['verdict'] for k, c in res['cells'].items() if 'device1' in k]
    res['QX1_answer'] = 'no' if 'no' in v else 'yes' if all(x == 'yes' for x in v) else 'undecided'
    p4 = {f'{d}_device1_{s}': dict(predicted=list(want), verdict=res['cells'][f'{d}_device1_{s}']['QX3']['verdict']) for (d, s), want in P4.items()}
    res['predictions'] = {
        '1': dict(held=bool(all(res['domains'][d]['prediction_1']['held'] for d in 'FV'))),
        '2': dict(predicted='QX1 undecided (no cell no, not every cell yes)', held=bool(res['QX1_answer'] == 'undecided')),
        '3': dict(predicted='QX2 no detectable change on both domains',
                  held=bool(all(res['domains'][d]['QX2']['verdict'] == 'no detectable change' for d in 'FV'))),
        '4': dict(cells=p4, held=bool(all(c['verdict'] in c['predicted'] for c in p4.values())))}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--out', default=os.path.join(SENSOR_DIR, 'report__p3e_mixture_prior.json'))
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise FileExistsError(f'{a.out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(a.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = compare(load)
    res.update(spec='docs/superpowers/specs/2026-12-19-mixture-prior-regressor-design.md', git_head=git_head(),
               created=time.strftime('%Y-%m-%dT%H:%M:%S'), n_boot=N_BOOT, boot_seed=SEED)
    with open(a.out + '.tmp', 'w') as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    for k, c in res['cells'].items():
        m, wt = res['means'][k], res['weights'][k]
        print(f"{k:16s} D spec {m['D_spec']:6.3f} joint {m['D_joint']:6.3f} mix {m['D_mix']:6.3f} | QX1 {c['QX1']['ratio']:.3f} "
              f"(log {c['QX1']['log']:+.3f} +- {c['QX1']['se']:.3f}) {c['QX1']['verdict']:9s} | B+_M / D_X {c['QX3']['ratio']:.3f} "
              f"{c['QX3']['verdict']:10s} (3d {c['QX3']['joint_3d']['ratio']:.3f}) | wrong {wt['n_wrong']}/{wt['n']}")
    for dom, r in res['domains'].items():
        s = r['remaining_share']
        print(f"{dom}: QX1 {r['QX1']['ratio']:.3f} {r['QX1']['cells']} | QX2 {r['QX2']['ratio']:.3f} (log {r['QX2']['log']:+.3f} +- "
              f"{r['QX2']['se']:.3f}) {r['QX2']['verdict']} | remaining share {s['share']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}] | "
              f"prediction 1 held: {r['prediction_1']['held']}")
    print('QX1 answer:', res['QX1_answer'], '| predictions held:', {k: p['held'] for k, p in res['predictions'].items()}, '| wrote', a.out)


if __name__ == '__main__':
    main()
