"""Phase 3c: regressors trained for a down-sampling setting (DT) against the guided prior B+ (spec 2026-12-17 §3).

Reads, per setting, the records g_<setting>_DT.json (DT and L_interp_plain), g_<setting>_B.json (B, Bp) and
g_<setting>_main.json (the zero-shot D), pairs them by file on B's test cubes, and applies the pre-registered rule with
the source-image-clustered SE. Written once: an existing report is refused.

    python scripts/sensor/compare_trained_regressor.py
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
from scripts.paired_stats import cluster_se  # noqa: E402

SETTINGS = ('stride_4_60', 'stride_8_60', 'stride_4_30')
PREDICTED = {'stride_4_60': (2.0, 2.4), 'stride_8_60': (4.2, 4.6), 'stride_4_30': (2.9, 3.7)}      # spec §4


def rmse_by_file(rec, method):
    d = rec['per_cube'][method]
    v = d['rmse_pct'] if 'rmse_pct' in d else d['mean_rmse_pct']
    if len(v) != len(rec['files']):
        raise ValueError(f"{rec['name']}: {len(v)} {method} values for {len(rec['files'])} files")
    return dict(zip(rec['files'], v))


def paired(a, b, files):
    """mean(a - b) over files with its clustered SE, the ratio of means and how many cubes a wins."""
    d = np.array([a[f] - b[f] for f in files])
    se, G = cluster_se(d, files)
    return dict(diff=float(d.mean()), se=se, n_images=G, ratio=float(np.mean([a[f] for f in files]) / np.mean([b[f] for f in files])),
                wins=int((d < 0).sum()), n=len(files))


def decide(p):
    """Spec §3, for p = DT - B+: 'regression' / 'diffusion' / 'tie' at two clustered SE."""
    if p['diff'] + 2 * p['se'] < 0:
        return 'regression'
    return 'diffusion' if p['diff'] - 2 * p['se'] > 0 else 'tie'


def compare(setting, dt_rec, b_rec, main_rec):
    shas = {r['setting']['scenario_sha'] for r in (dt_rec, b_rec, main_rec)}
    sig = {r['setting']['sigma'] for r in (dt_rec, b_rec, main_rec)}
    if len(shas) != 1 or len(sig) != 1:
        raise ValueError(f'{setting}: the records are of different settings (scenario_sha {shas}, sigma {sig})')
    files = b_rec['files']
    m = dict(DT=rmse_by_file(dt_rec, 'DT'), L_interp_plain=rmse_by_file(dt_rec, 'L_interp_plain'), D=rmse_by_file(main_rec, 'D'),
             B=rmse_by_file(b_rec, 'B'), Bp=rmse_by_file(b_rec, 'Bp'))
    p = paired(m['DT'], m['Bp'], files)
    mean = {k: float(np.mean([v[f] for f in files])) for k, v in m.items()}
    lo, hi = PREDICTED[setting]
    return dict(means=mean, means_gate={k: float(np.mean(list(m[k].values()))) for k in ('DT', 'L_interp_plain', 'D')},
                DT_vs_Bp=p, DT_vs_interp=paired(m['DT'], m['L_interp_plain'], files), better=decide(p),
                predicted_range=[lo, hi], in_predicted_range=bool(lo <= mean['DT'] <= hi),
                DT_checkpoint={k: dt_rec['provenance']['checkpoints']['regress_px'][k] for k in ('path', 'epoch', 'sha256')})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--eval_dir', default=os.path.join(SENSOR_DIR, 'eval'))
    ap.add_argument('--suffix', default='DT', help='record suffix of the trained regressor (DT; DT_ep100 for the control)')
    ap.add_argument('--out', default=None, help='default: <sensor dir>/report__p3c_downsample_<suffix>.json')
    args = ap.parse_args(argv)
    out = args.out or os.path.join(SENSOR_DIR, f'report__p3c_downsample_{args.suffix}.json')
    if os.path.exists(out):
        raise FileExistsError(f'{out} exists; the report is taken once')

    def load(name):
        with open(os.path.join(args.eval_dir, name + '.json')) as f:
            return json.load(f)
    res = {s: compare(s, load(f'g_{s}_{args.suffix}'), load(f'g_{s}_B'), load(f'g_{s}_main')) for s in SETTINGS}
    rec = dict(spec='docs/superpowers/specs/2026-12-17-noisy-downsampling-trained-regressor-design.md', suffix=args.suffix,
               rule='DT - B+ on the B record\'s cubes; regression if diff + 2 SE_cluster < 0, diffusion if diff - 2 SE_cluster > 0, else tie',
               settings=res, git_head=git_head(), created=time.strftime('%Y-%m-%dT%H:%M:%S'))
    with open(out + '.tmp', 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(out + '.tmp', out)
    for s, r in res.items():
        p, q, m = r['DT_vs_Bp'], r['DT_vs_interp'], r['means']
        print(f"{s}: DT {m['DT']:.3f}  B+ {m['Bp']:.3f}  interp {m['L_interp_plain']:.3f}  zero-shot D {m['D']:.3f} | "
              f"DT - B+ {p['diff']:+.3f} +- {p['se']:.3f} (ratio {p['ratio']:.3f}, {p['wins']}/{p['n']} cubes) -> {r['better']} | "
              f"DT - interp {q['diff']:+.3f} +- {q['se']:.3f} | predicted {r['predicted_range']} {'in' if r['in_predicted_range'] else 'OUT'}")
    print('wrote', out)


if __name__ == '__main__':
    main()
