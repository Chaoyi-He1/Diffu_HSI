"""The queue of the spatial-baseline spec (2026-12-21). Part a: W's records on the test cubes and the first report. Part b: the four
regressors D_W trained around W, the frequency kernels of the two diffusion priors, the pilot on the calibration cubes with the gate,
the repaired networks' records on the test cubes and the second report. Run it from a frozen export, after both spatial priors exist.

    nohup python scripts/sensor/queue_spatial_baseline.py --gpus 2 3 4 5 6 7 --log_dir <dir> [--parts a b] &
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor import spatial_records as N  # noqa: E402
from scripts.sensor.compare_spatial_baseline import REPORTS  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS  # noqa: E402
from scripts.sensor.queue_mixture_prior import args_check_job  # noqa: E402
from scripts.sensor.queue_oral_domain import earlier_d_run  # noqa: E402

EV = 'scripts/sensor/sd_eval.py'
REF = dict(F='regress_fam_l1_flower_rerun_b64', V='regress_fam_l1_drive_b64')      # D_F's rerun on this machine, D_V
ALLOW = ('seed', 'prior', 'sensor_config', 'save_dir', 'device')
SCHEDULE = ['--mode', 'regress_fam', '--prediction_type', 'direct', '--loss_type', 'l1', '--ds', '1', '--base_channels', '64', '--batch_size', '8',
            '--num_workers', '8', '--num_epochs', '100', '--max_hours', '24', '--val_every', '1', '--save_every', '1', '--keep_last', '100',
            '--keep_epochs', '25', '50', '100', '--resume', 'auto']


def pair(cp):
    return ['--sensor_config', cp[0], '--prior', cp[1]]


def cubes(dom):
    return ['--subset', 'ddpm'] if dom == 'F' else ['--file_lists', N.LISTS[dom]]


def jobs(parts=('a', 'b')):
    done = lambda r: os.path.join(Q.run(r), 'DONE')
    A, T, B = [], [], []

    def w(name, prior, dom, extra):
        A.append(dict(name=name, needs=list(N.spatial(prior)), out=Q.rec(name), cmd=lambda g: [EV, '--name', name, *pair(N.spatial(prior)), *cubes(dom), '--methods', 'L', *extra]))
    for prior in N.DOMS:
        for dom in N.DOMS:
            for dev, snr in SETTINGS:
                w(N.w_name(prior, dom, dev, snr), prior, dom, ['--sensor_device', dev, '--snr_db', str(snr)])
    for dev, snr in N.SNAPSHOTS:
        w(N.w_snapshot(dev, snr), 'F', 'F', ['--sensor_device', dev, '--snr_db', str(snr), '--mode', 'snapshot'])
        for s in N.DF_SEEDS:                     # ruling 2: the regressor's six seeds in snapshot mode
            n, r = N.d_snapshot(s, dev, snr), earlier_d_run('F', s)
            A.append(dict(name=n, needs=[done(r)], out=Q.rec(n), cmd=lambda g, n=n, r=r, dev=dev, snr=snr: [
                EV, '--name', n, *pair(N.LINEAR['F']), *cubes('F'), '--sensor_device', dev, '--snr_db', str(snr), '--mode', 'snapshot', '--methods', 'L', 'D',
                '--regress', Q.ckpt(r, Q.best(r))]))
    for n in N.CLOSED + N.PIXELS:
        w(N.w_scenario(n), 'F', 'F', ['--scenario', n])
    A.append(dict(name='report_a', needs=[j['out'] for j in A], gpu=False, out=os.path.join(SENSOR_DIR, REPORTS['a']),
                  cmd=lambda g: ['scripts/sensor/compare_spatial_baseline.py', '--part', 'a']))
    for s in N.DW_SEEDS:                         # part b: the trainings, before any evaluation of part b
        for dom in N.DOMS:
            r, cp = N.dw_run(dom, s), N.spatial(dom)
            T.append(dict(name=f'train_{r}', needs=list(cp), out=done(r), train=True,
                          cmd=lambda g, r=r, s=s, cp=cp, dom=dom: ['main_2d_residual_fsdp.py', *SCHEDULE, '--seed', str(s), *pair(cp), '--save_dir', Q.run(r),
                                                                  *([] if N.LISTS[dom] is None else ['--file_lists', N.LISTS[dom]])]))
            T.append(args_check_job(r, REF[dom], ALLOW))
    kernels = []
    for dom in N.DOMS:
        up = Q.ckpt(N.UNCOND[dom], 100)
        for dev, snr in SETTINGS:
            k, d = N.kernel_file(dom, dev, snr), N.kernel_file(dom, dev, snr, 'draws')
            kernels += [k, d]
            B.append(dict(name=f'kernel_{dom}_{dev}_{snr}', needs=[up], out=k,
                          cmd=lambda g, k=k, d=d, dom=dom, dev=dev, snr=snr, up=up: ['scripts/sensor/fit_frequency_kernel.py', '--uncond', up, '--out', k, '--draws_out', d,
                                                                                     *pair(N.LINEAR[dom]), '--sensor_device', dev, '--snr_db', str(snr),
                                                                                     *([] if N.LISTS[dom] is None else ['--file_lists', N.LISTS[dom]])]))
    trained = [j['out'] for j in T]
    pilot = os.path.join(SENSOR_DIR, 'diag__w1_pilot.json')
    B.append(dict(name='pilot', needs=kernels + trained, out=pilot, cmd=lambda g: ['scripts/sensor/pilot_spatial_repair.py']))
    recs = []
    for dom in N.DOMS:
        for dev, snr in SETTINGS:
            at = ['--sensor_device', dev, '--snr_db', str(snr), *cubes(dom)]
            for s in N.DW_SEEDS:
                n, r = N.dw_name(dom, s, dev, snr), N.dw_run(dom, s)
                recs.append(dict(name=n, needs=[pilot], out=Q.rec(n), cmd=lambda g, n=n, r=r, at=at, dom=dom: [
                    EV, '--name', n, *pair(N.spatial(dom)), *at, '--methods', 'L', 'D', '--regress', Q.ckpt(r, Q.best(r))]))
            n = N.bf_name(dom, dev, snr)
            recs.append(dict(name=n, needs=[pilot], out=Q.rec(n), cmd=lambda g, n=n, at=at, dom=dom, dev=dev, snr=snr: [
                EV, '--name', n, *pair(N.LINEAR[dom]), *at, '--methods', 'B', 'Bf', '--uncond', Q.ckpt(N.UNCOND[dom], 100), '--f_kernel', N.kernel_file(dom, dev, snr)]))
    B += recs
    B.append(dict(name='report_b', needs=[j['out'] for j in recs] + [os.path.join(SENSOR_DIR, REPORTS['a'])], gpu=False,
                  out=os.path.join(SENSOR_DIR, REPORTS['b']), cmd=lambda g: ['scripts/sensor/compare_spatial_baseline.py', '--part', 'b']))
    return A * ('a' in parts) + (T + B) * ('b' in parts)


def main(argv=None):
    ap = Q.get_parser(__doc__)
    ap.add_argument('--parts', nargs='+', choices=('a', 'b'), default=['a', 'b'])
    a = ap.parse_args(argv)
    if a.list:
        return Q.list_jobs(jobs(tuple(a.parts)))
    Q.run_queue(jobs(tuple(a.parts)), a.gpus, a.log_dir, a.poll)


if __name__ == '__main__':
    main()
