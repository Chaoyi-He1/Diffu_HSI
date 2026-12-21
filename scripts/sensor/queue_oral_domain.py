"""The training and evaluation queue of Phase 4 (spec 2026-12-21 oral-dataset). Part 1: the oral specialists D_O and B_O of three
folds and three seeds, their kernels and records, the records of the earlier networks on the oral patches, and the first report.
Part 2: the joint networks D_X3 and B_M3 of all three datasets, one run per fold, their kernels and records, and the second report.
Every run's arguments are checked against its Phase 3d counterpart before its records are written. A job starts when its inputs
exist and a GPU of the pool has no compute process of anybody; a job whose output exists is skipped. Run it from a frozen export.

    nohup python scripts/sensor/queue_oral_domain.py --gpus 2 3 4 5 6 7 --log_dir <dir> &
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import RESULTS_ROOT  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor.compare_flower_seeds import seed_name  # noqa: E402
from scripts.sensor.compare_oral_domain import (FOLDS, REPORTS, SEEDS, X_SEEDS, ZERO_B, ZERO_D, joint_name, joint_run,  # noqa: E402
                                                oral_run, spec_name, zero_name)
from scripts.sensor.compare_two_domains import SETTINGS, record_names  # noqa: E402
from scripts.sensor.queue_flower_seeds import RUN as SEED_RUN  # noqa: E402
from scripts.sensor.queue_mixture_prior import args_check_job  # noqa: E402
from scripts.sensor.queue_seed_repeat import SEED_RUNS, prior_args  # noqa: E402

S = lambda *p: os.path.join(SENSOR_DIR, *p)
SCHEDULE = ['--ds', '1', '--base_channels', '64', '--batch_size', '8', '--num_workers', '8', '--num_epochs', '100', '--max_hours', '24',
            '--keep_epochs', '25', '50', '100', '--resume', 'auto']
NET = dict(D=['--mode', 'regress_fam', '--prediction_type', 'direct', '--loss_type', 'l1', '--val_every', '1', '--save_every', '1',
              '--keep_last', '100'],
           B=['--mode', 'uncond', '--prediction_type', 'x0', '--loss_type', 'l1', '--val_every', '5', '--save_every', '10'])
ALLOW = ('seed', 'prior', 'sensor_config', 'file_lists', 'save_dir', 'device')
D42 = dict(F='regress_fam_l1_flower_rerun_b64', V='regress_fam_l1_drive_b64', M='regress_fam_l1_flowerdrive_b64',
           X='regress_fam_l1_flowerdrive_mixprior_b64')     # the seed-42 runs (F: the rerun on this machine)


def domain(tag):
    """The --sensor_config / --prior pair of a domain tag (make_oral_domain.py)."""
    return ['--sensor_config', S(f'config_{tag}.json'), '--prior', os.path.join(RESULTS_ROOT, f'linear_prior_{tag}.npz')]


def earlier_d_run(net, s):
    """The run directory of an earlier regressor: seed 42, 43 (seed repeat) or 44-47 (flower seeds)."""
    return D42[net] if s == 42 else SEED_RUNS[net][0] if s == 43 else SEED_RUN[net].format(s=s)


def train_job(run, net, seed, tag, lists):
    return dict(name=f'train_{run}', needs=domain(tag)[1::2] + [S(lists)], out=os.path.join(Q.run(run), 'DONE'), train=True,
                cmd=lambda g: ['main_2d_residual_fsdp.py', *NET[net], *SCHEDULE, '--seed', str(seed), *domain(tag), '--file_lists', S(lists),
                               '--save_dir', Q.run(run)])


def d_job(name, run, dom_args, sub, dev, snr, needs):
    return dict(name=name, needs=needs, out=Q.rec(name),
                cmd=lambda g: ['scripts/sensor/sd_eval.py', '--name', name, '--sensor_device', dev, '--snr_db', str(snr), *dom_args, *sub,
                               '--methods', 'L', 'D', '--regress', Q.ckpt(run, Q.best(run))])


def b_job(name, run, dom_args, sub, dev, snr, kernel, needs):
    return dict(name=name, needs=needs + [kernel], out=Q.rec(name),
                cmd=lambda g: ['scripts/sensor/sd_eval.py', '--name', name, '--sensor_device', dev, '--snr_db', str(snr), *dom_args, *sub,
                               '--methods', 'B', 'Bp', '--uncond', Q.ckpt(run, 100), '--b_kernel', kernel])


def kernel_job(run, tag, needs):
    out = S(f'b_kernel_{run}.npz')
    return dict(name=f'kernel_{run}', needs=needs, out=out,
                cmd=lambda g: ['scripts/sensor/fit_b_kernel.py', '--uncond', Q.ckpt(run, 100), '--out', out, *domain(tag), '--file_lists',
                               S(f'lists_{tag}.json')])


def jobs(parts=(1, 2)):
    done = lambda r: os.path.join(Q.run(r), 'DONE')
    checks, J1, J2, train2 = [], [], [], []
    train1 = [train_job(oral_run(n, f, s), n, s, f'oral_f{f}', f'lists_oral_f{f}.json') for s in SEEDS for f in FOLDS for n in ('D', 'B')]
    for f in FOLDS:                              # part 1
        sub = ['--file_lists', S(f'lists_oral_f{f}.json')]
        for s in SEEDS:
            d, b = oral_run('D', f, s), oral_run('B', f, s)
            cd, cb = args_check_job(d, 'regress_fam_l1_drive_b64', ALLOW), args_check_job(b, 'uncond_x0_drive_b64', ALLOW)
            k = kernel_job(b, f'oral_f{f}', [done(b), cb['out']])
            checks += [cd, cb]; J1.append(k)
            for st in SETTINGS:
                J1.append(d_job(spec_name(f, s, *st), d, domain(f'oral_f{f}'), sub, *st, [done(d), cd['out']]))
                J1.append(b_job(spec_name(f, s, *st, 'Bp'), b, domain(f'oral_f{f}'), sub, *st, k['out'], [done(b), cb['out']]))
    sub, built = ['--file_lists', S('lists_oral_test.json')], [S('lists_oral_test.json')]      # the builder writes this list last
    for st in SETTINGS:                          # networks that never saw an oral image
        for net, seeds in ZERO_D.items():
            for s in seeds:
                r = earlier_d_run(net, s)
                J1.append(d_job(zero_name(net, s, *st), r, prior_args(SEED_RUNS[net][1]), sub, *st, [done(r)] + built))
        for net in ZERO_B:
            r, k = Q.MODELS[net][1], S(Q.MODELS[net][3])
            J1.append(b_job(zero_name(net, 42, *st, 'Bp'), r, Q.domain_args(net), sub, *st, k, built))
    J1.append(dict(name='report_part1', needs=[j['out'] for j in J1], gpu=False, out=S(REPORTS[1]),
                   cmd=lambda g: ['scripts/sensor/compare_oral_domain.py', '--part', '1']))
    old = [Q.rec(seed_name('X', dom, *st, s)) for dom in ('F', 'V') for st in SETTINGS for s in X_SEEDS] + \
          [Q.rec(record_names('M', dom, *st)[1]) for dom in ('F', 'V') for st in SETTINGS]
    for f in FOLDS:                              # part 2
        tag, mix = f'flower_drive_oral_f{f}', f'mix_flower_drive_oral_f{f}'
        d, b = joint_run('D', f), joint_run('B', f)
        train2 += [train_job(d, 'D', 42 + f, mix, f'lists_{tag}.json'), train_job(b, 'B', 42 + f, tag, f'lists_{tag}.json')]
        cd = args_check_job(d, 'regress_fam_l1_flowerdrive_mixprior_b64', ALLOW)
        cb = args_check_job(b, 'uncond_x0_flowerdrive_b64', ALLOW)
        k = kernel_job(b, tag, [done(b), cb['out']])
        checks += [cd, cb]; J2.append(k)
        for dom in ('O', 'F', 'V'):
            sub = dict(O=['--file_lists', S(f'lists_oral_f{f}.json')], F=['--subset', 'ddpm'], V=['--file_lists', S('lists_drive.json')])[dom]
            for st in SETTINGS:
                J2.append(d_job(joint_name(f, dom, *st), d, domain(mix), sub, *st, [done(d), cd['out']]))
                J2.append(b_job(joint_name(f, dom, *st, 'Bp'), b, domain(tag), sub, *st, k['out'], [done(b), cb['out']]))
    J2.append(dict(name='report_part2', needs=[j['out'] for j in J2] + [j['out'] for j in J1 if j['name'].startswith('p4_O_')] + old,
                   gpu=False, out=S(REPORTS[2]), cmd=lambda g: ['scripts/sensor/compare_oral_domain.py', '--part', '2']))
    out = checks
    if 1 in parts:
        out = out + train1 + J1
    if 2 in parts:
        out = out + train2 + J2
    names = {j['name'] for j in train1 * (1 in parts) + train2 * (2 in parts)}
    return [j for j in out if not j['name'].startswith('args_') or 'train_' + j['name'][5:] in names]


def main(argv=None):
    ap = Q.get_parser(__doc__)
    ap.add_argument('--parts', type=int, nargs='+', choices=(1, 2), default=[1, 2])
    a = ap.parse_args(argv)
    if a.list:
        return Q.list_jobs(jobs(tuple(a.parts)))
    Q.run_queue(jobs(tuple(a.parts)), a.gpus, a.log_dir, a.poll)


if __name__ == '__main__':
    main()
