"""The evaluation queue of spec 2026-12-19 flower-seeds: waits for each seed-44 / seed-45 regressor, checks that the run finished its
schedule and that its arguments equal its seed-43 run's outside seed, run directory and GPU, selects its checkpoint by the lowest
monitoring loss, writes its records on its domain(s) and, once every record exists, the report. Run it from a frozen export, and
start it only after every run has DONE (spec section 2), so it cannot take a GPU that a training is about to use. The trainings are
started with scripts/pilot/launch_run.sh.

    nohup python scripts/sensor/queue_flower_seeds.py --gpus 2 3 4 5 6 7 --log_dir <dir> &
    (optional extension, spec section 2: add --new_seeds 44 45 46 47)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor.compare_flower_seeds import NETS, NEW_SEEDS, OLD_SEEDS, seed_name  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, record_names  # noqa: E402
from scripts.sensor.queue_mixture_prior import args_check_job  # noqa: E402
from scripts.sensor.queue_seed_repeat import SEED_RUNS, prior_args  # noqa: E402

RUN = dict(F='regress_fam_l1_s{s}_b64', PF='regress_fam_l1_flower_pooledprior_s{s}_b64', M='regress_fam_l1_flowerdrive_s{s}_b64',
           X='regress_fam_l1_flowerdrive_mixprior_s{s}_b64')
ALLOW = ('seed', 'save_dir', 'device')          # spec section 2: everything else as the seed-43 run


def jobs(new_seeds=NEW_SEEDS):
    J, checks = [], []
    for net, doms in NETS.items():
        ref, pr = SEED_RUNS[net]                 # the seed-43 run and its prior
        for s in new_seeds:
            r = RUN[net].format(s=s)
            chk = args_check_job(r, ref, ALLOW)
            checks.append(chk)
            for dom in doms:
                sub = ['--subset', 'ddpm'] if dom == 'F' else ['--file_lists', os.path.join(SENSOR_DIR, 'lists_drive.json')]
                for dev, snr in SETTINGS:
                    n = seed_name(net, dom, dev, snr, s)
                    J.append(dict(name=n, needs=[os.path.join(Q.run(r), 'DONE'), chk['out']], out=Q.rec(n),
                                  cmd=lambda g, n=n, r=r, pr=pr, dev=dev, snr=snr, sub=sub: ['scripts/sensor/sd_eval.py', '--name', n, '--sensor_device', dev,
                                                                                           '--snr_db', str(snr), *prior_args(pr), *sub, '--methods', 'L', 'D',
                                                                                           '--regress', Q.ckpt(r, Q.best(r))]))
    old = sorted({Q.rec(seed_name(net, dom, dev, snr, s, f42)) for net, doms in NETS.items() for dom in doms for dev, snr in SETTINGS
                  for s in OLD_SEEDS for f42 in ('rerun', 'original')})
    bp = [Q.rec(record_names(m, 'F', dev, snr)[1]) for m in ('F', 'M') for dev, snr in SETTINGS]
    J.append(dict(name='report_flower_seeds', needs=[j['out'] for j in J] + old + bp, gpu=False,
                  out=os.path.join(SENSOR_DIR, 'report__p3f_flower_seeds.json'),
                  cmd=lambda g: ['scripts/sensor/compare_flower_seeds.py', '--new_seeds', *map(str, new_seeds)]))
    return checks + J


def main(argv=None):
    ap = Q.get_parser(__doc__)
    ap.add_argument('--new_seeds', type=int, nargs='+', default=list(NEW_SEEDS))
    a = ap.parse_args(argv)
    if a.list:
        return Q.list_jobs(jobs(tuple(a.new_seeds)))
    Q.run_queue(jobs(tuple(a.new_seeds)), a.gpus, a.log_dir, a.poll)


if __name__ == '__main__':
    main()
