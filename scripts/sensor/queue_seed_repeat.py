"""The evaluation queue of the seed repeat (spec 2026-12-19 seed-repeat): waits for each seed-43 regressor and for D_F's rerun, checks
that the run finished its schedule and that its arguments equal its seed-42 run's outside seed, run directory and GPU, selects its
checkpoint by the lowest monitoring loss, writes its records on its domain(s) and, once every record and the Phase 3e report exist, the
report. Run it from a frozen export. The trainings are started with scripts/pilot/launch_run.sh.

    nohup python scripts/sensor/queue_seed_repeat.py --gpus 2 3 4 5 6 7 --log_dir <dir> &
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import PRIOR, RESULTS_ROOT  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor.compare_seed_repeat import NETS, RERUN, seed_name  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, record_names  # noqa: E402
from scripts.sensor.queue_mixture_prior import args_check_job  # noqa: E402

PRIORS = dict(R1=('config.json', PRIOR), drive=('config_drive.json', os.path.join(RESULTS_ROOT, 'linear_prior_drive.npz')),
              pooled=('config_flower_drive.json', os.path.join(RESULTS_ROOT, 'linear_prior_flower_drive.npz')),
              mix=('config_flower_drive_mix.json', os.path.join(RESULTS_ROOT, 'linear_prior_mix_flower_drive.npz')))
SEED_RUNS = dict(F=('regress_fam_l1_s43_b64', 'R1'), V=('regress_fam_l1_drive_s43_b64', 'drive'),
            M=('regress_fam_l1_flowerdrive_s43_b64', 'pooled'), PF=('regress_fam_l1_flower_pooledprior_s43_b64', 'pooled'),
            PV=('regress_fam_l1_drive_pooledprior_s43_b64', 'pooled'), X=('regress_fam_l1_flowerdrive_mixprior_s43_b64', 'mix'),
            Fr=('regress_fam_l1_flower_rerun_b64', 'R1'))     # D_F's seed-42 recipe on this machine (spec 2)
SEED42_RUNS = dict(F='regress_fam_b64', V='regress_fam_l1_drive_b64', M='regress_fam_l1_flowerdrive_b64',
                   PF='regress_fam_l1_flower_pooledprior_b64', PV='regress_fam_l1_drive_pooledprior_b64',
                   X='regress_fam_l1_flowerdrive_mixprior_b64')
ALLOW = ('seed', 'save_dir', 'device')          # spec section 2: everything else as the seed-42 run
SEED42_RUNS[RERUN] = 'regress_fam_b64'


def prior_args(which):
    cfg, prior = PRIORS[which]
    return ['--sensor_config', os.path.join(SENSOR_DIR, cfg), '--prior', prior]


def jobs():
    J, seed42, checks = [], [], []
    for net, doms in list(NETS.items()) + [(RERUN, ('F',))]:
        r, pr = SEED_RUNS[net]
        chk = args_check_job(r, SEED42_RUNS[net], ALLOW)
        checks.append(chk)
        for dom in doms:
            sub = ['--subset', 'ddpm'] if dom == 'F' else ['--file_lists', os.path.join(SENSOR_DIR, 'lists_drive.json')]
            for dev, snr in SETTINGS:
                n = seed_name(net, dom, dev, snr, 43)
                if net != RERUN:
                    seed42.append(Q.rec(seed_name(net, dom, dev, snr, 42)))
                J.append(dict(name=n, needs=[os.path.join(Q.run(r), 'DONE'), chk['out']], out=Q.rec(n),
                              cmd=lambda g, n=n, r=r, pr=pr, dev=dev, snr=snr, sub=sub: ['scripts/sensor/sd_eval.py', '--name', n, '--sensor_device', dev,
                                                                                       '--snr_db', str(snr), *prior_args(pr), *sub, '--methods', 'L', 'D',
                                                                                       '--regress', Q.ckpt(r, Q.best(r))]))
    bp = [Q.rec(record_names(m, d, dev, snr)[1]) for d in ('F', 'V') for m in (d, 'M') for dev, snr in SETTINGS]
    p3e = os.path.join(SENSOR_DIR, 'report__p3e_mixture_prior.json')      # D_X's seed-42 records passed their integrity check
    J.append(dict(name='report_seed_repeat', needs=[j['out'] for j in J] + seed42 + bp + [p3e], gpu=False,
                  out=os.path.join(SENSOR_DIR, 'report__p3s_seed_repeat.json'), cmd=lambda g: ['scripts/sensor/compare_seed_repeat.py']))
    return checks + J


def main(argv=None):
    a = Q.get_parser(__doc__).parse_args(argv)
    if a.list:
        return Q.list_jobs(jobs())
    Q.run_queue(jobs(), a.gpus, a.log_dir, a.poll)


if __name__ == '__main__':
    main()
