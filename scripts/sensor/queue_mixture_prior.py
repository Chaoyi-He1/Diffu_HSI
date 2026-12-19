"""The evaluation queue of Phase 3e (spec 2026-12-19 mixture-prior regressor): waits for the mixture-prior joint regressor,
checks that its arguments equal D_M's outside prior, config, run directory and GPU, selects its checkpoint by the lowest
monitoring loss, writes the ten records, the report and the monitoring diagnostic. Run it from a frozen export.

    nohup python scripts/sensor/queue_mixture_prior.py --gpus 4 5 6 7 --log_dir <dir> &
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import RESULTS_ROOT  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor.compare_mixture_prior import mixture_name  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS  # noqa: E402

RUN = 'regress_fam_l1_flowerdrive_mixprior_b64'
REF = 'regress_fam_l1_flowerdrive_b64'          # D_M: spec section 4, only these arguments may differ
ALLOW = ('prior', 'sensor_config', 'save_dir', 'device')
MIX = ['--sensor_config', os.path.join(SENSOR_DIR, 'config_flower_drive_mix.json'),
       '--prior', os.path.join(RESULTS_ROOT, 'linear_prior_mix_flower_drive.npz')]


def args_check_job(run_name, ref, allow):
    """A CPU job that refuses (and so blocks the records) a run whose arguments differ from ref's outside `allow`. Its output lies
    outside the runs folder, so a failed check ends the queue (run_queue stops when what is left waits for a failed job)."""
    out = os.path.join(RESULTS_ROOT, 'args_checks', run_name + '.json')
    return dict(name=f'args_{run_name}', needs=[os.path.join(Q.run(run_name), 'DONE')], out=out, gpu=False,
                cmd=lambda g: ['scripts/sensor/check_run_args.py', '--run', Q.run(run_name), '--ref', Q.run(ref), '--allow', *allow,
                               '--require_done', '--out', out])


def jobs(run_name=RUN):
    chk = args_check_job(run_name, REF, ALLOW)
    J = [chk]
    for dom in ('F', 'V'):
        sub = ['--subset', 'ddpm'] if dom == 'F' else ['--file_lists', os.path.join(SENSOR_DIR, 'lists_drive.json')]
        for dev, snr in SETTINGS:
            n = mixture_name(dom, dev, snr)
            J.append(dict(name=n, needs=[os.path.join(Q.run(run_name), 'DONE'), chk['out']], out=Q.rec(n),
                          cmd=lambda g, n=n, dev=dev, snr=snr, sub=sub: ['scripts/sensor/sd_eval.py', '--name', n, '--sensor_device', dev,
                                                                         '--snr_db', str(snr), *MIX, *sub, '--methods', 'L', 'D',
                                                                         '--regress', Q.ckpt(run_name, Q.best(run_name))]))
    J.append(dict(name='report_mixture_prior', needs=[j['out'] for j in J[1:]], gpu=False,
                  out=os.path.join(SENSOR_DIR, 'report__p3e_mixture_prior.json'), cmd=lambda g: ['scripts/sensor/compare_mixture_prior.py']))
    J.append(dict(name='diag_monitoring', needs=[os.path.join(Q.run(run_name), 'DONE'), chk['out']],     # reported only, monitoring cubes
                  out=os.path.join(SENSOR_DIR, 'diag__p3e_monitoring.json'), cmd=lambda g: ['scripts/sensor/diag_mixture_monitoring.py']))
    return J


def main(argv=None):
    a = Q.get_parser(__doc__).parse_args(argv)
    if a.list:
        return Q.list_jobs(jobs())
    Q.run_queue(jobs(), a.gpus, a.log_dir, a.poll)


if __name__ == '__main__':
    main()
