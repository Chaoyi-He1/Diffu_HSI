"""The evaluation queue of the Phase 3d centre control (spec 2026-12-17 two-dataset, section 8): waits for the two control
regressors, selects their checkpoints by the lowest monitoring loss, writes the ten records and the report. Run it from a
frozen export.

    nohup python scripts/sensor/queue_centre_control.py --gpus 4 5 6 7 --log_dir <dir> &
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import RESULTS_ROOT  # noqa: E402
from scripts.sensor import queue_phase3cd as Q  # noqa: E402
from scripts.sensor.compare_centre_control import control_name  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS  # noqa: E402

CONTROL = dict(F='regress_fam_l1_flower_pooledprior_b64', V='regress_fam_l1_drive_pooledprior_b64')
POOLED = ['--sensor_config', os.path.join(SENSOR_DIR, 'config_flower_drive.json'), '--prior', os.path.join(RESULTS_ROOT, 'linear_prior_flower_drive.npz')]


def jobs():
    J = []
    for dom, r in CONTROL.items():
        sub = ['--subset', 'ddpm'] if dom == 'F' else ['--file_lists', os.path.join(SENSOR_DIR, 'lists_drive.json')]
        for dev, snr in SETTINGS:
            n = control_name(dom, dev, snr)
            J.append(dict(name=n, needs=[os.path.join(Q.run(r), 'DONE')], out=Q.rec(n),
                          cmd=lambda g, n=n, r=r, dev=dev, snr=snr, sub=sub: ['scripts/sensor/sd_eval.py', '--name', n, '--sensor_device', dev, '--snr_db',
                                                                              str(snr), *POOLED, *sub, '--methods', 'L', 'D', '--regress', Q.ckpt(r, Q.best(r))]))
    J.append(dict(name='report_centre_control', needs=[j['out'] for j in J], gpu=False, out=os.path.join(SENSOR_DIR, 'report__p3d_centre_control.json'),
                  cmd=lambda g: ['scripts/sensor/compare_centre_control.py']))
    return J


def main(argv=None):
    a = Q.get_parser(__doc__).parse_args(argv)
    if a.list:
        return Q.list_jobs(jobs())
    Q.run_queue(jobs(), a.gpus, a.log_dir, a.poll)


if __name__ == '__main__':
    main()
