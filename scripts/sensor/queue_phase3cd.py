"""The evaluation queue of Phases 3c and 3d: waits for the training runs, selects D's checkpoints by the pre-registered rule
(lowest monitoring loss), trains the last prior, fits the kernels, writes every record and the two reports. Run it from the
frozen export. A job starts when its inputs exist and a GPU of the pool has no compute process of anybody; a job whose
output exists is skipped, a failed job is not retried (its log says why).

    nohup python scripts/sensor/queue_phase3cd.py --gpus 2 3 4 5 6 7 --log_dir <dir> &
"""
import argparse
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from data_loader.sensor_config import SENSOR_DIR  # noqa: E402
from data_loader.warmstart_paths import PRIOR, RESULTS_ROOT  # noqa: E402
from scripts.sensor.compare_trained_regressor import SETTINGS as STRIDES  # noqa: E402
from scripts.sensor.compare_two_domains import SETTINGS, record_names  # noqa: E402
from scripts.uq.select_epoch import select_epoch  # noqa: E402

RUNS, EVAL = os.path.join(RESULTS_ROOT, 'runs'), os.path.join(SENSOR_DIR, 'eval')
run = lambda n: os.path.join(RUNS, n)
ckpt = lambda n, e: os.path.join(RUNS, n, f'checkpoint_epoch_{e}.pth')
rec = lambda n: os.path.join(EVAL, n + '.json')
MODELS = dict(                                   # D run, B run, domain suffix of the config / prior, kernel
    F=('regress_fam_b64', 'uncond_x0_b64', '', 'b_kernel.npz'),
    V=('regress_fam_l1_drive_b64', 'uncond_x0_drive_b64', '_drive', 'b_kernel_drive.npz'),
    M=('regress_fam_l1_flowerdrive_b64', 'uncond_x0_flowerdrive_b64', '_flower_drive', 'b_kernel_flower_drive.npz'))


def domain_args(m):
    s = MODELS[m][2]
    prior = os.path.join(RESULTS_ROOT, f'linear_prior{s}.npz') if s else PRIOR
    return ['--sensor_config', os.path.join(SENSOR_DIR, f'config{s}.json'), '--prior', prior]


def best(name):
    return 85 if name == 'regress_fam_b64' else select_epoch(run(name))['epoch']


def jobs():
    """[dict(name, needs, out, cmd(gpu), gpu)]; cmd is built only once the inputs exist (the epoch is selected then)."""
    ev = ['scripts/sensor/sd_eval.py']
    done = lambda n: os.path.join(run(n), 'DONE')
    J = [dict(name='train_B_V', needs=[], out=done(MODELS['V'][1]), train=True,
              cmd=lambda g: ['main_2d_residual_fsdp.py', '--mode', 'uncond', '--ds', '1', '--base_channels', '64', '--batch_size', '8',
                             '--num_workers', '8', '--num_epochs', '100', '--max_hours', '24', '--save_every', '10', '--keep_epochs', '25', '50',
                             '100', '--val_every', '5', '--prediction_type', 'x0', '--loss_type', 'l1', *domain_args('V'), '--file_lists',
                             os.path.join(SENSOR_DIR, 'lists_drive.json'), '--save_dir', run(MODELS['V'][1]), '--resume', 'auto'])]
    for s in STRIDES:                            # Phase 3c
        r = f'regress_fam_l1_{s}_b64'
        for suf, ep in (('DT', None), ('DT_ep100', 100)):
            J.append(dict(name=f'g_{s}_{suf}', needs=[done(r)], out=rec(f'g_{s}_{suf}'),
                          cmd=lambda g, s=s, r=r, suf=suf, ep=ep: ev + ['--name', f'g_{s}_{suf}', '--scenario', s, '--subset', 'gate', '--methods',
                                                                        'L_interp_plain', 'DT', '--regress_px', ckpt(r, ep or best(r))]))
    for suf in ('DT', 'DT_ep100'):
        J.append(dict(name=f'report_3c_{suf}', needs=[rec(f'g_{s}_{suf}') for s in STRIDES], gpu=False,
                      out=os.path.join(SENSOR_DIR, f'report__p3c_downsample_{suf}.json'),
                      cmd=lambda g, suf=suf: ['scripts/sensor/compare_trained_regressor.py', '--suffix', suf]))
    for m in ('V', 'M'):                         # Phase 3d
        d, b, s, k = MODELS[m]
        J.append(dict(name=f'kernel_{m}', needs=[done(b)], out=os.path.join(SENSOR_DIR, k),
                      cmd=lambda g, m=m, b=b, s=s, k=k: ['scripts/sensor/fit_b_kernel.py', '--uncond', ckpt(b, 100), '--out', os.path.join(SENSOR_DIR, k),
                                                         *domain_args(m), '--file_lists', os.path.join(SENSOR_DIR, f'lists{s}.json')]))
    everything = []
    for dom in ('F', 'V'):
        sub = ['--subset', 'ddpm'] if dom == 'F' else ['--file_lists', os.path.join(SENSOR_DIR, 'lists_drive.json')]
        for dev, snr in SETTINGS:
            for m in (dom, 'M') + (('F',) if dom == 'V' else ()):
                main_n, bp_n = record_names(m, dom, dev, snr)
                everything += [rec(main_n), rec(bp_n)]
                if m == dom == 'F':
                    continue                     # Phase 3 / 3b records
                d, b, _, k = MODELS[m]
                com = ['--sensor_device', dev, '--snr_db', str(snr), *domain_args(m), *sub]
                J.append(dict(name=main_n, needs=[done(d)], out=rec(main_n),
                              cmd=lambda g, n=main_n, d=d, com=com: ev + ['--name', n, *com, '--methods', 'L', 'D', '--regress', ckpt(d, best(d))]))
                J.append(dict(name=bp_n, needs=[done(b), os.path.join(SENSOR_DIR, k)], out=rec(bp_n),
                              cmd=lambda g, n=bp_n, b=b, k=k, com=com: ev + ['--name', n, *com, '--methods', 'B', 'Bp', '--uncond', ckpt(b, 100),
                                                                             '--b_kernel', os.path.join(SENSOR_DIR, k)]))
    J.append(dict(name='report_3d', needs=everything, gpu=False, out=os.path.join(SENSOR_DIR, 'report__p3d_two_domains.json'),
                  cmd=lambda g: ['scripts/sensor/compare_two_domains.py']))
    return J


def pids_on(gpu):
    """The compute processes on the GPU, None if it cannot be asked."""
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader', f'--id={gpu}'], capture_output=True, text=True)
    return {int(p) for p in out.stdout.split()} if out.returncode == 0 else None


def free(gpu, mine=()):
    """No compute process on the GPU except those with a pid in `mine`."""
    p = pids_on(gpu)
    return p is not None and p <= set(mine)


def list_jobs(todo):
    for j in todo:
        print(j['name'], 'done' if os.path.exists(j['out']) else 'ready' if all(map(os.path.exists, j['needs'])) else 'waiting')


def alive(pid_file, name):
    """True if the process a training's pid file names still runs that training (its command line holds the run's name)."""
    try:
        with open(pid_file) as f:
            pid = int(f.read())
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return name.encode() in f.read()
    except (OSError, ValueError):
        return False


def pid_of(j):
    """The pid of a training job that is alive, whoever started it, or None."""
    d = os.path.dirname(j['out']); path = os.path.join(d, 'pid')
    if not alive(path, os.path.basename(d)):
        return None
    with open(path) as f:
        return int(f.read())


def blocked(todo, dead):
    """The jobs of todo that can never start: a missing input is the output of a failed job (dead: outputs) or of a blocked one."""
    dead, out = set(dead), []
    while True:
        new = [j for j in todo if j not in out and any(n in dead and not os.path.exists(n) for n in j['needs'])]
        if not new:
            return out
        out += new; dead |= {j['out'] for j in new}


def run_queue(todo, gpus, log_dir, poll=60, per_gpu=1, alone=False):
    """Run the jobs whose output does not exist yet; returns the names of the failed ones. A failed training (train=True) is started
    once more (it resumes from its last checkpoint); its pid file keeps a restarted queue from starting it while it is alive. per_gpu: how many of its own jobs share a GPU; one with
    a process of anybody else gets no new job. A training of its list that an earlier queue started and that is still alive counts as its own.
    Jobs with small=True may take one place more than per_gpu, and are started once more when they fail without having written anything. alone: nothing is waited for that no
    job of the list can make (the queues of Phase 3 wait on purpose for each other's trainings)."""
    os.makedirs(log_dir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    running, failed, dead, todo = [], [], set(), [j for j in todo if not os.path.exists(j['out'])]
    say = lambda m: print(time.strftime('%m-%d %H:%M:%S'), m, flush=True)
    while todo or running:
        for j in list(running):
            if j['proc'].poll() is not None:
                running.remove(j)
                ok = j['proc'].returncode == 0 and os.path.exists(j['out'])
                say(f"{'finished' if ok else 'FAILED'} {j['name']} (exit {j['proc'].returncode})")
                if not ok and (j.get('train') or j.get('small') and not os.path.exists(j['out'])) and j['tries'] < 2:
                    todo.insert(0, j); say(f"{j['name']} will be started once more")
                elif not ok:
                    failed.append(j['name']); dead.add(j['out'])
        for j in list(todo):
            if os.path.exists(j['out']):         # made meanwhile, e.g. by a training an earlier queue had started
                todo.remove(j); say(f"{j['name']} is already done")
                continue
            if not all(map(os.path.exists, j['needs'])):
                continue
            pid_file = os.path.join(os.path.dirname(j['out']), 'pid') if j.get('train') else None
            if pid_file and pid_of(j) is not None:
                continue
            g = None
            if j.get('gpu', True):
                before = {pid_of(q) for q in todo if q.get('train')} - {None}; mine = before | {r['proc'].pid for r in running}
                load = {x: len((pids_on(x) or set()) & before) + sum(r['g'] == x for r in running) for x in gpus}
                g = next((x for x in sorted(gpus, key=load.get) if load[x] < per_gpu + bool(j.get('small')) and free(x, mine)), None)
                if g is None:
                    continue
            cmd = [sys.executable] + j['cmd'](g) + ([] if g is None else ['--device', f'cuda:{g}'])
            log = open(os.path.join(log_dir, j['name'] + '.log'), 'a')
            j.update(g=g, tries=j.get('tries', 0) + 1, proc=subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT))
            if pid_file:
                os.makedirs(os.path.dirname(pid_file), exist_ok=True)
                with open(pid_file, 'w') as f:
                    f.write(str(j['proc'].pid))
            todo.remove(j); running.append(j); say(f"started {j['name']} on {'the CPU' if g is None else f'GPU {g}'} (pid {j['proc'].pid})")
        if not running and failed and not any(all(map(os.path.exists, j['needs'])) for j in todo) and \
                all(any(not os.path.exists(n) and RUNS not in n for n in j['needs']) for j in todo):
            break                                # what is left waits for a failed job
        if not running and todo and len(blocked(todo, dead)) == len(todo):
            break                                # the same when the failed job was one of this queue's own trainings
        if alone and not running and todo and not any(all(map(os.path.exists, j['needs'])) or (j.get('train') and pid_of(j) is not None) for j in todo):
            break
        time.sleep(poll)
    say(f"queue ended; failed: {failed or 'none'}; not run: {[j['name'] for j in todo] or 'none'}")
    return failed


def get_parser(doc):
    ap = argparse.ArgumentParser(description=doc.split('\n')[0])
    ap.add_argument('--gpus', type=int, nargs='+', required=True); ap.add_argument('--log_dir', required=True)
    ap.add_argument('--poll', type=float, default=60); ap.add_argument('--list', action='store_true', help='print the jobs and exit')
    return ap


def main(argv=None):
    a = get_parser(__doc__).parse_args(argv)
    if a.list:
        return list_jobs(jobs())
    run_queue(jobs(), a.gpus, a.log_dir, a.poll)


if __name__ == '__main__':
    main()
