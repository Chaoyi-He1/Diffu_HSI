"""Mirror running (or finished) training runs to Weights & Biases from their log files; the trainings are not touched.

Reads runs/<name>/run.log (`[epoch E] step S/N loss L lr R`, every 200 steps) and train_log.jsonl (one record per epoch)
and logs them at the global step, so the mirror can be stopped and started again at any time: the W&B run id is the run's
name, and steps W&B already has are skipped. Only metrics and training hyperparameters are sent: no file paths, host or
user names, git data, code, console output or system statistics. Needs `wandb login` once.

    python scripts/wandb_mirror.py --project Diffu_HSI --runs <name> [<name> ...] [--log <name>=<path of its console log>]
"""
import argparse
import json
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from data_loader.warmstart_paths import RESULTS_ROOT  # noqa: E402

STEP = re.compile(r'^\[epoch (\d+)\] step (\d+)/(\d+) loss ([-+.\deE]+|nan|inf) lr ([-+.\deE]+)')
CONFIG_KEYS = ('mode', 'd', 'base_channels', 'batch_size', 'num_epochs', 'lr', 'lrf', 'weight_decay', 'grad_clip', 'prediction_type',
               'loss_type', 'sensor_device', 'snr_gamma', 'seed', 'pixel_scenario', 'val_every', 'save_every')
EPOCH_KEYS = dict(loss='epoch/train_loss', val_loss='epoch/val_loss', lr='epoch/lr', grad_norm_mean='epoch/grad_norm_mean',
                  grad_norm_max='epoch/grad_norm_max', sec='epoch/seconds', elapsed_hours='epoch/elapsed_hours', peak_gb='epoch/peak_gb',
                  skipped_nonfinite='epoch/skipped_nonfinite', skipped_nonfinite_grad='epoch/skipped_nonfinite_grad')


def read_lines(path):
    """The complete lines of a file being written (a line without its newline is left for the next read)."""
    if not path or not os.path.exists(path):
        return []
    with open(path, errors='replace') as f:
        return f.read().split('\n')[:-1]


def events(run_dir, log=None):
    """[(global step, metrics)] sorted by step: step s (from 0) of epoch e at (e - 1) * n + s + 1, the record of epoch e at
    e * n, before every line of the next epoch. The console log is read first: an epoch's record is written before the next
    epoch's first line, so a step that is seen never overtakes a record that is not."""
    out, console = {}, read_lines(log or os.path.join(run_dir, 'run.log'))
    recs = [json.loads(l) for l in read_lines(os.path.join(run_dir, 'train_log.jsonl')) if l.strip()]
    for line in console:
        m = STEP.match(line)
        if m:
            e, s, n = int(m[1]), int(m[2]), int(m[3])
            out.setdefault((e - 1) * n + s + 1, {}).update({'train/loss': float(m[4]), 'train/lr': float(m[5]), 'epoch': e - 1 + s / n})
    for r in recs:
        row = {v: r[k] for k, v in EPOCH_KEYS.items() if r.get(k) is not None}
        row.update({f'epoch/{k}': v for k, v in r.items() if k.startswith('val_loss_') and v is not None})     # a joint run: every dataset's own
        vals = [q['val_loss'] for q in recs if q['epoch'] <= r['epoch'] and q.get('val_loss') is not None]
        if vals:
            row['epoch/best_val_loss'] = min(vals)
        out.setdefault(r['epoch'] * r['steps'], {}).update(row, epoch=r['epoch'])
    return sorted(out.items())


def config_of(run_dir):
    """The run's hyperparameters, without anything that names a path, host or account; data = the name of the file list or of the joint training."""
    with open(os.path.join(run_dir, 'args.json')) as f:
        a = json.load(f)
    a = a.get('args', a)
    cfg = {k: a[k] for k in CONFIG_KEYS if k in a and a[k] not in ('', None)}
    lists = os.path.basename(a.get('file_lists') or '')
    cfg['data'] = re.sub(r'^lists_|\.json$', '', lists or os.path.basename(a.get('joint') or '')) or 'flower'
    return cfg


def state(run_dir):
    """'done' | 'dead' (its pid is gone without a DONE file) | 'running'."""
    if os.path.exists(os.path.join(run_dir, 'DONE')):
        return 'done'
    pid = os.path.join(run_dir, 'pid')
    if os.path.exists(pid):
        try:
            with open(pid) as f:
                os.kill(int(f.read()), 0)
        except ProcessLookupError:
            return 'done' if os.path.exists(os.path.join(run_dir, 'DONE')) else 'dead'
        except PermissionError:
            pass
    return 'running'


class Mirror:
    def __init__(self, wandb, name, run_dir, log, args):
        self.name, self.run_dir, self.log, self.run, self.last, self.over = name, run_dir, log, None, -1, False
        self.wandb, self.args = wandb, args

    def open(self):
        w = self.wandb
        self.run = w.init(project=self.args.project, entity=self.args.entity, name=self.name, id=self.name, resume='allow',
                          reinit='create_new', config=config_of(self.run_dir), group=self.args.group, dir=self.args.dir,
                          mode=self.args.mode, job_type='train',
                          settings=w.Settings(console='off', save_code=False, disable_git=True, host='training', username='training',
                                              x_disable_stats=True, x_disable_meta=True, x_disable_machine_info=True, silent=True))
        self.last = int(getattr(self.run, 'step', 0) or 0) - 1      # a resumed run continues after the steps W&B has
        for k in ('train/*', 'epoch/*'):
            self.run.define_metric(k, step_metric='epoch')
        print(f"{time.strftime('%m-%d %H:%M')} {self.name}: {self.run.url or 'offline'} (continues after step {self.last})", flush=True)

    def tick(self):
        if self.over or not os.path.exists(os.path.join(self.run_dir, 'args.json')):
            return
        if self.run is None:
            self.open()
        st = state(self.run_dir)                 # before the read: what a finished run wrote last is then in the files
        for step, row in events(self.run_dir, self.log):
            if step > self.last:
                self.run.log(row, step=step); self.last = step
        if st != 'running':
            self.run.finish(exit_code=0 if st == 'done' else 1); self.over = True
            print(f"{time.strftime('%m-%d %H:%M')} {self.name}: {st} at step {self.last}", flush=True)


def get_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True, help='directory names under runs/; one that does not exist yet is waited for')
    ap.add_argument('--project', default='Diffu_HSI'); ap.add_argument('--entity', default=None); ap.add_argument('--group', default=None)
    ap.add_argument('--log', action='append', default=[], metavar='NAME=PATH', help="a run whose console log is not its run.log")
    ap.add_argument('--runs_dir', default=os.path.join(RESULTS_ROOT, 'runs'))
    ap.add_argument('--dir', required=True, help="where wandb keeps its local files (outside the repository)")
    ap.add_argument('--mode', choices=['online', 'offline'], default='online')
    ap.add_argument('--poll', type=float, default=60); ap.add_argument('--once', action='store_true', help='one pass, then stop')
    return ap


def main(argv=None, wandb=None):
    args = get_parser().parse_args(argv)
    if wandb is None:
        import wandb
    logs = dict(x.split('=', 1) for x in args.log)
    os.makedirs(args.dir, exist_ok=True)
    ms = [Mirror(wandb, n, os.path.join(args.runs_dir, n), logs.get(n), args) for n in args.runs]
    while True:
        for m in ms:
            m.tick()
        if args.once or all(m.over for m in ms):
            break
        time.sleep(args.poll)
    for m in ms:
        if m.run is not None and not m.over:
            m.run.finish()


if __name__ == '__main__':
    main()
