"""Check that a training run's arguments equal a reference run's except for the keys a spec allows to differ (Phase 3e and the seed
repeat, specs 2026-12-19). Path-valued arguments are compared by their last component (the reference may have been trained on another
machine); an argument the older trainer did not have counts as empty. With --require_done the run must also have finished its whole
schedule: DONE holds num_epochs and there is no STOPPED (a wall-clock stop). Writes a small JSON on success and exits with an error
naming every other difference otherwise.

    python scripts/sensor/check_run_args.py --run <run dir> --ref <run dir> --allow prior sensor_config save_dir device --require_done --out <json>
"""
import argparse
import json
import os
import sys
import time

EMPTY = (None, '', [], 0, False)
ALWAYS = ('resume', 'dry_run_steps')            # how a launch was resumed, not what was trained


def norm(v):
    if v in EMPTY:
        return None
    if isinstance(v, str) and '/' in v:
        return os.path.basename(os.path.normpath(v))
    return v


def differences(run_args, ref_args, allow):
    skip = set(allow) | set(ALWAYS)
    out = {}
    for k in sorted(set(run_args) | set(ref_args)):
        if k in skip:
            continue
        a, b = norm(run_args.get(k)), norm(ref_args.get(k))
        if a != b:
            out[k] = dict(run=run_args.get(k), ref=ref_args.get(k))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True); ap.add_argument('--ref', required=True)
    ap.add_argument('--allow', nargs='*', default=[]); ap.add_argument('--out', required=True)
    ap.add_argument('--require_done', action='store_true')
    a = ap.parse_args(argv)
    load = lambda d: json.load(open(os.path.join(d, 'args.json')))
    run, ref = load(a.run), load(a.ref)
    if a.require_done:
        done = os.path.join(a.run, 'DONE')
        last = open(done).read().strip() if os.path.isfile(done) else None
        if last != str(run['num_epochs']) or os.path.exists(os.path.join(a.run, 'STOPPED')):
            sys.exit(f"{a.run} has not finished its schedule (DONE {last!r}, num_epochs {run['num_epochs']}, "
                     f"STOPPED {os.path.exists(os.path.join(a.run, 'STOPPED'))})")
    diff = differences(run, ref, a.allow)
    if diff:
        sys.exit(f'{a.run} differs from {a.ref} outside {a.allow}: {json.dumps(diff)}')
    allowed = {k: dict(run=run.get(k), ref=ref.get(k)) for k in a.allow if norm(run.get(k)) != norm(ref.get(k))}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + '.tmp', 'w') as f:
        json.dump(dict(run=os.path.basename(os.path.normpath(a.run)), ref=os.path.basename(os.path.normpath(a.ref)), allow=a.allow,
                       allowed_differences=allowed, checked=time.strftime('%Y-%m-%dT%H:%M:%S')), f, indent=1)
    os.replace(a.out + '.tmp', a.out)
    print(f'{a.run}: arguments equal {a.ref} outside {a.allow}')


if __name__ == '__main__':
    main()
