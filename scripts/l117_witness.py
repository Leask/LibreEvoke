"""Repeat strict A2 selection and separately enlarge each evidence pool."""

from contextlib import chdir
from pathlib import Path
import os
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l114_score import read
from l117_run import inputs
from l117_score import verified
from l117_steps import BLOCKS, SEEDS, evidence, partition, pools, proposal, strict, validate

RUN = Path('witness-v2')
NEW = list(range(11720, 11728))
ARMS = ('repeat', 'more_direction', 'more_evidence')
REPORT = 'd0208845809a8d9175fdde06ca9c8b322450a305b4e71d0b45992b95155255f8'


def config():
    files = ('l117_witness.py', 'l1-17-witness.md')
    return dict(report=REPORT, seeds=NEW, arms=list(ARMS),
                files={k: digest(Path(__file__).with_name(k)) for k in files})


def expand(db, bucket, seed, k):
    other = sorted(set(range(8)) - set(BLOCKS[k]))
    order = np.random.default_rng(seed * 100 + k).permutation(other)
    a, b = bucket[db['pairs'][:, 1:]].T
    for start in (0, 2):
        keep = np.zeros(8, bool)
        keep[order[start:start + 2]] = True
        keep[order[4:]] = True
        yield np.flatnonzero(keep[a] & keep[b])


def select(q, data, move, ix):
    validate(q, data['cap'], data['grid'], move)
    count, _, gain, loss = evidence(data, ix, move)
    step = strict(gain, loss)
    cross = ((gain != 0.) | (loss > 0.)).any(1)
    # No proposal, no evidence, no flip, veto, half, full.
    state = np.select([move[2] == 0., count == 0, ~cross], [0, 1, 2], default=3 + step)
    check(np.array_equal(state >= 4, step > 0), 'Invalid step')
    return np.column_stack([*move, state])


def actions(f, db, data, bucket, owner, seed, k):
    a1, a2, t = pools(db, bucket, owner, seed, k)
    x1, x2 = expand(db, bucket, seed, k)
    held = set(db['family'][db['edges'][owner == k, 2:]].ravel())
    for left, right, base in [(x1, a2, a1), (x2, a1, a2)]:
        check(np.isin(np.r_[base, t], left).all(), 'Dropped comparisons')
        families = db['family'][db['pairs'][left, 1:]]
        other = db['family'][db['pairs'][right, 1:]]
        check(not np.intersect1d(families, other).size, 'Roles overlap')
        check(held.isdisjoint(families.ravel()), 'B overlap')
    move = proposal(data, a1)
    return np.stack([select(f['q'], data, move, a2),
                     select(f['q'], data, proposal(data, x1), a2),
                     select(f['q'], data, move, x2)])


def parity(f, db, data):
    seed = SEEDS[0]
    bucket, owner = partition(db, seed)
    for k in range(len(BLOCKS)):
        a1, a2, _ = pools(db, bucket, owner, seed, k)
        out = select(f['q'], data, proposal(data, a1), a2)
        d = read(OUT / f'steps-{k}.npz')
        for i, key in enumerate(('up', 'down', 'size')):
            check(np.array_equal(d[key], out[:, i]), 'Proposal drift')
        check(np.array_equal(np.maximum(out[:, 3] - 3, 0), d['rule']), 'Rule drift')


def main():
    check(not RUN.exists(), 'Existing diagnostic')
    check(digest(OUT / 'report.json') == REPORT, 'Primary report')
    verified()
    f, db, data = inputs()
    parity(f, db, data)
    RUN.mkdir(mode=0o700)
    bind(RUN / 'lock.json', config())
    os.environ['CLEARML_CACHE_DIR'] = str(RUN.resolve() / 'cache' / 'clearml')
    from clearml import Task

    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.17 Witness replication',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False}, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    start = time.monotonic()
    files, metrics = {}, {}
    try:
        task.connect(config())
        for rep, seed in enumerate(NEW):
            bucket, owner = partition(db, seed)
            for k in range(len(BLOCKS)):
                i = rep * len(BLOCKS) + k
                d = actions(f, db, data, bucket, owner, seed, k)
                path = RUN / f'witness-{i}.npz'
                np.savez_compressed(path, moves=d, ix=np.flatnonzero(owner == k))
                files[path.name] = digest(path)
                for key, arm in zip(ARMS, d):
                    val = float((arm[:, 3] >= 4).mean())
                    metrics.setdefault('active-' + key, []).append(val)
                    task.get_logger().report_scalar('active', key, val, iteration=i)
            print(rep + 1, 'of', len(NEW), round(time.monotonic() - start, 1))
    finally:
        task.close()
    with chdir(RUN):
        trace = verify_trace(dict(losses=metrics))
    bind(RUN / 'selection.json', dict(files=files, trace=trace, metrics=metrics,
                                      lock=digest(RUN / 'lock.json'), seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
