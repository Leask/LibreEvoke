"""Seal repeated sign fits, matched endpoint replacements and witnesses."""

from contextlib import chdir
from pathlib import Path
import os
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l117_steps import partition, pools
from l117_witness import expand
from l118_run import BLOCKS, inputs
from l118_score import verified
from l118_sign import observe, select, states

NEW = list(range(11820, 11828))
RUN = Path('identity')
REPORT = '5d87a81697c8841fa94585e53d00b53270eb1bae096654229d637e37f604f49e'


def config():
    names = ('l1-18-identity.md', 'l118_repeat.py')
    return dict(report=REPORT, seeds=NEW,
                files={k: digest(Path(__file__).with_name(k)) for k in names})


def neighbors(q, cap, move):
    up, down, mass = move
    idx = np.arange(len(q))
    legal = (cap >= mass[:, None]) & (mass[:, None] > 0.)
    legal[idx, up] = legal[idx, down] = False
    log = np.log(q)

    def nearest(endpoint):
        gap = abs(log - log[idx, endpoint, None])
        return np.where(legal, gap, np.inf).argmin(1)

    one = legal.any(1)
    a = np.where(one, nearest(up), up)
    b = np.where(one, nearest(down), down)
    legal[idx, a] = False
    two = legal.any(1)
    c = np.where(two, a, up)
    d = np.where(two, nearest(down), down)
    return np.stack([a, b, c, d])


def extra(f, db, data, seed, k, bucket, owner):
    split = list(pools(db, bucket, owner, seed, k))
    q = f['q']
    d = select(data, q, split, f['block'], seed * 100 + k)
    move = d['up'], d['down'], d['mass']
    d['near'] = neighbors(q, data['cap'], move)
    _, merged = expand(db, bucket, seed, k)
    check(np.isin(np.r_[split[1], split[2]], merged).all(), 'Merged pool')
    used = db['family'][db['pairs'][merged, 1:]]
    left = db['family'][db['pairs'][split[0], 1:]]
    right = db['family'][db['edges'][owner == k, 2:]]
    check(not np.intersect1d(used, np.concatenate([left, right])).size, 'Overlap')
    for name, ix in [('confirm', split[2]), ('merged', merged)]:
        other = observe(data, ix, move)
        d[name] = states(data, d['mass'], other)
        d[name + '_sign'] = 1 + (other['u'] < other['v'])
    return d


def main():
    check(not RUN.exists(), 'Existing repeat')
    check(digest(OUT / 'report.json') == REPORT, 'Primary drift')
    verified()
    f, db, data = inputs()
    RUN.mkdir(mode=0o700)
    bind(RUN / 'lock.json', config())
    os.environ['CLEARML_CACHE_DIR'] = str(RUN.resolve() / 'cache' / 'clearml')
    from clearml import Task

    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.18 Witness and endpoint replication',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False}, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    metrics, files = {}, {}
    start = time.monotonic()
    try:
        task.connect(config())
        for r, seed in enumerate(NEW):
            bucket, owner = partition(db, seed)
            for k in range(len(BLOCKS)):
                i = r * len(BLOCKS) + k
                d = extra(f, db, data, seed, k, bucket, owner)
                path = RUN / f'sign-{i}.npz'
                np.savez_compressed(path, ix=np.flatnonzero(owner == k), **d)
                files[path.name] = digest(path)
                for key in ('state', 'confirm', 'merged'):
                    for s in (6, 7):
                        val = float((d[key] == s).mean())
                        name = f'{key}-{s}'
                        metrics.setdefault('rate-' + name, []).append(val)
                        task.get_logger().report_scalar('rate', name, val, iteration=i)
            print(r + 1, 'of 8', round(time.monotonic() - start, 1))
    finally:
        task.close()
    with chdir(RUN):
        trace = verify_trace(dict(losses=metrics))
    bind(RUN / 'selection.json', dict(files=files, metrics=metrics, trace=trace,
                                      lock=digest(RUN / 'lock.json'), seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
