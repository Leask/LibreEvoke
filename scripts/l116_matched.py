"""Fixed two-pair proposals, matched at both actual transport amounts."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l113_run import linkage
from l115_run import BLOCKS, fold, partition
from l116_moves import ARMS, cap_moves, geometry, signal
from l116_run import OUT, SEEDS, load
from l116_score import read, verified

RUN = Path('matched-v2')
FRESH = list(range(11620, 11628))
NAMES = ('first', 'both', 'small', 'large', 'second', 'reverse', 'random', 'common')


def config():
    files = ('l1-16-matched.md', 'l116_matched.py')
    return dict(report=digest(OUT / 'report.json'), seeds=FRESH,
                files={k: digest(Path(__file__).with_name(k)) for k in files})


def controls(first, both, value, cap, grid, rng):
    second = both - first
    a, b = abs(first).max(), abs(second).max()
    if b == 0.:
        return np.stack([first, both, both, first, second, first, both, both])
    # Equal m1: project the ratio onto the common grid.
    size = grid * np.rint((a / grid) * b / (a + b))
    small = np.sign(first) * (a - size) + np.sign(second) * size
    # A two-pair action can exceed the capacity of ANY single pair.
    # Keep the first action unchanged and trim only the second.
    high = min(a + b, np.partition(cap, -2)[-2])
    check(a <= high, 'First not feasible')
    common = first + np.sign(second) * (high - a)
    eligible = np.flatnonzero(cap >= high)
    check(len(eligible) >= 2, 'Missing large single')
    up = eligible[value[eligible].argmax()]
    down = eligible[value[eligible].argmin()]
    if up == down:
        down = eligible[1]
    large = np.zeros_like(first)
    large[up], large[down] = high, -high
    if high == a:
        large = first.copy()
    legal = np.flatnonzero((first == 0.) & (cap >= b))
    i, j = rng.choice(legal, size=2, replace=False)
    random = first.copy()
    random[i], random[j] = b, -b
    return np.stack([first, both, small, large, second, first - second, random, common])


def check_moves(q, cap, limit, delta):
    w = q[:, None, :] + delta
    check(np.array_equal(w, w.astype('f2')) and (w > 0.).all(), 'Invalid FP16')
    check((abs(delta) <= cap[:, None, :]).all() and (delta.sum(2) == 0.).all(), 'Bound')
    mass = abs(delta).sum(2) / 2.
    a, b, small, large, second, reverse, random, common = mass.T
    check((mass <= limit[:, None]).all() and (b == a + second).all(), 'Cap or overlap')
    target = np.minimum(b, np.partition(cap, -2, axis=1)[:, -2])
    check(np.array_equal(common, target), 'Common amount')
    for x, y in [(a, small), (common, large), (b, reverse), (b, random)]:
        check(np.array_equal(x, y), 'Matched transport')
    return mass


def decisions(f, data, use, geom, index):
    cap, _, limit, _ = geom
    rng = np.random.default_rng(116800 + index)
    q = f['q']
    grid = np.exp2(np.floor(np.log2(1.25 * q.max(1))) - 10)
    delta = np.empty((len(q), len(NAMES), 64))
    for n, (sl, x, lex, _) in enumerate(data):
        take = use[sl]
        diff = x[take]
        gap = np.einsum('ij,j->i', diff, q[n]) + lex[take]
        _, value = signal(diff, gap, limit[n])
        moves = cap_moves(cap[n], limit[n], value)
        delta[n] = controls(moves['cap1'], moves['cap2'], value, cap[n], grid[n], rng)
    check_moves(q, cap, limit, delta)
    return delta.astype('f2')


def main():
    from clearml import Task

    check(not RUN.exists(), 'Previous diagnostic')
    fixed = verified()
    f, db, data = load()
    check(np.array_equal(linkage(db), fixed['links']), 'Component drift')
    geom = geometry(f['q'])
    RUN.mkdir(mode=0o700)
    bind(RUN / 'lock.json', config())
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.16 Second pair controls',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False}, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    metrics, files = {}, {}
    start = time.monotonic()
    try:
        task.connect(config())
        for r, seed in enumerate(SEEDS + FRESH):
            bucket, owner = partition(db, seed)
            for k in range(len(BLOCKS)):
                i = r * len(BLOCKS) + k
                delta = decisions(f, data, fold(db, bucket, owner, k), geom, i)
                ix = np.flatnonzero(owner == k)
                if seed in SEEDS:
                    old = read(OUT / f'actions-{i}.npz')
                    check(np.array_equal(old['ix'], ix), 'Panel drift')
                    for n, tag in enumerate(('cap1', 'cap2')):
                        check(np.array_equal(old['delta'][:, ARMS.index(tag)], delta[:, n]), tag)
                path = RUN / f'moves-{i}.npz'
                np.savez_compressed(path, delta=delta, ix=ix)
                files[path.name] = digest(path)
                for n, key in enumerate(NAMES):
                    val = float(abs(delta[:, n].astype('d')).sum(1).mean() / 2.)
                    metrics.setdefault('mass-' + key, []).append(val)
                    task.get_logger().report_scalar('mass', key, val, iteration=i)
            print(r + 1, 'of 16', round(time.monotonic() - start, 1))
    finally:
        task.close()
    with chdir(RUN):
        trace = verify_trace(dict(losses=metrics))
    bind(RUN / 'selection.json', dict(lock=digest(RUN / 'lock.json'), files=files, trace=trace,
                                      metrics=metrics, seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
