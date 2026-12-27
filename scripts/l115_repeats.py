"""Additional A-only decisions: same score and abstention rule, new splits."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l115_moves import FIELDS, action, gates, neighbors
from l115_run import BLOCKS, contrasts, fold, inputs, null_map, partition
from l115_score import verified

REPS = list(range(11520, 11532))
RUN = Path('repeat')


def setup():
    files = ('l115_repeats.py', 'l1-15-diagnostic.md')
    return dict(report=digest(OUT / 'report.json'), seeds=REPS,
                files={k: digest(Path(__file__).with_name(k)) for k in files})


def original_bank(f):
    rng = np.random.default_rng(12501)
    banks = []
    for w, t in zip(f['q'], f['origins'], strict=True):
        banks.append(neighbors(w, t, rng))
        null_map(t, rng)  # Preserve the original search tie priorities.
    return banks


def decisions(f, db, bank, x, seed):
    q = f['q']
    bucket, owner = partition(db, seed)
    rng = np.random.default_rng(seed + 10000)
    perm = [null_map(t, rng) for t in f['origins']]
    for k in range(len(BLOCKS)):
        use = fold(db, bucket, owner, k)
        rows = []
        for n, (sl, diff, lex, family) in enumerate(x):
            mask = use[sl]
            rows.append(action(q[n], np.zeros_like(q[n]), True, bank[n], diff[mask],
                               lex[mask], family[mask], perm[n], rng))
        yield k, np.flatnonzero(owner == k), np.asarray(rows)


def main():
    from clearml import Task

    check(not RUN.exists(), 'Existing repeat')
    f = verified()
    src, fit, db, docs, lex = inputs()
    x = contrasts(src, fit, db, docs, lex)
    banks = original_bank(f)
    RUN.mkdir(mode=0o700)
    bind(RUN / 'lock.json', setup())
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.15 Abstention diagnostic',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    files, metrics = {}, {}
    start = time.monotonic()
    try:
        task.connect(setup())
        for rep, seed in enumerate(REPS):
            for k, ix, rows in decisions(f, db, banks, x, seed):
                i = rep * len(BLOCKS) + k
                path = RUN / f'actions-{i}.npz'
                np.savez_compressed(path, ix=ix, direct=rows)
                files[path.name] = digest(path)
                policy = gates(dict(zip(FIELDS, rows.T, strict=True)))
                for key, mask in policy.items():
                    rate = float(mask.mean())
                    metrics.setdefault('attempt-' + key, []).append(rate)
                    task.get_logger().report_scalar('attempt', key, rate, iteration=i)
            print(rep + 1, 'of', len(REPS), round(time.monotonic() - start, 1))
    finally:
        task.close()
    with chdir(RUN):
        trace = verify_trace(dict(losses=metrics))
    bind(RUN / 'selection.json', dict(lock=digest(RUN / 'lock.json'), files=files, trace=trace,
                                      metrics=metrics, seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
