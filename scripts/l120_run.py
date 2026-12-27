"""Seal both L1.20 batches before inspecting strict B outcomes."""

from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT
from l117_steps import BLOCKS, FOLDS, RIDGE, partition, pools
from l119_run import checked
from l120_margin import BUDGET, NAMES, SOURCES, select

SEEDS = [list(range(start, start + 8)) for start in (12000, 12020)]
PARENT = {
    'report.json': '3c0202ad2a14c7df666a2c0675838df144f564a5c95f8019f87c6c4d2bc0dc57',
    'audit.json': 'ea3c553a2fb3012cdf9ce0b073f19ed8f9cd2357f97472be29da14eead101692',
    'support.json': '0f821f1e40e8b15f5f84b202143269de2fca68f40cb0325ac76d1dde89ad184e',
}


def config():
    files = ['l1-20-margin.md', 'l120_margin.py', 'l120_run.py']
    return dict(parent=PARENT, source='0f56969f06aa825ae9390f8508937fad443b626c',
                seeds=SEEDS, blocks=FOLDS, ridge=RIDGE, budget=BUDGET,
                arms=[*NAMES, 'local'], sources=list(SOURCES),
                files={k: digest(Path(__file__).with_name(k)) for k in files})


def inputs():
    for name, sha in PARENT.items():
        check(digest(Path('../residual-v119/results') / name) == sha, 'Parent drift: ' + name)
    return checked()


def run(task, f, db, data):
    files, metrics = {}, {}
    start = time.monotonic()
    for j, seed in enumerate(sum(SEEDS, [])):
        bucket, owner = partition(db, seed)
        for k, pair in enumerate(BLOCKS):
            i = j * len(BLOCKS) + k
            split = pools(db, bucket, owner, seed, k)
            held = db['family'][np.isin(bucket, pair)]
            d = select(f, db, data, split, held, 120000 + i)
            path = OUT / f'margin-{i}.npz'
            check(not path.exists(), 'Existing selection')
            np.savez_compressed(path, ix=np.flatnonzero(owner == k), **d)
            files[path.name] = digest(path)
            values = {a: v.mean() for a, v in zip((*NAMES, 'local'), d['actions'])}
            values['quiet'] = d['quiet'].mean()
            values['boundary'] = (d['quiet'] & (d['right'][:, 1] > 0.)).mean()
            values['active'] = d['active'].mean()
            for name, v in values.items():
                value = float(v)
                metrics.setdefault('rate-' + name, []).append(value)
                task.get_logger().report_scalar('rate', name, value, iteration=i)
        print('Sealed', seed, round(time.monotonic() - start, 2))
    return files, metrics


def main():
    from clearml import Task

    check(not (OUT / 'lock.json').exists(), 'Existing run')
    f, db, data = inputs()
    bind(OUT / 'lock.json', config())
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.20 Silent margins',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False}, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    start = time.monotonic()
    try:
        task.connect(config())
        files, metrics = run(task, f, db, data)
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    bind(OUT / 'selection.json', dict(files=files, lock=digest(OUT / 'lock.json'),
                                      trace=trace, seconds=time.monotonic() - start,
                                      metrics=metrics))


if __name__ == '__main__':
    main()
