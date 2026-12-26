"""Post-hoc full FIT cross-fit: hold out every evaluated product family."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l113_teacher import broad, solve
from l114_model import learn, packs
from l114_train import config, groups, parent

RUN = Path('complete')
REPS = list(range(11440, 11444))
MODELS = ('G', 'K', 'T', 'I')


def identity():
    code = ('l114_complete.py', 'l114_compare.py', 'l1-14-complete.md')
    return dict(main=config(), audit=digest(OUT / 'attribution.json'), seeds=REPS,
                files={f: digest(Path(__file__).with_name(f)) for f in code})


def folds_for(group, seed):
    labels, idx = np.unique(group, return_inverse=True)
    return np.random.default_rng(seed).permutation(len(labels))[idx] % 5


def exclude(fit, db, test):
    pairs, family = db['pairs'], db['family']
    held = test[fit['row']].reshape(-1, 2)
    check((held[:, 0] == held[:, 1]).all(), 'Cross-fold reversal')
    products = fit['e'][held[:, 0], 2:].ravel()
    blocked = np.isin(family, family[products])
    held_query = np.isin(pairs[:, 0], fit['ids'][test])
    train = ~held_query & ~blocked[pairs[:, 1:]].any(1)
    check(not np.intersect1d(family[products], family[pairs[train, 1:]].ravel()).size, 'Product leakage')
    keep = np.isin(fit['ids'], pairs[train, 0])
    check(not (keep & test).any() and keep.any(), 'Query leakage')
    return train, keep


def run_fold(fit, db, linear, bank, test, seed):
    use, train = exclude(fit, db, test)
    target, err = solve(linear, use, len(test))
    group, _ = groups(fit)
    states, curves = {}, {}
    pred = {'fixed': np.full(test.sum(), abs(target[train]).sum(1).mean())}
    for arm in MODELS:
        values, state, logs = learn(bank[arm], target, group, train, test, True, seed)
        states[arm] = state
        pred.update({arm + '_' + k: v for k, v in values.items()})
        curves.update({arm + '_' + k: v for k, v in logs.items()})
    info = dict(residual=err, train=int(train.sum()), pairs=int(use.sum()), held=int(test.sum()))
    return states, curves, pred, info


def main():
    from clearml import Task

    torch.set_num_threads(2)
    idle()
    check(config() == receipt('lock'), 'Main protocol')
    check(not RUN.exists(), 'Existing experiment')
    src, fit, db, docs, lex = parent()
    group, _ = groups(fit)
    idle()
    RUN.mkdir(mode=0o700)
    bind(RUN / 'lock.json', identity())
    bank = packs(fit, src[-1].cuda())
    linear = broad(src, fit, db['pairs'], docs, lex, 'cuda')
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.14 All FIT diagnostic',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    files, metrics, records = {}, {}, []
    start = time.monotonic()
    try:
        task.connect(identity())
        for i, seed in enumerate(REPS):
            folds = folds_for(group, seed)
            full = dict(folds=folds)
            for k in range(5):
                test = folds == k
                key = f'r{i}f{k}'
                args = fit, db, linear, bank, test, seed * 5 + k
                states, curves, pred, info = run_fold(*args)
                path = RUN / (key + '.pt')
                torch.save(states, path)
                files[path.name] = digest(path)
                for tag, values in pred.items():
                    arr = full.setdefault(tag, np.empty((len(test), *values.shape[1:])))
                    arr[test] = values
                for tag, values in curves.items():
                    metrics[tag + '-' + key] = values
                    for step, value in enumerate(values):
                        task.get_logger().report_scalar(tag, key, value, iteration=step)
                records.append(info)
                print(key, info, round(time.monotonic() - start, 1))
            path = RUN / f'r{i}.npz'
            np.savez_compressed(path, **full)
            files[path.name] = digest(path)
    finally:
        task.close()
    with chdir(RUN):
        trace = verify_trace(dict(losses=metrics))
    bind(RUN / 'fit.json', dict(lock=digest(RUN / 'lock.json'), files=files, trace=trace,
                                folds=records, losses=metrics, seconds=time.monotonic() - start,
                                peak_mib=torch.cuda.max_memory_allocated() / 2**20))


if __name__ == '__main__':
    main()
