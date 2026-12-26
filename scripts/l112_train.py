"""Freeze every L1.12 training result before accessing CAL."""

from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import SEEDS
from l15_slates import OUT
from l19_context import SPEC
from l19_head import STATES
from l112_data import ARMS, PARENT, REG, inputs, oracle, pair_inputs, permutation
from l112_head import channels, optimize

OBJECTIVES = ('M', 'H')


def identity():
    names = ('l112_data.py', 'l112_head.py', 'l112_train.py', 'l112_eval.py',
             'l1-12-atom.md')
    files = {name: digest(Path(__file__).with_name(name)) for name in names}
    return dict(parent=PARENT, model=SPEC['sha256'], files=files, arms=list(ARMS),
                seeds=list(SEEDS), objectives=list(OBJECTIVES), steps=128, lr=.003, reg=REG)


def exposure(fit, v):
    freq = np.bincount(fit['atoms'].ravel(), minlength=len(v))
    fraction = []
    for seed in SEEDS:
        idx = permutation(freq, v.norm(dim=1).numpy(), np.random.default_rng(11200 + seed))
        fraction.append(float(freq[idx == np.arange(len(v))].sum() / freq.sum()))
    return freq, fraction


def main():
    from clearml import Task

    torch.set_num_threads(1)
    idle()
    cfg = identity()
    check(not (OUT / 'config.json').exists(), 'Attempt present')
    src = inputs()
    fit = pair_inputs(src, 'fit')
    freq, fixed = exposure(fit, src[-1])
    idle()
    target, linear, stats = oracle(src, fit, 'cuda')
    check(stats['oracle'] - stats['base'] > .05, 'Insufficient headroom')
    v = src[-1].cuda()
    bind(OUT / 'config.json', cfg)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.12 Atom direction',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    states, losses = {}, {}
    start = time.monotonic()
    try:
        task.connect({**cfg, **stats})
        for seed in SEEDS:
            for arm in ARMS:
                pack = channels(fit, v, freq, arm, seed)
                for obj in OBJECTIVES:
                    key = obj + arm + '-' + str(seed)
                    model, trace = optimize(pack, fit, linear, target, obj, arm, seed, cfg['steps'])
                    check(np.isfinite(trace).all(), 'Training diverged')
                    path = STATES / (key + '.pt')
                    check(not path.exists(), key)
                    torch.save(model.cpu().state_dict(), path)
                    states[key], losses[key] = digest(path), trace
                    for step, value in enumerate(trace):
                        task.get_logger().report_scalar(obj + arm, str(seed), value, iteration=step)
                    print(key, trace[0], trace[-1])
        bind(OUT / 'lock.json', dict(config=cfg, states=states, losses=losses, alpha=src[3],
                                     oracle=stats, unchanged=fixed, seconds=time.monotonic() - start,
                                     peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        task.close()


if __name__ == '__main__':
    main()
