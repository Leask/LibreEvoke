"""Supervised single-stage impact updates on a fixed graph of atom matches."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import SEEDS
from l15_slates import OUT, receipt
from l19_head import STATES, adjust, bank, features, network, supports
from l110_train import OLD
from l111_data import PARENT, PREVIOUS
from l111_pairs import ARMS, calibrate, coords, lexical, margins, read, targets, weights


def config():
    with chdir(PARENT):
        check(digest(OUT / 'lock.json') == PREVIOUS, 'Parent changed')
        alpha = receipt('lock')['config']['alpha']
        prior = receipt('lock')['config']['parent']
    with chdir(OLD):
        check(digest(OUT / 'lock.json') == prior, 'Head lock')
        for k, sha in receipt('lock')['config']['files'].items():
            check(digest(Path('code') / k) == sha, k)
    names = ('l1-11-cross.md', 'l111_data.py', 'l111_pairs.py', 'l111_train.py', 'l111_eval.py')
    files = {k: digest(Path(__file__).with_name(k)) for k in names}
    manifests = {k: digest(OUT / (k + '.json')) for k in ('parts', 'cross', 'external')}
    for name in ('cross', 'external'):
        check(receipt(name)['driver'] == files['l111_data.py'], 'Extractor changed')
    return dict(files=files, manifests=manifests, parent=PREVIOUS, original=alpha,
                arms=list(ARMS), seeds=list(SEEDS), lr=.002, steps=64)


def edges(q, d, e):
    rows, cols = coords(e)
    original = q.copy()
    original.data = np.arange(q.nnz, dtype='int32')
    left, right, ptr = supports(q[rows], d, cols[:, None])
    return original[rows].data[left], right, np.repeat(np.arange(len(rows)), np.diff(ptr))


def tensor(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float32)


def prepare(cfg):
    q, d = bank('cross', 'query'), bank('cross', 'document')
    lex = lexical()
    cal, c = read('cal')
    ref = calibrate(margins(q[0], d[0], cal), margins(*lex, cal), c, cfg['original'])
    e, groups = read('fit')
    w = weights(groups)
    s = margins(q[0], d[0], e)
    step, goals = targets(s, margins(*lex, e), w, ref['alpha'])
    left, right, slot = edges(q[0], d[0], e)
    product = q[0].data[left] * d[0].data[right]
    raw = np.bincount(slot, product, minlength=4 * len(e)).reshape(-1, 2, 2)
    check(np.allclose(s, raw[:, :, 0] - raw[:, :, 1], atol=2.e-6), 'Edges')
    idle()

    def view(store, role, loc):
        ids, gather = np.unique(loc, return_inverse=True)
        return tensor(features(store, role, ids)), torch.as_tensor(gather, device='cuda')

    qf, qi = view(q, 'query', left)
    df, di = view(d, 'document', right)
    inputs = (qf, qi, df, di, torch.as_tensor(slot, device='cuda'), tensor(product / step))
    info = dict(calibration=ref, step=step, matched=len(slot), q_features=len(qf), d_features=len(df))
    return inputs, {k: tensor(v) for k, v in goals.items()}, tensor(w), info


def change(model, inputs, arm, n):
    q, qi, d, di, slot, product = inputs
    delta = (adjust(model, q, arm)[qi] * adjust(model, d, arm)[di] - 1.) * product
    four = delta.new_zeros(n * 4).scatter_add_(0, slot, delta).reshape(n, 2, 2)
    return four[:, :, 0] - four[:, :, 1]


def fit(inputs, goal, w, arm, seed):
    torch.manual_seed(seed)
    model = network().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    losses = []
    for _ in range(64):
        residual = change(model, inputs, arm, len(w)) - goal
        risk = (w * residual.square().mean(1)).sum()
        opt.zero_grad(set_to_none=True)
        risk.backward()
        opt.step()
        losses.append(risk.detach())
    trace = torch.stack(losses).cpu().tolist()
    check(np.isfinite(trace).all(), 'Diverged')
    return model.cpu().eval(), trace


def train():
    from clearml import Task

    torch.set_num_threads(1)
    idle()
    check(not (OUT / 'lock.json').exists(), 'Training already frozen')
    cfg = config()
    bind(OUT / 'config.json', cfg)
    batch, goals, w, stats = prepare(cfg)
    print(stats)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.11 Crossed preferences',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    try:
        task.connect({**cfg, **stats})
        losses, states = {}, {}
        start = time.monotonic()
        for arm in ARMS:
            for seed in SEEDS:
                key = f'{arm}-{seed}'
                path = STATES / (key + '.pt')
                check(not path.exists(), 'Existing model')
                model, trace = fit(batch, goals[arm], w, arm, seed)
                torch.save(model.state_dict(), path)
                states[key] = digest(path)
                losses[key] = trace
                for i, value in enumerate(trace):
                    task.get_logger().report_scalar(arm, str(seed), value, iteration=i)
                print(key, round(trace[-1], 6))
        bind(OUT / 'lock.json', dict(config=cfg, stats=stats, states=states, losses=losses,
                                     seconds=time.monotonic() - start,
                                     peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        task.close()


if __name__ == '__main__':
    train()
