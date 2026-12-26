"""Train a bounded contextual sparse encoder on FIT only."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_data import paired
from l13_scores import SEEDS
from l15_slates import OUT, receipt
from l18_ridge import columns, score, solve, standard
from l18_train import load
from l19_head import ARMS, STATES, adjust, bank, bm25, features, network, supports

SIGNALS = Path('../signals-v18')
PRIOR = '9302d263d3a8b3a262ea8cb1aae3db7ae6fda0e66bb0729e56f9afd287dbc101'
BATCH = 64


def config():
    names = ['l1-9-encoder.md', 'l19_head.py', 'l19_context.py', 'l19_train.py',
             'l19_eval.py']
    files = {k: digest(Path(__file__).with_name(k)) for k in names}
    with chdir(SIGNALS):
        check(digest(OUT / 'lock.json') == PRIOR, 'Parent')
        cfg = receipt('lock')['config']
        for name in ('l18_ridge.py', 'l18_train.py'):
            check(digest(Path('code') / name) == cfg['files'][name], name)
        check(digest(OUT / 'features.json') == cfg['features'], 'Feature source')
    return dict(files=files, prior=PRIOR, batch=BATCH, seeds=list(SEEDS),
                lr=.002, epochs=6, arms=list(ARMS), esci=digest(OUT / 'esci.json'))


def folds(n):
    order = np.random.default_rng(1901).permutation(n)
    return np.array_split(order, 4)


def residual(x, teacher):
    """Fit on other queries only. Undo L1.8's serving-only gap scale."""
    target = standard(teacher)
    out = np.empty_like(target)
    for held in folds(len(x)):
        fit = np.ones(len(x), dtype=bool)
        fit[held] = False
        t = teacher[fit]
        state, _ = solve(x[fit], np.zeros_like(t), np.ones_like(t, bool), t, t, 'T')
        target_sd = np.sqrt(np.mean(target[fit] ** 2))
        out[held] = target[held] - score(x[held], state) * target_sd / state['factor']
    return out


def objective(y, mask):
    count = mask.sum(1, keepdims=True)
    w = mask / np.maximum(count, 1) * (count >= 2)
    centered = y - (w * y).sum(1, keepdims=True)
    w *= len(y) / w.sum()
    scale = np.sqrt((w * centered ** 2).sum() / len(y))
    check(scale > 0., 'Constant signal')
    return centered / scale, w


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device='cuda')


def inputs():
    with chdir(SIGNALS):
        ds, data, teacher = load('fit')
    ids = ds['ids']
    check(ids.shape == (1536, 20) and ids.min() >= 0, 'Expected real FIT candidates')
    signal = residual(columns(data, 'XL'), teacher)
    all_slots = np.ones_like(ids, dtype=bool)
    targets = dict(H=objective(ds['gains'], ds['judged']),
                   T=objective(standard(teacher), all_slots),
                   R=objective(signal, all_slots))
    targets['A'] = targets['R']
    targets['N'] = (np.random.default_rng(1909).permuted(targets['R'][0], axis=1),
                    targets['R'][1])
    lq, ld = bm25('esci', range(len(ids)))
    rows = np.repeat(np.arange(len(ids)), ids.shape[1])
    lexical = paired(lq, ld, rows, ids.ravel()).reshape(ids.shape).astype('d')
    del lq, ld
    q, d = bank('esci', 'query'), bank('esci', 'document')
    iq, idoc, ptr = supports(q[0], d[0], ids)
    product = q[0].data[iq] * d[0].data[idoc]
    cols = np.repeat(np.arange(ids.size), np.diff(ptr))
    raw = np.bincount(cols, product, minlength=ids.size).reshape(ids.shape)
    check(np.allclose(raw, paired(q[0], d[0], rows, ids.ravel()).reshape(ids.shape),
                      atol=1.e-6), 'Pair extraction')
    sem, lex = raw.std(1), lexical.std(1)
    keep = (sem > 0.) & (lex > 0.)
    stats = dict(alpha=float(.2 * np.median(sem[keep] / lex[keep])),
                 scale=float(.25 * np.median(sem)), active=int(keep.sum()),
                 pairs=int(ids.size), edges=len(cols), labeled=int(ds['judged'].sum()),
                 residual_mse=float(np.mean(signal ** 2)))
    check(stats['scale'] > 0. and stats['alpha'] > 0., 'Calibration')
    idle()
    qf = tensor(features(q, 'query', iq))
    df = tensor(features(d, 'document', idoc))
    blocks = []
    for i in range(0, len(ids), BATCH):
        ix = slice(i, i + BATCH)
        a, b = i * 20, (i + BATCH) * 20
        span = slice(ptr[a], ptr[b])
        group = torch.as_tensor(cols[span] - a, device='cuda')
        labels = {k: (tensor(y[ix]), tensor(w[ix])) for k, (y, w) in targets.items()}
        blocks.append((qf[span], df[span], tensor(product[span] / stats['scale']), group, labels))
    return blocks, stats


def risk(values, target):
    y, w = target
    center = (values * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1.e-8)
    return ((values - center - y).square() * w).sum(1).mean()


def fit(blocks, arm, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    trace = []
    for _ in range(6):
        steps = []
        for ix in rng.permutation(len(blocks)):
            q, d, product, group, labels = blocks[ix]
            change = product * (adjust(model, q, arm) * adjust(model, d, arm) - 1.)
            result = change.new_zeros(BATCH * 20).scatter_add_(0, group, change)
            result = result.view(BATCH, 20)
            loss = risk(result, labels['H'])
            if arm != 'H':
                loss = .5 * (loss + risk(result, labels[arm]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps.append(loss.detach())
        trace.append(torch.stack(steps).mean().item())
    check(np.isfinite(trace).all(), 'Nonfinite training')
    return model.cpu().eval(), trace


def train():
    from clearml import Task

    torch.set_num_threads(1)
    idle()
    check(not (OUT / 'lock.json').exists(), 'Training already frozen')
    cfg = config()
    bind(OUT / 'config.json', cfg)
    blocks, stats = inputs()
    print(stats)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.9 Context impacts',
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
                model, trace = fit(blocks, arm, seed)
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
