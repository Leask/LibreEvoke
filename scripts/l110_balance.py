"""Post-lock study: distinguish uniform score shrinkage from impact learning."""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_data import paired
from l13_scores import SEEDS
from l15_slates import OUT, receipt
from l18_train import load
from l19_head import STATES, bank, bm25, features, network, supports
from l19_train import BATCH, SIGNALS, tensor
from l110_pairs import count, loss, priorities
from l110_train import OLD, config

STUDY = {'C': 'B', 'P': 'B', 'M': 'B', 'J': 'G', 'K': 'S'}


def project(logits, values, owner, n, center):
    response = logits.tanh()
    if not center:
        return 1. + .25 * response

    def total(x):
        return values.new_zeros(n).scatter_add_(0, owner, x)

    mean = total(values * response) / total(values).clamp_min(1.e-12)
    return 1. + .125 * (response - mean[owner])


def objective(s, w, mode):
    if mode == 'C':
        return loss(s, w)
    gap = s[:, :, None] - s[:, None, :]
    return ((-gap).sigmoid() * w).sum() / len(s)


def view(store, role, ids):
    base = store[0]
    marked = base.copy()
    marked.data = np.arange(base.nnz, dtype='int32')
    ix = marked[ids].data
    subset = base[ids]
    return subset, tensor(features(store, role, ix)), tensor(subset.data)


def part(v, rows, edge):
    base, feats, values = v
    idx = base[rows]
    owners = np.repeat(np.arange(len(rows)), np.diff(idx.indptr))
    gather = np.repeat(base.indptr[rows], np.diff(idx.indptr))
    gather += np.arange(len(owners)) - np.repeat(idx.indptr[:-1], np.diff(idx.indptr))
    return (feats[gather], values[gather], torch.as_tensor(owners, device=values.device),
            len(rows), torch.as_tensor(edge, device=values.device))


def ratio(m, block, arm):
    feats, values, owner, n, edge = block
    ratios = project(m(feats).flatten(), values, owner, n, arm != 'P')
    return ratios[edge]


def predict(m, batch, arm):
    q, d, products, rows, base, _ = batch
    delta = products * (ratio(m, q, arm) * ratio(m, d, arm) - 1.)
    return base + delta.new_zeros(base.numel()).scatter_add_(0, rows, delta).view_as(base)


def prepare(cfg):
    with chdir(SIGNALS):
        ds, _, teacher = load('fit')
    ids, y, known = ds['ids'], ds['gains'], ds['judged']
    check(ids.shape == (1536, 20), 'FIT')
    with chdir(OLD):
        lq, ld = bm25('esci', range(len(ids)))
        idle()
        q = view(bank('esci', 'query'), 'query', np.arange(len(ids)))
        unique, idx = np.unique(ids, return_inverse=True)
        d = view(bank('esci', 'document'), 'document', unique)
    idx = idx.reshape(ids.shape)
    rows = np.repeat(np.arange(len(ids)), ids.shape[1])
    sem = paired(q[0], d[0], rows, idx.ravel()).reshape(ids.shape)
    lex = paired(lq, ld, rows, ids.ravel()).reshape(ids.shape)
    base = (sem + cfg['alpha'] * lex) / cfg['scale']
    weights, info = priorities(base, y, known, teacher, np.ones((*base.shape, 20)))
    check(info['shuffled'] == receipt('lock')['stats']['shuffled'], 'Different priorities')
    pairs = weights['B'].sum(2) + weights['B'].sum(1) > 0
    info = dict(occurrences=int(pairs.sum()), unique=len(np.unique(ids[pairs])))
    w = {k: tensor(weights[k]) for k in ('B', 'G', 'S')}
    base = tensor(base)
    blocks = []
    for start in range(0, len(ids), BATCH):
        r = np.arange(start, start + BATCH)
        products, inv = np.unique(idx[r], return_inverse=True)
        left, right, ptr = supports(q[0][r], d[0][products], inv.reshape(idx[r].shape))
        row = np.repeat(np.arange(idx[r].size), np.diff(ptr))
        a, b = part(q, r, left), part(d, products, right)
        values = a[1][a[4]] * b[1][b[4]] / cfg['scale']
        slots = torch.as_tensor(row, device=base.device)
        test = values.new_zeros(idx[r].size).scatter_add_(0, slots, values)
        check(torch.allclose(test, tensor(sem[r].ravel() / cfg['scale']), atol=1.e-5), 'Edges')
        blocks.append((a, b, values, slots, base[r], {k: v[r] for k, v in w.items()}))
    return blocks, base, w['B'], info


def fit(blocks, base, w, mode, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    m = network().cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=.002)
    trace = []
    for _ in range(6):
        steps = []
        for i in rng.permutation(len(blocks)):
            batch = blocks[i]
            risk = objective(predict(m, batch, mode), batch[-1][STUDY[mode]], mode)
            opt.zero_grad(set_to_none=True)
            risk.backward()
            opt.step()
            steps.append(risk.detach())
        trace.append(torch.stack(steps).mean().item())
    check(np.isfinite(trace).all(), 'Nonfinite training')
    with torch.no_grad():
        final = torch.cat([predict(m, b, mode) for b in blocks])
        summary = count(final, base, w)
    return m.cpu().eval(), trace, summary


def train():
    from clearml import Task

    idle()
    torch.set_num_threads(1)
    check(not (OUT / 'balance-lock.json').exists(), 'Already trained')
    cfg = config()
    check(cfg == receipt('lock')['config'], 'Original protocol')
    files = {k: digest(Path(__file__).with_name(k)) for k in
             ('l110_balance.py', 'l110_checks.py', 'l1-10b-balance.md')}
    binding = dict(files=files, lock=digest(OUT / 'lock.json'), modes=STUDY)
    bind(OUT / 'balance-config.json', binding)
    blocks, base, weight, info = prepare(cfg)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.10b Scale controls',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    try:
        task.connect({**binding, **info, 'lr': .002, 'epochs': 6, 'seeds': list(SEEDS)})
        states, fits, losses = {}, {}, {}
        for arm in STUDY:
            for seed in SEEDS:
                key = f'{arm}-{seed}'
                path = STATES / (key + '.pt')
                check(not path.exists(), 'Existing model')
                model, trace, fits[key] = fit(blocks, base, weight, arm, seed)
                torch.save(model.state_dict(), path)
                states[key] = digest(path)
                losses[key] = trace
                for i, value in enumerate(trace):
                    task.get_logger().report_scalar(arm, str(seed), value, iteration=i)
                print(key, fits[key])
        bind(OUT / 'balance-lock.json', dict(config=binding, info=info, states=states, fits=fits,
                                             losses=losses, peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        task.close()


if __name__ == '__main__':
    train()
