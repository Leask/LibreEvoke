"""L1.10: learn to cross ranking boundaries in a single sparse retrieval."""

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
from l18_train import load
from l19_head import STATES, adjust, bank, bm25, features, network, supports
from l19_train import BATCH, SIGNALS, tensor
from l110_pairs import ARMS, conflict, count, loss, priorities

OLD = Path('../encoder-v19')
PARENT = '79e5bed049dfb9861d6a6361dd0fe1f525c7f48a837b8eb56d1abf387d7286e3'


def config():
    names = ['l1-10-boundary.md', 'l110_fresh.py', 'l110_pairs.py', 'l110_train.py',
             'l110_eval.py']
    files = {n: digest(Path(__file__).with_name(n)) for n in names}
    with chdir(OLD):
        check(digest(OUT / 'lock.json') == PARENT, 'L1.9 lock')
        parent = receipt('lock')
        for name, sha in parent['config']['files'].items():
            check(digest(Path('code') / name) == sha, name)
        check(parent['config']['esci'] == digest(OUT / 'esci.json'), 'ESCI')
        check(receipt('audit')['wands'] == digest(OUT / 'wands.json'), 'WANDS')
    check(receipt('fresh')['driver'] == files['l110_fresh.py'], 'Panel code')
    return dict(files=files, parent=PARENT, batch=BATCH, seeds=list(SEEDS),
                lr=.002, epochs=6, arms=list(ARMS), fresh=digest(OUT / 'fresh.json'),
                scale=parent['stats']['scale'], alpha=parent['stats']['alpha'])


def inputs(cfg):
    with chdir(SIGNALS):
        ds, _, teacher = load('fit')
    ids, y, known = ds['ids'], ds['gains'], ds['judged']
    check(ids.shape == (1536, 20) and ids.min() >= 0, 'FIT only')
    with chdir(OLD):
        lq, ld = bm25('esci', range(len(ids)))
        q, d = bank('esci', 'query'), bank('esci', 'document')
    rows = np.repeat(np.arange(len(ids)), ids.shape[1])
    lexical = paired(lq, ld, rows, ids.ravel()).reshape(ids.shape)
    iq, idoc, ptr = supports(q[0], d[0], ids)
    product = q[0].data[iq] * d[0].data[idoc]
    cols = np.repeat(np.arange(ids.size), np.diff(ptr))
    sem = paired(q[0], d[0], rows, ids.ravel()).reshape(ids.shape)
    check(np.allclose(sem, np.bincount(cols, product, minlength=ids.size).reshape(ids.shape),
                      atol=1.e-6), 'Pairs')
    base = (sem + cfg['alpha'] * lexical) / cfg['scale']
    sem = sem / cfg['scale']
    r, i, j = np.where(known[:, :, None] & known[:, None, :] & (y[:, :, None] > y[:, None, :]))
    lever = sem[:, :, None] + sem[:, None, :]
    for a in range(0, len(r), 2048):
        k = slice(a, a + 2048)
        v = r[k]
        diff = abs(d[0][ids[v, i[k]]] - d[0][ids[v, j[k]]])
        extra = np.asarray(diff.multiply(q[0][v]).sum(1)).ravel()
        lever[v, i[k], j[k]] += extra / cfg['scale']
    weights, stats = priorities(base, y, known, teacher, lever)
    idle()
    qf = tensor(features(q, 'query', iq))
    df = tensor(features(d, 'document', idoc))
    weights = {k: tensor(w) for k, w in weights.items()}
    base = tensor(base)
    stats['relaxed'] = conflict(tensor(sem), base, ids, weights['B'])
    blocks = []
    for i in range(0, len(ids), BATCH):
        ix = slice(i, i + BATCH)
        a, b = i * 20, (i + BATCH) * 20
        span = slice(ptr[a], ptr[b])
        group = torch.as_tensor(cols[span] - a, device='cuda')
        blocks.append((qf[span], df[span], tensor(product[span] / cfg['scale']), group,
                       base[ix], {k: w[ix] for k, w in weights.items()}))
    return blocks, stats, base, weights['B']


def score(model, arm, block):
    q, d, product, group, base, _ = block
    qr = 1. if arm == 'D' else adjust(model, q, arm)
    change = product * (qr * adjust(model, d, arm) - 1.)
    return base + change.new_zeros(base.numel()).scatter_add_(0, group, change).view_as(base)


def fit(blocks, arm, seed, base, weight):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    trace = []
    for _ in range(6):
        steps = []
        for ix in rng.permutation(len(blocks)):
            block = blocks[ix]
            risk = loss(score(model, arm, block), block[-1][arm])
            opt.zero_grad(set_to_none=True)
            risk.backward()
            opt.step()
            steps.append(risk.detach())
        trace.append(torch.stack(steps).mean().item())
    check(np.isfinite(trace).all(), 'Nonfinite training')
    with torch.no_grad():
        final = torch.cat([score(model, arm, b) for b in blocks])
        stats = count(final, base, weight)
    return model.cpu().eval(), trace, stats


def train():
    from clearml import Task

    torch.set_num_threads(1)
    idle()
    check(not (OUT / 'lock.json').exists(), 'Training already frozen')
    cfg = config()
    bind(OUT / 'config.json', cfg)
    blocks, stats, base, weight = inputs(cfg)
    print(stats)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.10 Boundary decisions',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    try:
        task.connect({**cfg, **stats})
        losses, states, fits = {}, {}, {}
        start = time.monotonic()
        for arm in ARMS:
            for seed in SEEDS:
                key = f'{arm}-{seed}'
                path = STATES / (key + '.pt')
                check(not path.exists(), 'Existing model')
                model, trace, fits[key] = fit(blocks, arm, seed, base, weight)
                torch.save(model.state_dict(), path)
                states[key] = digest(path)
                losses[key] = trace
                for i, value in enumerate(trace):
                    task.get_logger().report_scalar(arm, str(seed), value, iteration=i)
                print(key, round(trace[-1], 6))
        bind(OUT / 'lock.json', dict(config=cfg, stats=stats, states=states, losses=losses, fits=fits,
                                     seconds=time.monotonic() - start,
                                     peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    finally:
        task.close()


if __name__ == '__main__':
    train()
