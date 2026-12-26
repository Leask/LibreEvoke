"""L1.11b. Can a query-only encoder predict FIT oracle corrections?"""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import SEEDS
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l19_head import adjust, bank, emit, features, network, with_weights
from l111_eval import combine, extract, interval
from l111_pairs import diagnostic, lexical, margins, radial, read, weights
from l111_reach import EPS, RADIUS, solve
from l111_train import config, tensor

ROOT = Path('query')
ARMS = ('P', 'D', 'N')
PARENT = '210c4d481cd7e5c497addfdd5096925d09283331b8469d8b1d4578554519fc66'


def normalize(x):
    denominator = np.abs(x).sum(1, keepdims=True)
    return np.divide(x, denominator, out=np.zeros_like(x), where=denominator > 0.)


def prepare(store, d, bm, alpha):
    q = store[0]
    e, g = read('fit')
    queries = e[:, :2].ravel()
    a, b = e[:, [2, 3]].ravel(), e[:, [3, 2]].ravel()
    ids, rows = np.unique(queries, return_inverse=True)
    pos = np.stack([np.arange(q.indptr[i], q.indptr[i + 1]) for i in ids])
    n, width = pos.shape
    x = np.empty((len(rows), width), dtype='d')
    pad = np.empty(len(rows), dtype='d')
    for j, start in enumerate(pos):
        take = np.flatnonzero(rows == j)
        cols = q.indices[start]
        left, right = (d[k[take]][:, cols].astype('d') for k in (a, b))
        x[take] = (left - right).toarray() * q.data[start]
        pad[take] = 2 * EPS + (1 + RADIUS) * ((left + right) @ q.data[start]) / 2048
    gap = x.sum(1) + alpha * margins(*bm, e).ravel()
    limit = gap + RADIUS * np.abs(x).sum(1)
    focus = np.repeat((limit.reshape(-1, 2) > EPS).all(1), 2)
    u = np.zeros((n, width))
    for j in range(n):
        ix = np.flatnonzero(rows == j)
        u[j] = solve(x[ix], gap[ix], focus[ix], pad[ix])
    values = q.data.astype('d')
    values[pos] *= (1. + u)
    teacher = with_weights(q, values)
    w = np.repeat(.5 * weights(g), 2)
    sig = np.random.default_rng(11105).choice([-1., 1.], size=(n, 1))
    pack = (tensor(features(store, 'query', pos.ravel())), torch.as_tensor(rows, device='cuda'),
            tensor(normalize(x)), tensor(w), tensor(u), tensor(sig))
    return pack, teacher, int(np.any(u != 0., axis=1).sum())


def risk(arm, p, residual, w):
    if arm == 'D':
        return w @ (p.abs() * residual.square()).sum(1)
    return w @ (p * residual).sum(1).square()


def fit(pack, arm, seed):
    feat, rows, p, w, u, sig = pack
    target = u * sig if arm == 'N' else u
    torch.manual_seed(seed)
    model = network().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    history = []
    for _ in range(64):
        delta = adjust(model, feat, arm).reshape_as(u) - 1.
        loss = risk(arm, p, (delta - target)[rows], w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(loss.detach())
    trace = torch.stack(history).cpu().tolist()
    check(np.isfinite(trace).all(), 'Training diverged')
    return model.eval(), trace


def assess(split, vectors, d, bm, alpha):
    e, g = read(split)
    s, l = margins(vectors['base'], d, e), margins(*bm, e)
    scores, net = {}, {}
    for k, v in vectors.items():
        m = margins(v, d, e)
        result, net[k] = extract(diagnostic(s, l, m, alpha), g)
        scores[k] = result[:, 0]
    joint = combine(scores, ARMS)
    comp = {k: interval(joint['P'] - joint[k]) for k in ('base', 'D', 'N', 'R')}
    means = {k: float(x.mean()) for k, x in joint.items()}
    if 'teacher' in scores:
        means['teacher'] = float(scores['teacher'].mean())
    return dict(means=means, contrast=comp, net=interval(combine(net, ARMS)['P']),
                seeds={k: float(x.mean()) for k, x in scores.items()})


def evaluate(lock, store, d, bm, teacher, trained):
    with chdir(ROOT):
        trace = verify_trace(lock)
    for key, sha in lock['states'].items():
        check(digest(ROOT / (key + '.pt')) == sha, key)
    q = dict(base=store[0], **emit(store, 'query', trained, 'cuda'))
    for seed in SEEDS:
        q[f'R-{seed}'] = radial(q['base'], q[f'P-{seed}'])
    alpha = lock['config']['alpha']
    train = assess('fit', dict(q, teacher=teacher), d, bm, alpha)
    cal = assess('cal', q, d, bm, alpha)
    c = cal['contrast']
    passed = (c['base']['mean'] >= .005 and cal['net']['mean'] > 0. and
              all(c[k]['ci'][0] > 0. for k in ('base', 'R', 'N')))
    result = dict(trace=trace, fit=train, cal=cal, passed=passed, lock=digest(ROOT / 'lock.json'))
    bind(ROOT / 'report.json', result)
    print(train['means'], cal['means'], c, cal['net'], passed)


def main():
    from clearml import Task

    torch.set_num_threads(1)
    check(digest(OUT / 'lock.json') == PARENT and config() == receipt('lock')['config'], 'Parent')
    names = ('l111_query.py', 'l111_reach.py', 'l1-11b-query.md')
    files = {k: digest(Path(__file__).with_name(k)) for k in names}
    alpha = receipt('lock')['stats']['calibration']['alpha']
    cfg = dict(parent=PARENT, alpha=alpha, files=files, seeds=list(SEEDS), arms=list(ARMS),
               steps=64, lr=.002, rng=11105)
    idle()
    ROOT.mkdir(exist_ok=True)
    check(not (ROOT / 'config.json').exists(), 'Existing experiment')
    bind(ROOT / 'config.json', cfg)
    q, d, bm = bank('cross', 'query'), bank('cross', 'document')[0], lexical()
    pack, teacher, count = prepare(q, d, bm, alpha)
    print('FIT adjusted queries', count)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.11b Query teacher',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    models, states, losses = {}, {}, {}
    try:
        task.connect(cfg)
        for arm in ARMS:
            for seed in SEEDS:
                key = f'{arm}-{seed}'
                models[key], losses[key] = fit(pack, arm, seed)
                path = ROOT / (key + '.pt')
                check(not path.exists(), key)
                torch.save(models[key].state_dict(), path)
                states[key] = digest(path)
                for i, loss in enumerate(losses[key]):
                    task.get_logger().report_scalar(arm, str(seed), loss, iteration=i)
        lock = dict(config=cfg, states=states, losses=losses, queries=count)
        bind(ROOT / 'lock.json', lock)
    finally:
        task.close()
    evaluate(lock, q, d, bm, teacher, models)


if __name__ == '__main__':
    main()
