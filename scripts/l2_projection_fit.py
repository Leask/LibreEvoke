"""Fit token-atom matrices using immutable out-of-fold competition banks."""

import numpy as np
import torch

from l1_encode import check, digest
from l2_depth_student import bank, source
from l2_fiqa_run import CODE, parent, run
from l2_projection import solve
from l2_projection_trace import FOLDS, PRIOR, SEED, TRACE
from l2_shape_fit import population, ranked, train_sets
from l2_teacher_panel import chunk, offline

TAP = '70e4f055c9f6446f603aa86926c73e1fb64745a6a9fefe736fdc57d3f8dd2c14'
TRAIN = 'L2.75b-project'
BASES = {'Token': ('Human', 'Token', 'Wrong'), 'Mean': ('Mean',), 'Scramble': ('Scramble',)}


def normalized(rows):
    values = rows.astype(float)
    n = np.linalg.norm(values, axis=-1, keepdims=True)
    check(np.isfinite(values).all() and np.max(np.abs(n - 1.)) < 1.e-5, 'Dictionary alignment')
    return values / n


def load():
    root, info = parent('p7501', TAP)
    check(info['parent'] == PRIOR and info['stage'] == TRACE, 'Source')
    for name, h in info['code'].items():
        check(digest(CODE / name) == h, 'Drift: ' + name)
    texts, q, rows = source()
    with np.load(root / 'tokens.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['qid'], rows['qid'])
        keys, weights = z['keys'], z['weights']
        np.testing.assert_array_equal(keys.ravel(), q.indices)
        np.testing.assert_array_equal(weights.ravel(), q.data)
        h = normalized(z['h'])
        m = z['mean'].astype(float)[:, None, :]
        e = normalized(z['dictionary'])
    m /= np.maximum(1., np.linalg.norm(m, axis=2, keepdims=True))
    perm = np.random.default_rng(SEED).permutation(len(e))
    original = e[keys]
    views = dict(Token=(h, original), Mean=(m, original), Scramble=(h, e[perm[keys]]))
    path, _ = parent('a7401', FOLDS)
    with np.load(path / 'weights.npz', allow_pickle=False) as z:
        split = dict(z)
    fold, group, _, known = population(texts, rows)
    np.testing.assert_array_equal(split['fold'], fold)
    np.testing.assert_array_equal(split['group'], group)
    return q, rows, known, views, split


def targets(q, known, split, scores, docs, dense, k):
    ids = np.flatnonzero(split['fold'] != k)
    excluded = np.flatnonzero(split['fold'] == k)
    pool = train_sets(ids, known, excluded)
    shuffle = split['wrong_' + str(k)]
    check(np.array_equal(np.sort(shuffle), ids) and (ids != shuffle).all(), 'Wrong topics')
    opp = split['opponents_' + str(k)]
    pairs, frontier, true, wrong = [], [], [], []
    for i, m, top in zip(ids, shuffle, opp, strict=True):
        own, grade = known[i]
        np.testing.assert_array_equal(top, ranked(scores[i], pool, own))
        take = np.r_[top, own]
        scale = .1 * np.sqrt(np.mean(scores[i, top] ** 2))
        row = q[i:i + 1]
        contribution = docs[take][:, row.indices].toarray() * row.data
        table = np.column_stack([scores[i, take], contribution]) / scale
        hi, lo = np.where(grade[:, None] > grade)
        pairs.append(table[32 + hi] - table[32 + lo])
        frontier.append(table[:32])
        true.append(dense[i, top, 0])
        wrong.append(dense[m, top, 0])
    extent = max(map(len, pairs))
    batch = np.zeros((len(ids), extent, 65))
    importance = np.zeros((len(ids), extent))
    for i, p in enumerate(pairs):
        batch[i, :len(p)] = p
        importance[i, :len(p)] = 1. / (len(ids) * len(p))

    def standard(values):
        x = np.stack(values)
        sd = x.std(axis=1, keepdims=True)
        check(np.min(sd) > 1.e-12, 'Teacher scale')
        return (x - x.mean(axis=1, keepdims=True)) / sd

    return ids, (q.data.reshape(-1, 64)[ids], batch, importance, np.stack(frontier),
                 standard(true), standard(wrong))


def experiment(out):
    import l12_witness

    l12_witness.idle()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    q, rows, known, views, split = load()
    scores, docs, _, dense = bank(rows, q)
    raw, reports, files = {}, [], {}

    def gpu(v):
        return torch.as_tensor(v, dtype=torch.float64, device='cuda')

    for k in range(5):
        ids, common = targets(q, known, split, scores, docs, dense, k)
        tensors = tuple(map(gpu, common))
        stats = {}
        for basis, arms in BASES.items():
            token, direction = views[basis]
            inputs = (gpu(token[ids]), gpu(direction[ids]), *tensors)
            anchor = None
            for name in (arms if basis == 'Token' else ('Human', *arms)):
                z, path, report = solve(name, inputs, anchor)
                if name == 'Human':
                    anchor = z
                label = basis + 'Anchor' if name == 'Human' and basis != 'Token' else name
                key = label + '_' + str(k)
                raw[key] = z.cpu().numpy()
                raw['path_' + key] = path
                stats[label] = report
        reports.append(stats)
        print('Trained', k, len(ids), sorted(stats), flush=True)
    chunk(out, files, 'matrices.npz', fold=split['fold'], **raw)
    return dict(parent=TAP, training_folds=FOLDS, model_seed=SEED, files=files, fits=reports,
                torch=str(torch.__version__), summary=dict(trajectories=sum(map(len, reports)),
                                                           peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    offline()
    run(TRAIN, experiment, gpu=True)
