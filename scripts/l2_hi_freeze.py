"""One full-source fit; never import, load or score the target here."""

import numpy as np
import torch

from l1_encode import check, digest
from l2_depth_student import bank
from l2_fiqa_run import CODE, parent, run
from l2_projection import ARMS, solve
from l2_projection_fit import BASES, SEED, load
from l2_shape_fit import PREV, ranked
from l2_teacher_panel import chunk, offline

SOURCE_PASS = '965b97618b7d0bf736d46900ff4b676839cf7d48302dc84c1287f3717ea76871'
STAGE = 'L2.76a-transfer-freeze'
ALPHA = .0009079402016867726


def eligible(fits):
    return (all(fits[k]['human'] <= 0. for k in ARMS)
            and fits['Token']['human'] < 0.
            and fits['Token']['alignment'] > max(0., fits['Wrong']['alignment']))


def inputs(q, known, shuffle, scores, docs, dense, opp):
    ids = np.arange(len(known))
    pool = np.unique(np.concatenate([k for k, _ in known]))
    np.testing.assert_array_equal(pool, np.arange(docs.shape[0]))
    check(np.array_equal(np.sort(shuffle), ids) and (ids != shuffle).all(), 'Wrong topics')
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

    return (q.data.reshape(-1, 64), batch, importance, np.stack(frontier),
            standard(true), standard(wrong))


def experiment(out):
    import l12_witness

    _, prior = parent('p7503', SOURCE_PASS)
    check(prior['summary']['advance'], 'Source gate')
    for k, pin in prior['code'].items():
        check(digest(CODE / k) == pin, 'Source drift ' + k)
    l12_witness.idle()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    q, rows, known, views, _ = load()
    scores, docs, _, dense = bank(rows, q)
    folder, _ = parent('d7302', PREV)
    with np.load(folder / 'fit.npz', allow_pickle=False) as z:
        common = inputs(q, known, rows['swap'], scores, docs, dense, z['bank'])
    check(np.count_nonzero(common[2]) == 5113, 'Source preferences')
    raw, stats, files = {}, {}, {}

    def gpu(v):
        return torch.as_tensor(v, dtype=torch.float64, device='cuda')

    tensors = tuple(map(gpu, common))
    for basis, arms in BASES.items():
        token, direction = views[basis]
        args = (gpu(token), gpu(direction), *tensors)
        anchor = None
        for name in (arms if basis == 'Token' else ('Human', *arms)):
            z, path, report = solve(name, args, anchor)
            if name == 'Human':
                anchor = z
            label = basis + 'Anchor' if name == 'Human' and basis != 'Token' else name
            raw[label] = z.cpu().numpy()
            raw['path_' + label] = path
            stats[label] = report
            print('Frozen', label, report, flush=True)
    chunk(out, files, 'freeze.npz', **raw)
    return dict(parent=SOURCE_PASS, source_bank=PREV, model_seed=SEED, alpha=ALPHA,
                files=files, fits=stats, torch=str(torch.__version__),
                summary=dict(ready=eligible(stats), trajectories=len(stats), questions=len(known),
                             documents=docs.shape[0], peak=torch.cuda.max_memory_allocated()))


if __name__ == '__main__':
    offline()
    run(STAGE, experiment, gpu=True)
