"""Select actions from A, archive them, never use B rankings for selection."""

from contextlib import chdir
from itertools import combinations
from pathlib import Path
import json
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l113_run import linkage
from l113_teacher import broad, solve
from l114_complete import RUN, identity
from l114_score import allocate
from l114_train import groups, parent
from l115_moves import FIELDS, action, gates, neighbors

PRIOR = 'e4bfdc0c651c1919fe04dd01396ec932744ab5b0cffae965be4ecbd7a7bbdbf0'
SEEDS = list(range(11500, 11504))
BLOCKS = list(combinations(range(4), 2))


def config():
    files = ('l1-15-exchange.md', 'l115_moves.py', 'l115_run.py')
    return dict(parent=PRIOR, seeds=SEEDS, source='4930e9d8003f57459f86b2c1cf8b62604b0b174a',
                files={f: digest(Path(__file__).with_name(f)) for f in files})


def inputs():
    with chdir('../share-v114'):
        check(digest(RUN / 'report.json') == PRIOR, 'Parent score')
        check(json.loads((RUN / 'lock.json').read_text()) == identity(), 'Parent code')
        src, f, db, docs, lex = parent()
        path = OUT / 'fixed.npz'
        check(digest(path) == receipt('fit')['files'][str(path)], 'Parent arrays')
        with np.load(path, allow_pickle=False) as old:
            for k in ('ids', 'row', 'strength', 'x', 'g', 'e', 'lex', 'alpha'):
                check(np.array_equal(old[k], f[k]), k)
    return src, f, db, docs, lex


def partition(db, seed):
    family = db['family']
    bucket = np.random.default_rng(seed).integers(4, size=family.max() + 1)[family]
    left, right = bucket[db['edges'][:, 2:]].T
    b = np.where(left == right, (left + 1) % 4, right)
    owner = np.full(len(left), -1, int)
    for k, (i, j) in enumerate(BLOCKS):
        use = (np.minimum(left, b) == i) & (np.maximum(left, b) == j)
        owner[use] = k
    check((owner >= 0).all(), 'Unscored reversal')
    return bucket, owner


def fold(db, bucket, owner, k):
    held = np.isin(bucket, BLOCKS[k])
    use = ~held[db['pairs'][:, 1:]].any(1)
    a = db['family'][db['pairs'][use, 1:]]
    b = db['family'][db['edges'][owner == k, 2:]]
    check(held[db['edges'][owner == k, 2:]].all() and not np.intersect1d(a, b).size, 'Pool leak')
    return use


def contrasts(src, f, db, docs, lex):
    """Cache raw differences by query; select A rows before searching."""
    pairs = db['pairs']
    offsets = np.searchsorted(pairs[:, 0], f['ids'])
    offsets = np.r_[offsets, len(pairs)]
    result = []
    for n, qid in enumerate(f['ids']):
        sl = slice(offsets[n], offsets[n + 1])
        check((pairs[sl, 0] == qid).all(), 'Unknown query')
        ids, rev = np.unique(pairs[sl, 1:].ravel(), return_inverse=True)
        pos, neg = rev.reshape(-1, 2).T
        x = docs[ids][:, f['atoms'][n]].toarray().astype('d')
        y = (lex[ids] @ src[2][0][qid].T).toarray().ravel().astype('d')
        result.append((sl, x[pos] - x[neg], f['alpha'] * (y[pos] - y[neg]),
                       db['family'][pairs[sl, 1:]]))
    return result


def null_map(origins, rng):
    out = np.arange(len(origins))
    for token in np.unique(origins):
        ids = np.flatnonzero(origins == token)
        cycle = rng.permutation(ids)
        out[cycle] = np.roll(cycle, 1)
    return out


def select(q, anchor, use, bank, index):
    rng = np.random.default_rng(115100 + index)
    rows, signed = [], []
    for n, (sl, diff, lex, families, candidates, perm) in enumerate(bank):
        mask = use[sl]
        args = candidates, diff[mask], lex[mask], families[mask], perm, rng
        rows.append(action(q[n], np.zeros_like(q[n]), True, *args))
        signed.append(action(q[n], anchor[n], False, *args))
    return np.asarray(rows), np.asarray(signed)


def main():
    from clearml import Task

    torch.set_num_threads(2)
    idle()
    check(not (OUT / 'lock.json').exists(), 'Existing run')
    src, f, db, docs, lex = inputs()
    q = f['strength'].astype('d')
    check(np.array_equal(q, q.astype('f2')) and (q > 0.).all(), 'FP16 input')
    rng = np.random.default_rng(11501 + 1000)
    bank = [(*r, neighbors(w, t, rng), null_map(t, rng))
            for r, w, t in zip(contrasts(src, f, db, docs, lex), q, f['origins'], strict=True)]
    idle()
    bind(OUT / 'lock.json', config())
    linear = broad(src, f, db['pairs'], docs, lex, 'cuda')
    path = OUT / 'fixed.npz'
    np.savez_compressed(path, q=q, group=groups(f)[0], links=linkage(db),
                        **{k: f[k] for k in ('ids', 'row', 'g', 'sem', 'lex', 'alpha', 'x', 'origins')})
    files, metrics, errors = {path.name: digest(path)}, {}, []
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.15 Pool exchange',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    start = time.monotonic()
    try:
        task.connect(config())
        for rep, seed in enumerate(SEEDS):
            bucket, owner = partition(db, seed)
            for k in range(len(BLOCKS)):
                ix = rep * len(BLOCKS) + k
                use = fold(db, bucket, owner, k)
                target, err = solve(linear, use, len(q))
                errors.append(err)
                anchor = allocate(q, np.sign(target), abs(target).sum(1))
                direct, signed = select(q, anchor, use, bank, ix)
                path = OUT / f'actions-{ix}.npz'
                check(not path.exists(), 'Existing fold')
                np.savez_compressed(path, direct=direct, signed=signed, anchor=anchor,
                                    ix=np.flatnonzero(owner == k))
                files[path.name] = digest(path)
                print(ix, int(use.sum()), round(time.monotonic() - start, 1))
                for name, values in [('direct', direct), ('signed', signed)]:
                    decisions = gates(dict(zip(FIELDS, values.T, strict=True)))
                    for key, active in decisions.items():
                        val = float(active.mean())
                        metrics.setdefault(name + '-' + key, []).append(val)
                        task.get_logger().report_scalar(name, key, val, iteration=ix)
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    bind(OUT / 'selection.json', dict(lock=digest(OUT / 'lock.json'), files=files, trace=trace,
                                      residual=max(errors), metrics=metrics,
                                      seconds=time.monotonic() - start))


if __name__ == '__main__':
    main()
