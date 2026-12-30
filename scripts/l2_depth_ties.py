"""Post-hoc accounting, not a deployable teacher or a selection rule."""

import hashlib
import json
from pathlib import Path

import numpy as np

from l2_metrics import delta, evaluate

PARENT = '41d9c24c4dd17ca3d59f681b5236ecca9f41855a40b9358b211aeb32c3029921'


def ordered(rank, tie):
    if rank.shape != tie.shape or rank.ndim != 1 or not np.isfinite(rank + tie).all():
        raise ValueError('Invalid depth order')
    _, group = np.unique(np.column_stack([rank, -tie]), axis=0, return_inverse=True)
    return -group.ravel()


def split(data):
    lengths, grades = data['sizes'], data['grade']
    fine = data['WeMM']
    rank = data['WeMM_rank']
    old = data['Weight']
    before = data['Weight_rank']
    totals = dict(unchanged=0, above_both=0, above_teacher=0, multiple_above=0,
                  strict=0, teacher_tied=0, teacher_top_tied=0)
    orders = []
    for n, end in zip(lengths, lengths.cumsum(), strict=True):
        sl = slice(end - n, end)
        r, ref, y, teacher, student = rank[sl], before[sl], grades[sl], fine[sl], old[sl]
        totals['unchanged'] += int((r == ref).sum())
        totals['above_both'] += int(((r == 0) & (ref == 0)).sum())
        totals['above_teacher'] += int((r == 0).sum())
        totals['multiple_above'] += int((r == 0).sum() >= 2)
        i, j = np.where(y[:, None] > y)
        totals['strict'] += len(i)
        totals['teacher_tied'] += int((r[i] == r[j]).sum())
        totals['teacher_top_tied'] += int(((r[i] == 0) & (r[j] == 0)).sum())
        orders.append(np.stack([
            ordered(r, student), ordered(r, np.where(r == 0, teacher, student)), ordered(r, teacher)
        ]))
    x, top, all_ties = np.hstack(orders)
    w, a, b, c, t = [evaluate(v, grades, lengths)[:, 0] for v in (old, x, top, all_ties, fine)]
    if not np.allclose(c, t, atol=1.e-13, rtol=0.):
        raise ValueError('Inconsistent teacher order from full vs local scores')
    return dict(counts=totals, observable=delta(a, w), top_ties=delta(b, a),
                other_ties=delta(t, b), total=delta(t, w))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root):
    p = root / 'results/d3501'
    data = json.loads((p / 'receipt.json').read_text())
    if ((p / 'failure.json').exists() or sha(p / 'receipt.json') != PARENT
            or json.loads((p / 'done.json').read_text())['receipt'] != PARENT):
        raise ValueError('Missing parent')
    result = dict(parent=PARENT, code={f.name: sha(f) for f in (Path(__file__), Path(__file__).with_name(
        'l2_metrics.py'))})
    for k in ('fit', 'rest'):
        path = p / (k + '.npz')
        if data['files'][path.name] != sha(path):
            raise ValueError('Score drift')
        with np.load(path, allow_pickle=False) as f:
            result[k] = split(dict(f))
    return result


if __name__ == '__main__':
    print(json.dumps(run(Path(__file__).resolve().parents[2]), allow_nan=False))
