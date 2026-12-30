"""L2.8a post-hoc accounting. No score changes in the retrieval evaluator."""

import json
from pathlib import Path
import sys

import numpy as np

from l1_encode import check, digest
from l2_assignment_fit import artifacts
from l2_basis import ARMS, PILOT
from l2_probe_run import read
import l2_screen as base


def decompose(old, new, grade):
    """Split softplus improvement between list scale and normalized gaps."""
    old, new = old.astype(float), new.astype(float)
    if not np.isfinite([old, new]).all() or min(old.std(), new.std()) <= 0.:
        raise ValueError('Degenerate scale')
    scale = new.std() / old.std()
    hi, lo = np.where(grade[:, None] > grade)
    if not len(hi):
        raise ValueError('No strict preference')
    x = old[hi] - old[lo]
    y = new[hi] - new[lo]
    losses = np.logaddexp(0., -np.array([x, x * scale, y / scale, y])).mean(axis=1)
    initial, size, direction, final = losses
    radial = ((initial - size) + (direction - final)) / 2
    shape = ((initial - direction) + (size - final)) / 2
    return [initial, final, radial, shape, scale]


def audit(out, evaluation):
    rc = read(evaluation / 'receipt.json')
    for p in (out, evaluation):
        check(not (p / 'failure.json').exists()
              and digest(p / 'receipt.json') == read(p / 'done.json')['receipt'], 'Bad receipt')
    check(digest(out / 'receipt.json') == rc['parent'], 'Bad parent')
    run = read(out / 'receipt.json')
    check(digest(out / 'lock.json') == run['lock'], 'Bad panel')
    lock = read(out / 'lock.json')
    _, _, _, labels = base.panel('jp', 2048, lock['config'])
    _, _, scores = artifacts()
    for arm in ARMS:
        path = out / (arm + '.json')
        check(digest(path) == run['files'][arm], 'Manifest')
        fit = out / arm / 'fit.npy'
        check(digest(fit) == read(path)['files']['fit.npy'], 'Fit scores')
        scores[arm] = np.load(fit, allow_pickle=False)
    grades = [labels[a:b] for _, a, b in lock['training_rows']]
    cuts = np.cumsum([len(y) for y in grades])[:-1]
    start = np.split(scores['zero'], cuts)
    data = {}
    for arm in ('C', *ARMS):
        rows = np.array([decompose(x, y, g) for x, y, g in
                         zip(start, np.split(scores[arm], cuts), grades, strict=True)])
        data[arm] = {}
        for key, z in [('pilot', rows[:PILOT]), ('rest', rows[PILOT:]), ('all', rows)]:
            values = z.mean(0)
            expected = [rc['fit'][k][key]['loss'] for k in ('zero', arm)]
            check(np.allclose(values[:2], expected, atol=1.e-12, rtol=0.)
                  and abs(values[0] - values[1] - values[2] - values[3]) < 1.e-12, 'Loss drift')
            data[arm][key] = dict(zip(('zero', 'final', 'scale', 'shape', 'ratio'), values.tolist(), strict=True))
    return dict(parent=digest(evaluation / 'receipt.json'), arms=data,
                code={Path(__file__).name: digest(Path(__file__))})


if __name__ == '__main__':
    a, b = sys.argv[1:]
    check(a.isalnum() and b.isalnum(), 'Run names')
    print(json.dumps(audit(base.ROOT / 'results' / a, base.ROOT / 'results' / b), allow_nan=False))
