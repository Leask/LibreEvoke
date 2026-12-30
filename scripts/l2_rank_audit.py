"""Independent L2.11a endpoint audit. No model execution or DEV evaluation."""

import json
import sys

import numpy as np

from l1_encode import check, digest
from l2_metrics import delta
from l2_probe_run import read
from l2_rank import CELLS, MODES, RADII
from l2_rank_run import prepare, PARENT
import l2_screen as base


def within(z, y):
    mask = y[:, None] == y
    return z - (mask @ z.astype(float)) / mask.sum(1)


def metrics(z, y, t):
    """Use pairwise variances and expected discounts, not sorted ties."""
    a = z.astype(float)
    error = a - t
    gaps = error[:, None] - error
    total = (gaps ** 2).mean() / 4
    same = y[:, None] == y
    inner = ((gaps ** 2 * same).sum(1) / same.sum(1)).mean() / 4
    weight = np.array([0., .01, .1, 1.])[y]
    discount = 1 / np.log2(np.arange(len(z)) + 2.)
    discount[10:] = 0.
    ahead = (a[:, None] < a).sum(1)
    count = (a[:, None] == a).sum(1)
    d = [discount[i:i + n].mean() for i, n in zip(ahead, count, strict=True)]
    ndcg = (weight @ d) / (np.sort(weight)[::-1] @ discount)
    signed = (a[:, None] - a)[y[:, None] > y]
    strict = np.mean(.5 * (np.sign(signed) + 1))
    return np.array([total, inner, ndcg, strict])


def decompose(real, ctrl, teacher, y):
    a, b, t = (within(x, y) for x in (real, ctrl, teacher))
    covariance = np.mean((a - b) * t)
    spread = np.mean((b ** 2 - a ** 2) / 2)
    return np.array([covariance, spread])


def audit(path):
    sha = digest(path / 'receipt.json')
    check(read(path / 'done.json')['receipt'] == sha and not (path / 'failure.json').exists(),
          'Incomplete training')
    rc = read(path / 'receipt.json')
    check(rc['parent'] == PARENT and digest(path / 'lock.json') == rc['lock'], 'Provenance')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, 'Code drift: ' + k)
    db, pred, goals, support = prepare(None)
    lock = read(path / 'lock.json')
    check(lock['training_rows'] == db['rows'] and support == rc['support']
          and tuple(lock['arms']) == CELLS and tuple(lock['radii']) == RADII, 'Roster')
    diagnostics = {}
    for key in CELLS:
        for ext in ('.json', '.npz'):
            p = path / (key + ext)
            check(digest(p) == rc['files'][p.name], 'Bad endpoint')
        history = read(path / (key + '.json'))['trace']
        check([row['step'] for row in history] == list(range(1, 51))
              and [len(row['losses']) for row in history] == [4] * 49 + [3], 'Exposure')
        trace = np.array([row['layers'] for row in history])
        expected = np.arange(1, 51)[:, None] * np.array(RADII) / 50
        check(np.allclose(trace[:, :, 2], expected, atol=1.e-10, rtol=0.), 'Norm trace')
        diagnostics[key] = trace[:, :, 1].mean(0).tolist()
        with np.load(path / (key + '.npz'), allow_pickle=False) as data:
            pred[key] = data['fit']
            for x, ref in zip(('wo', 'lift'), rc['spectra'][key], strict=True):
                a = data[x].astype(float)
                eig = np.linalg.eigvalsh(a.T @ a if a.shape[0] > a.shape[1] else a @ a.T)
                check(np.isclose(eig.sum(), ref['norm'] ** 2, rtol=1.e-10)
                      and abs(eig[:-4].sum() / eig.sum() - ref['tail']) < 1.e-10, 'Spectrum')
    cuts = db['sizes'].cumsum()[:-1]
    y = np.split(db['y'], cuts)
    scores = {k: np.split(v, cuts) for k, v in pred.items()}
    results = {}
    for key, values in scores.items():
        m = np.array([metrics(*items) for items in zip(values, y, goals['Order'], strict=True)])
        ref = rc['fit'][key]
        want = [ref[x] for x in ('total', 'within', 'ndcg', 'strict')]
        check(np.allclose(m.mean(0), want, atol=1.e-12, rtol=0.), 'Metrics')
        results[key] = m[:, 1]
    parts = {}
    for mode in MODES:
        real = mode + 'Order'
        for control in ('Permute', 'Grade'):
            alt = mode + control
            x = np.array([decompose(*row) for row in
                          zip(scores[real], scores[alt], goals['Order'], y, strict=True)])
            diff = results[alt] - results[real]
            check(np.allclose(x.sum(1), diff, atol=1.e-12, rtol=0.), 'Identity accounting')
            check(np.allclose(delta(diff, np.zeros_like(diff))['ci'], rc['gaps'][mode][control]['ci'],
                              atol=1.e-12, rtol=0.), 'Resampling')
            parts[alt] = dict(covariance=float(x[:, 0].mean()), spread=float(x[:, 1].mean()))
    return dict(run=sha, projection=diagnostics, parts=parts,
                code={'l2_rank_audit.py': digest(base.CODE / 'l2_rank_audit.py')})


if __name__ == '__main__':
    name, = sys.argv[1:]
    check(name.isalnum(), 'Name')
    print(json.dumps(audit(base.ROOT / 'results' / name), allow_nan=False))
