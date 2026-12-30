"""Post-hoc L2.2c attribution. Read verified exposed TRAIN scores only."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_softmax

from l2_factor import ARMS, plan, summarize
from l2_metrics import delta


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def losses(scores, grades, teacher, lengths):
    """Replicate the objective in FP64; all-tie lists were excluded in training."""
    check(scores.shape == grades.shape == teacher.shape == (int(lengths.sum()),),
          'Row alignment')
    check(np.isfinite(scores).all() and np.isfinite(teacher).all()
          and (lengths > 0).all(), 'Scores and lengths')
    result = []
    for end, n in zip(lengths.cumsum(), lengths):
        span = slice(end - n, end)
        g = grades[span]
        z = scores[span].astype(float)
        w = teacher[span].astype(float)
        hi, lo = np.where(g[:, None] > g)
        if not hi.size:
            continue
        terms = []
        for level in np.unique(g):
            mask = g == level
            if mask.sum() >= 2:
                log_p = log_softmax(w[mask])
                logits = z[mask]
                p = np.exp(log_p)
                log_q = log_softmax(logits)
                teacher_kl = p @ (log_p - log_q)
                flat_kl = -np.log(len(p)) - log_q.mean()
                alignment = (p - 1. / len(p)) @ logits
                constant = p @ log_p + np.log(len(p))
                check(abs(teacher_kl - (constant + flat_kl - alignment)) < 1.e-9,
                      'KL decomposition')
                # Use negative alignment so all columns are minimized.
                terms.append((teacher_kl, flat_kl, -alignment))
        result.append([np.logaddexp(0., z[lo] - z[hi]).mean(),
                       *(np.mean(terms, axis=0) if terms else [np.nan] * 3)])
    check(result, 'No strict rows')
    return np.array(result)


def diagnose(values, grades, teacher, lengths):
    data = {a: losses(v['mixed'], grades, teacher, lengths) for a, v in values.items()}
    changes = {}
    for j, field in enumerate(('strict', 'within', 'flat', 'negative_alignment')):
        mask = np.isfinite(data['zero'][:, j])
        check(mask.any() and all(np.array_equal(mask, np.isfinite(m[:, j]))
                                 for m in data.values()), 'Unpaired lists')
        x = {a: v[mask, j] for a, v in data.items()}
        pairs = [('D', 'C'), ('D', 'T'), ('D', 'zero'), ('B', 'A'), ('B', 'S')]
        changes[field] = dict(
            lists=int(mask.sum()), losses={a: float(v.mean()) for a, v in x.items()},
            # Positive means lower loss, matching the direction of delta's better count.
            reductions={a + '-' + b: delta(x[b], x[a]) for a, b in pairs})
    return changes


def replay(root):
    p = root / 'results/c01'
    h = digest(p / 'receipt.json')
    check(not (p / 'failure.json').exists() and read(p / 'done.json')['receipt'] == h,
          'Run incomplete')
    rc = read(p / 'receipt.json')
    lock = read(p / 'lock.json')
    check(digest(p / 'lock.json') == rc['lock'] and lock['fit'] == 256
          and lock['dev'] == 1536 and lock['seed'] == 22021, 'Protocol')
    parent = p.parent / 'p01'
    check(lock['parent'] == digest(parent / 'receipt.json') ==
          '480e4c65a6e704dace8baf142427ab4b7a98c307248ca6efc4fb89c162cc3b43', 'Parent')
    src = p.parent / 'r3/2048'
    budget = p.parent / 'b01'
    check(digest(budget / 'lock.json') ==
          'a511a4a3bd40c81b9e44062eafdd69a1052661dc44443ae5fc1fe06785a0c782'
          and read(budget / 'lock.json')['parent'] == digest(src / 'receipt.json')
          and digest(src / 'jp.npz') == read(src / 'receipt.json')['markets']['jp']['sha'],
          'Source')
    with np.load(src / 'jp.npz', allow_pickle=False) as data:
        lengths = data['length']
        start = lengths[:1536].sum()
        grades, teacher = data['grade'][start:], data['teacher'][start:]
        end = lengths[:256].sum()
        rows, shuffled = plan(data['grade'][:end], data['teacher'][:end], lengths[:256], 22022)
    check(len(lengths) == 2048 and len(rows) == 199 and [list(r) for r in rows]
          == lock['training_rows'] and sha256(shuffled.tobytes()).hexdigest() == lock['shuffle'],
          'Training plan')
    values = {}
    for a in ['zero', *ARMS]:
        stats = rc['stats'][a]
        check(digest(p / (a + '.npz')) == stats['scores'], 'Scores ' + a)
        with np.load(p / (a + '.npz'), allow_pickle=False) as data:
            values[a] = dict(data)
        arm = read(p / (a + '.json'))
        if a == 'zero':
            check(arm == stats, 'Zero')
            continue
        check(arm['stats'] == stats and stats['first'] == rc['first'][ARMS[a][1]]
              and [r[0] for r in arm['losses']] == [r[0] for r in rows], 'Update ' + a)
        path = p / (a + '-weights.npz')
        check(digest(path) == stats['weights'], 'Weights ' + a)
        with np.load(path, allow_pickle=False) as data:
            check(sum(w.size for w in data.values()) == 11264 and
                  all(np.isfinite(w).all() for w in data.values()), 'Adapters ' + a)
    actual = summarize(values, grades, lengths[1536:], rc['stats'])
    check(all(rc[k] == v for k, v in actual.items()), 'Metric replay')
    return dict(receipt=h, result=actual, diagnostics=diagnose(values, grades, teacher, lengths[1536:]))


if __name__ == '__main__':
    print(json.dumps(replay(Path(sys.argv[1])), allow_nan=False, indent=2))
