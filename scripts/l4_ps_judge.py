"""Offline polarity contrasts for fit families only, no mined negatives."""

from pathlib import Path
import sys

import numpy as np

from l4_judge import interval, logits
from l4_kp_eval import frozen
from l4_ps_encode import data, parent, request, texts
from l4_run import check, save
from l4_score import encoded

TASK = ('Is this argument evidence for the requested side of the given claim? '
        'An argument taking the opposite side is not relevant even on the same topic.')


def cohort(name, pin, dev=False):
    path, _, _ = parent(name, pin, 'bank')
    docs, rows = data()
    panel = texts(docs, rows, False)
    qi = [i for i, r in enumerate(rows) if r['dev'] == dev]
    di = [i for i, d in enumerate(docs) if dev or d['fit']]
    mapping = {j: pos for pos, j in enumerate(di)}
    items = [dict(rows[i], **{k: [mapping[j] for j in rows[i][k]]
                              for k in ('positive', 'negative')}) for i in qi]
    check(len(items) == 3 * (32 if dev else 48), 'Split')

    def select(role, index):
        return {k: a[index] for k, a in encoded(path, role, panel[role]).items()
                if k in ('weights', 'keys', 'context')}

    return [docs[j] for j in di], items, select('query', qi), select('document', di)


def triplets(rows):
    for i in range(0, len(rows), 3):
        a, b, both = rows[i:i + 3]
        check(a['group'] == b['group'] == both['group']
              and a['positive'] == b['negative'] and b['positive'] == a['negative']
              and set(a['positive']).isdisjoint(b['positive'])
              and sorted(a['positive'] + b['positive']) == both['positive'], 'Directions')
        yield i, a['positive'], b['positive'], both['positive']


def pair_stats(scores, rows):
    stats = []
    for i, a, b, _ in triplets(rows):
        x = scores[i, a, None] - scores[i, b]
        y = scores[i + 1, b] - scores[i + 1, a, None]
        check(np.isfinite([x, y]).all(), 'Unscored pair')
        stats.append([.5 + .25 * (np.sign(x) + np.sign(y)).mean(),
                      ((x > 0) & (y > 0)).mean(), ((x < 0) & (y < 0)).mean()])
    return np.asarray(stats)


def audit(matrices, rows):
    rates = {k: pair_stats(s, rows) for k, s in matrices.items()}
    t = rates['teacher']
    test = {k: interval(t[:, 0] - rates[k][:, 0]) for k in ('F', 'sae', 'blank', 'swap')}
    test['chance'] = interval(t[:, 0] - .5)
    passed = all(v[1] > 0 for v in test.values()) and t[:, 1].mean() > rates['F'][:, 1].mean()
    return dict(rates={k: a.mean(0).tolist() for k, a in rates.items()},
                gains=test, admitted=bool(passed))


def main(out, name, pin):
    docs, rows, q, d = cohort(name, pin)
    matrices, _, _ = frozen(docs, rows, q, d)
    pairs, tasks = [], []
    for i, _, _, ids in triplets(rows):
        for j in ids:
            check(docs[j]['fit'] and not rows[i]['dev']
                  and docs[j]['group'] == rows[i]['group'], 'Held teacher input')
            pairs.append((i, j))
            for query in (rows[i]['query'], rows[i + 1]['query'], request(0, ''), request(1, '')):
                tasks.append((query, docs[j]['text']))
    check(len(pairs) == 393, 'Unknown source')
    scores, meta = logits(tasks, instruction=TASK)
    for k in ('teacher', 'raw', 'blank', 'swap'):
        matrices[k] = np.full_like(matrices['F'], np.nan)
    for (i, j), (a, b, x, y) in zip(pairs, scores.reshape(-1, 4), strict=True):
        matrices['raw'][i:i + 2, j] = [a, b]
        for k, value in [('teacher', a - b), ('swap', b - a), ('blank', x - y)]:
            matrices[k][i:i + 2, j] = [value, -value]
    result = audit(matrices, rows)
    links = [matrices['sae'][i:i + 2, j] > 0 for i, j in pairs]
    save(out / 'summary.json', dict(result, bank=pin, linked=int(np.sum(links)), calls=len(tasks),
                                    **meta))
    if result['admitted']:
        np.save(out / 'difference.npy', matrices['teacher'], allow_pickle=False)


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
