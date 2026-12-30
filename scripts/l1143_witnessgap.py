"""Can a frozen witness identify genuine errors and improve rankings?"""

import numpy as np

from l1_encode import check
from l155_mixture import solve
from l1139_reciprocal import ndcg
from l1142_gaptest import compare, gap_columns, learn, predict

ARMS = ('soft', 'teacher', 'mixture')


def ranking(grades, edges, scores):
    i, j = edges.T
    check((i // 8 == j // 8).all() and (grades.flat[i] > grades.flat[j]).all(), 'Edges')
    check(scores.shape == (3, grades.size) and np.isfinite(scores).all(), 'Scores')
    q, idx, count = np.unique(i // 8, return_inverse=True, return_counts=True)
    check(len(q) > 1, 'One question')
    margins = scores[:, i] - scores[:, j]
    wins = margins > 0.
    accuracy = np.stack([np.bincount(idx, v) / count for v in wins])
    dcg = ndcg(grades[q], scores.reshape(3, -1, 8)[:, q])
    diff = accuracy[2] - accuracy[0]
    worst = float((diff.sum() - diff.max()) / (len(q) - 1))
    arms = {}
    for k, arm in enumerate(ARMS):
        arms[arm] = dict(acc=float(accuracy[k].mean()), ndcg=float(dcg[k].mean()),
                         wins=int(wins[k].sum()), ties=int((margins[k] == 0.).sum()),
                         saved=int((wins[k] & ~wins[0]).sum()),
                         lost=int((~wins[k] & wins[0]).sum()))
    return dict(questions=len(q), pairs=len(i), arms=arms, worst=worst)


def calibrate(scores, pairs):
    a, b = pairs.T
    x = scores[:, a].T - scores[:, b].T
    w, rec = solve(x, np.full(len(a), 1. / len(a)), [0, 1])
    check(w.max() > 0., 'Empty mixture')
    return w, rec


def conditional(scores, pairs, key, sign):
    g = gap_columns(scores[0], pairs, key, sign)
    a, b = pairs.T
    x = (scores[1, a] - scores[1, b]) * sign
    return key, sign, g, x[:, None]


def transfer(src, dst, prior):
    _, panels, source, train = src
    y, target, scores, test = dst
    model = learn(*train)
    key, sign, g, x = test
    info = compare(key, sign, predict(model, g, x))
    for name in ('questions', 'errors', 'matched', 'controls'):
        check(info[name] == prior[name], name)
    for arm in ('raw', 'relative', 'gap'):
        check(abs(info['auc'][arm] - prior['auc'][arm]) < 1.e-10, arm)
    coef = float(model['joint'][-1])
    weights, rec = calibrate(source, panels['matched'])
    v = np.vstack([scores, weights @ scores])
    remainder = np.vstack([target['unused'], target['single']])
    all_edges = np.vstack([target['selected'], remainder])
    check(len(np.unique(all_edges, axis=0)) == len(all_edges), 'Duplicates')
    all_rows = ranking(y, all_edges, v)
    other = ranking(y, remainder, v)
    full, rest = all_rows['arms'], other['arms']
    gate = dict(signal=info['passed'] and coef > 0.,
                accuracy=all_rows['worst'] > 1.e-12,
                top=full['mixture']['ndcg'] + 1.e-12 >= full['soft']['ndcg'],
                outside=rest['mixture']['acc'] + 1.e-12 >= rest['soft']['acc'])
    return dict(coef=coef, model=rec, weights=weights.tolist(), diagnostic=info,
                overall=all_rows, outside=other, gate=gate, passed=all(gate.values()))
