"""Compare query supervision sources on a single fixed set of probes."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence, expected
from l1216_companions import score, transfer
from l1258_atomridge import ARMS, encode

SIZES = (32, 256, 2048)
FIELDS = ('wins', 'net', 'private', 'direction')
SITES = ('es', 'jp')


def response(data):
    w, ids, _, h = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).ravel()
    diff = h * y[:, None]
    radius = np.array([v @ transfer(k, m, v)[0] for k, m, v in zip(ids, w, diff, strict=True)])
    check((radius >= 0.).all(), 'Radius')
    return diff, radius


def normalized(diff, radius, steps):
    delta = (diff * steps).sum(1)
    check((abs(delta) <= radius + 1.e-12).all(), 'Infeasible score')
    return np.divide(delta, radius, out=np.zeros_like(delta), where=radius > 0.)


def replay(data, model, oracle):
    steps, signal = encode(data['qi'], data['qw'], model)
    summary, arrays = score(data, steps)
    diff, radius = oracle
    controls = np.stack([normalized(diff, radius, steps[k]) for k in ARMS], axis=1)
    learned = {}
    for i, k in enumerate(ARMS):
        learned[k] = {f: summary[k][f] for f in FIELDS[:3]}
        learned[k]['direction'] = float(controls[:, i].mean())
    margins = np.stack([arrays['margin_' + k] for k in ('context', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    private = .5 * (summary['context']['private'] + summary['reverse']['private'])
    learned['fair'] = dict(wins=float(wins), net=float(net), private=private, direction=0.)
    info = dict(learned=learned, active=int((np.rint(signal[:, 0] * 2 ** 32) != 0).sum()),
                repairs=summary['context']['repairs'], lost=summary['context']['loss'])
    return info, dict(signal=signal, actions=np.stack([steps[k] for k in ARMS], axis=1), controls=controls)


def gate(local, foreign, start):
    current = local['context']
    rivals = [row for k, row in local.items() if k != 'context']
    rivals.extend([foreign['context'], start['context']])
    test = {k: current[k] > max(r[k] for r in rivals) for k in ('wins', 'net')}
    test['private'] = current['private'] >= max(local['base']['private'], local['raw']['private'],
                                               foreign['context']['private'])
    return test
