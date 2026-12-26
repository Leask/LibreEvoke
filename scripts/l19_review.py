"""Post-lock diagnostics. Old teacher scores are observers, not rank inputs."""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_data import paired
from l13_scores import SEEDS
from l15_slates import DATA, OUT, receipt
from l18_train import load
from l19_eval import DISCOUNT, assess, encode_side, labels
from l19_head import ARMS, STATES, bm25, network
from l19_train import SIGNALS, config


def direction(score):
    return score[:, :, None] - score[:, None, :]


def analyze(base, student, teacher, y, mask):
    """One orientation per judged pair; ties are not reversals."""
    known = mask[:, :, None] & mask[:, None, :] & (direction(y) > 0)
    s, b, t = map(direction, [student, base, teacher])
    gains = known & (b < 0) & (t > 0)
    costs = known & (b > 0) & (t < 0)
    return dict(good_teacher=int(gains.sum()), bad_teacher=int(costs.sum()),
                fixed=int((gains & (s > 0)).sum()), broken=int((costs & (s < 0)).sum()),
                net=int(((s > 0) & known).sum() - ((b > 0) & known).sum()),
                correct=int(((s > 0) & known).sum()), total=int(known.sum()))


def replay(name, record, rows):
    path = DATA / (name + '-ranks.npz')
    check(digest(path) == record['sha'], 'Ranking changed')
    exact = 1. if name == 'esci' else 3.
    ideal = np.array([sum(v * w for v, w in zip(sorted(y.values(), reverse=True), DISCOUNT))
                      for y in rows])
    valid = ideal > 0
    strict = [{k: float(v == exact) for k, v in y.items()} for y in rows]
    best = np.array([DISCOUNT[:int(sum(y.values()))].sum() for y in strict])
    keys = ['base', 'base32'] + [f'{a}-{s}' for a in (*ARMS, 'R32') for s in SEEDS]
    high = {}
    with np.load(path, allow_pickle=False) as z:
        check(len(z.files) == 2 * len(keys), 'Missing ranks')
        for mode in ('raw', 'hybrid'):
            for key in keys:
                ids = z[key + '_' + mode]
                check(ids.shape == (len(rows), 100) and ids.min() >= 0 and
                      ids.max() < record['documents'] and
                      (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), 'Invalid top100')
                values = assess(ids, rows, ideal)
                ref = 'base32' if key.startswith(('base32', 'R32-')) else 'base'
                mean = np.array(record[mode]['means'][ref])
                if key != ref:
                    mean += record[mode]['seeds'][key]
                check(np.allclose(values[valid].mean(0), mean, atol=1.e-10, rtol=0.), 'Replay')
                if mode == 'hybrid':
                    high[key] = assess(ids, strict, best)[best > 0].mean(0).tolist()
    return dict(replayed=len(keys) * 2, strict=high, valid=int((best > 0).sum()))


def inspect(name, record, models, alpha):
    selected, rows = labels(name)
    replayed = replay(name, record, rows)
    with chdir(SIGNALS):
        ds, _, teacher = load('eval' if name == 'esci' else 'wands')
    ids = ds['ids']
    check(len(ids) == len(rows) and ids.min() >= 0, 'Coverage')
    y = np.array([[r.get(j, 0.) for j in ii] for r, ii in zip(rows, ids, strict=True)])
    mask = np.array([[j in r for j in ii] for r, ii in zip(rows, ids, strict=True)])
    check(np.array_equal(mask, ds['judged']) and np.allclose(y, ds['gains']), 'Judgments')

    def matrix(q, d):
        ix = np.repeat(np.arange(len(ids)), ids.shape[1])
        return paired(q, d, ix, ids.ravel()).reshape(ids.shape)

    lex = matrix(*bm25(name, selected)) * alpha
    qs = {k: v[selected] for k, v in encode_side(name, 'query', models).items()}
    docs = encode_side(name, 'document', models)
    base = matrix(qs['base'], docs['base']) + lex
    report = {}
    for k in models:
        full = matrix(qs[k], docs[k]) + lex
        report[k] = analyze(base, full, teacher, y, mask)
        if k.startswith('R-'):
            for role, q, d in [('q', qs[k], docs['base']), ('d', qs['base'], docs[k])]:
                report[role + k] = analyze(base, matrix(q, d) + lex, teacher, y, mask)
    return dict(**replayed, pairs=report, native=analyze(base, base, teacher, y, mask),
                teacher=analyze(base, teacher, teacher, y, mask))


def review():
    torch.set_num_threads(1)
    audit, lock = receipt('audit'), receipt('lock')
    check(lock['config'] == config() and audit['lock'] == digest(OUT / 'lock.json'), 'Lock')
    idle()
    models = {}
    for k, sha in lock['states'].items():
        path = STATES / (k + '.pt')
        check(digest(path) == sha, k)
        m = network()
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        models[k] = m.eval().cuda()
    results = {}
    for name, panel in audit['panels'].items():
        results[name] = inspect(name, panel, models, lock['stats']['alpha'])
        print(name, results[name]['native'])
    bind(OUT / 'review.json', dict(results=results, audit=digest(OUT / 'audit.json'),
                                   code=digest(Path(__file__))))


if __name__ == '__main__':
    review()
