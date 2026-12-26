"""Post-lock reversal tests and independent full-catalog sparse retrieval."""

from contextlib import chdir

import numpy as np
import torch

from l1_encode import bind, check, digest
from l11_metrics import lexical as text_bm25, work
from l12_witness import idle
from l13_scores import SEEDS
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l19_budget import hybrid
from l19_eval import encode_side, labels
from l19_head import bm25
from l110_eval import metrics, read_models
from l110_fresh import fingerprint, judgments
from l110_train import OLD
from l111_data import build
from l111_pairs import ARMS, calibrate, diagnostic, lexical, margins, project, radial, read, weights
from l111_train import config


def interval(x):
    """Resample independent components (or whole retrieval queries)."""
    check(len(x) > 0, 'Nothing to resample')
    rng = np.random.default_rng(11104)
    draws = [x[rng.integers(len(x), size=(100, len(x)))].mean(1) for _ in range(40)]
    return dict(mean=float(x.mean()), ci=np.quantile(np.concatenate(draws), [.025, .975]).tolist())


def combine(values, arms):
    out = dict(base=values['base'])
    for k in (*arms, 'R'):
        out[k] = np.mean([values[f'{k}-{s}'] for s in SEEDS], axis=0)
    return out


def side(name, role, models):
    with chdir(OLD if name == 'wands' else '.'):
        result = encode_side(name, role, models)
    for s in SEEDS:
        result[f'R-{s}'] = radial(result['base'], result[f'X-{s}'])
    return result


def extract(rows, group):
    _, ix = np.unique(group, return_inverse=True)
    counts = np.bincount(ix)

    def total(k):
        return np.bincount(ix, weights=rows[k])

    n = total('eligible')
    valid = n > 0
    net = (total('fixed') - total('lost'))[valid] / n[valid]
    return np.stack([total(k) / counts for k in ('joint', 'single', 'signed')], axis=1), net


def crossed(lock, models):
    q, d = [side('cross', role, models) for role in ('query', 'document')]
    alpha = lock['stats']['calibration']['alpha']
    cal, g = read('cal')
    fit, f = read('fit')
    w = weights(f)
    bm = lexical()
    b, l = margins(q['base'], d['base'], fit), margins(*bm, fit)
    lex = margins(*bm, cal)
    refit, energy = {}, {}
    for k in q:
        refit[k] = calibrate(margins(q[k], d[k], cal), lex, g, lock['config']['original'])['alpha']
        actual = margins(q[k], d[k], fit) - b
        pred = project(b, l, actual, w)
        denom = float(w @ (actual ** 2).mean(1))
        energy[k] = float(w @ (pred ** 2).mean(1)) / max(denom, 1.e-20)
    check(refit['base'] == alpha, 'Calibration drift')
    bind(OUT / 'calibration.json', dict(refit=refit, projected_share=energy,
                                        lock=digest(OUT / 'lock.json')))
    test, groups = read('hold')
    native, bm_gap = margins(q['base'], d['base'], test), margins(*bm, test)
    fixed, net, adjusted, counts = {}, {}, {}, {}
    saved = dict(lexical=bm_gap, groups=groups)
    for k in q:
        sem = margins(q[k], d[k], test)
        saved[k] = sem
        values = diagnostic(native, bm_gap, sem, alpha)
        fixed[k], net[k] = extract(values, groups)
        counts[k] = [int(values[x].sum()) for x in ('fixed', 'lost')]
        adjusted[k], _ = extract(diagnostic(native, bm_gap, sem, refit[k]), groups)
    path = DATA / 'hold-margins.npz'
    np.savez_compressed(path, **saved)
    result = dict(sha=digest(path), counts=counts, eligible=int(values['eligible'].sum()),
                  eligible_groups=len(net['base']), calibration=digest(OUT / 'calibration.json'))
    result['net'] = {k: interval(v) for k, v in combine(net, ARMS).items()}
    for name, scores in [('fixed', fixed), ('refit', adjusted)]:
        variants = combine(scores, ARMS)
        pairs = [(k, 'base') for k in variants if k != 'base']
        pairs += [('X', k) for k in ('R', 'O', 'N', 'A', 'U')]
        result[name] = dict(means={k: x.mean(0).tolist() for k, x in variants.items()},
                            seeds={k: float(v[:, 0].mean()) for k, v in scores.items()},
                            contrasts={a + ':' + z: interval((variants[a] - variants[z])[:, 0])
                                       for a, z in pairs})
    print('hold', result['fixed']['means'], result['net']['X'])
    return result


def search(name, lock, panel):
    alpha = lock['stats']['calibration']['alpha']
    if name == 'external':
        check(fingerprint(panel) == receipt(name)['catalog'], 'Test inputs')
        indexes, rows = list(range(len(panel['qid']))), judgments(panel)
        lq, ld = text_bm25(*[[dict(text=t) for t in panel[k]] for k in ('query', 'document')])
        arms = ARMS
    else:
        indexes, rows = labels('wands')
        with chdir(OLD):
            lq, ld = bm25(name, indexes)
        arms = ('X',)
    models = read_models(lock, arms)
    q = {k: x[indexes] for k, x in side(name, 'query', models).items()}
    d = side(name, 'document', models)
    lex = (lq @ ld.T).toarray()
    base, word = work(q['base'], d['base']), work(lq, ld)
    ranks, values = {}, {}
    ranks['original'] = hybrid(q['base'], d['base'], lex * lock['config']['original'])
    lex *= alpha
    for k in q:
        check(np.array_equal(work(q[k], d[k]), base), 'Work drift')
        ranks[k] = hybrid(q[k], d[k], lex)
    for k, ids in ranks.items():
        values[k], ideal, best = metrics(rows, ids, 3. if name == 'wands' else 1.)
    valid = ideal > 0

    def mean(v):
        return v[valid, :4].mean(0).tolist() + [float(v[best > 0, 4].mean())]

    scores = combine(values, arms)
    scores['original'] = values['original']
    contrasts = {k + ':base': interval((x - scores['base'])[valid, 0])
                 for k, x in scores.items() if k != 'base'}
    contrasts['X:R'] = interval((scores['X'] - scores['R'])[valid, 0])
    path = DATA / (name + '-ranks.npz')
    np.savez_compressed(path, **ranks)
    print(name, {k: round(mean(x)[0], 6) for k, x in scores.items()})
    return dict(sha=digest(path), means={k: mean(v) for k, v in scores.items()}, contrasts=contrasts,
                seeds={k: mean(v) for k, v in values.items()}, n=int(valid.sum()), docs=ld.shape[0],
                visits=[float((base + word).mean()), float(np.percentile(base + word, 95))])


def gates(hold, test, transfer):
    pairs = hold['fixed']['contrasts']
    return dict(gain=pairs['X:base']['mean'] >= .01,
                joint=all(pairs['X:' + k]['ci'][0] > 0. for k in ('base', 'R', 'N')),
                both_wrong=hold['net']['X']['ci'][0] > 0.,
                retrieval=all(test['contrasts']['X:' + k]['ci'][0] > 0. for k in ('base', 'R')),
                recall=test['means']['X'][1] - test['means']['base'][1] >= -.002,
                transfer=transfer['means']['X'][0] - transfer['means']['base'][0] >= -.002)


def main():
    torch.set_num_threads(1)
    lock = receipt('lock')
    check(config() == lock['config'], 'Configuration changed')
    check(not (OUT / 'audit.json').exists(), 'Evaluation complete')
    trace = verify_trace(lock)
    idle()
    hold = crossed(lock, read_models(lock, ARMS))
    bind(OUT / 'hold.json', hold)
    pool, _, db = build()
    check(fingerprint(pool) == receipt('cross')['catalog'], 'Pool mismatch')
    test = search('external', lock, db)
    bind(OUT / 'external-report.json', test)
    transfer = search('wands', lock, None)
    bind(OUT / 'wands-report.json', transfer)
    checks = gates(hold, test, transfer)
    bind(OUT / 'audit.json', dict(lock=digest(OUT / 'lock.json'), checks=checks, trace=trace,
                                  promote=all(checks.values()), hold=hold, external=test, wands=transfer))
    print(checks)


if __name__ == '__main__':
    main()
