"""Exploratory Q32 counterfactuals. All L1.9 weights stay locked."""

from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l11_metrics import work
from l12_witness import idle
from l13_eval import bootstrap
from l13_scores import SEEDS
from l15_slates import DATA, OUT, receipt
from l19_eval import DISCOUNT, assess, encode_side, labels, same, top
from l19_head import ARMS, STATES, bm25, network, truncate
from l19_train import config


def transplant(values, selection):
    """Use one encoder's impact values on the other encoder's top 32."""
    out = values.multiply(selection.astype(bool)).tocsr()
    out.sort_indices()
    check(same(out, selection), 'Unexpected selection outside shared support')
    return out


def hybrid(query, doc, lexical):
    dt = doc.T.tocsr()
    rows = []
    for i in range(0, query.shape[0], 64):
        s = slice(i, i + 64)
        rows.append(top((query[s] @ dt).toarray() + lexical[s]))
    return np.vstack(rows)


def examine(name, audit, models, alpha):
    start = time.monotonic()
    check(audit['wands'] == digest(OUT / 'wands.json'), 'Transfer source')
    path = DATA / (name + '-ranks.npz')
    check(audit['panels'][name]['sha'] == digest(path), 'Ranking file')
    selected, rows = labels(name)
    ideal = np.array([sum(v * w for v, w in zip(sorted(y.values(), reverse=True), DISCOUNT))
                      for y in rows])
    use = ideal > 0
    ds = dict(keys=np.arange(len(ideal)), domains=np.repeat(name, len(ideal)), ideal=ideal)
    lq, ld = bm25(name, selected)
    lexical = (lq @ ld.T).toarray()
    lexical *= alpha
    bm = work(lq, ld)
    qs = {k: v[selected] for k, v in encode_side(name, 'query', models).items()}
    docs = encode_side(name, 'document', models)
    q0 = truncate(qs['base'])
    d0 = docs['base']
    ranks, scores, stats = {}, {}, {}

    def measure(key, q, d, recorded=None):
        ids = hybrid(q, d, lexical)
        if recorded is not None:
            check(np.array_equal(ids, recorded), 'Original hybrid ranks changed')
        else:
            ranks[key] = ids
        scores[key] = assess(ids, rows, ideal)
        count = work(q, d) + bm
        changed = np.diff((q.astype(bool) != q0.astype(bool)).indptr)
        stats[key] = [float(count.mean()), float(np.percentile(count, 95)), int((changed > 0).sum())]
        print(name, key, round(float(scores[key][use, 0].mean()), 6),
              round(time.monotonic() - start, 1))

    with np.load(path, allow_pickle=False) as old:
        measure('base', q0, d0, old['base32_hybrid'])
        scores['wide'] = assess(old['base_hybrid'], rows, ideal)
        for key in models:
            q = truncate(qs[key])
            d = docs[key]
            if key.startswith('R-'):
                seed = key.split('-')[1]
                measure(key, q, d, old['R32-' + seed + '_hybrid'])
                measure('keep-' + seed, transplant(qs[key], q0), d)
                measure('pick-' + seed, transplant(qs['base'], q), d0)
            else:
                measure(key, q, d)

    groups = {k: np.mean([scores[f'{k}-{s}'] for s in SEEDS], axis=0)
              for k in (*ARMS, 'keep', 'pick')}
    groups.update(base=scores['base'], wide=scores['wide'])

    def compare(x):
        return dict(delta=x[use].mean(0).tolist(), ci=bootstrap(ds, x[:, 0]))

    pairs = [(k, 'base') for k in groups if k != 'base']
    pairs += [('R', k) for k in ('H', 'T', 'N', 'A', 'keep', 'pick', 'wide')]
    contrasts = {a + ':' + b: compare(groups[a] - groups[b]) for a, b in pairs}
    contrasts['interaction'] = compare(groups['R'] - groups['keep'] - groups['pick'] + groups['base'])
    out = DATA / (name + '-budget.npz')
    check(not out.exists(), 'Existing outputs')
    np.savez_compressed(out, **ranks)
    return dict(contrasts=contrasts, sha=digest(out), work=stats, n=len(ranks),
                means={k: x[use].mean(0).tolist() for k, x in groups.items()},
                seeds={k: x[use].mean(0).tolist() for k, x in scores.items()})


def main():
    torch.set_num_threads(1)
    audit, lock = receipt('audit'), receipt('lock')
    check(audit['lock'] == digest(OUT / 'lock.json') and lock['config'] == config(), 'Lock')
    check(not (OUT / 'budget.json').exists(), 'Already finished')
    idle()
    models = {}
    for k, sha in lock['states'].items():
        path = STATES / (k + '.pt')
        check(digest(path) == sha, k)
        m = network()
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        models[k] = m.eval().cuda()
    results = {n: examine(n, audit, models, lock['stats']['alpha']) for n in ('esci', 'wands')}
    bind(OUT / 'budget.json', dict(results=results, audit=digest(OUT / 'audit.json'),
                                   code=digest(Path(__file__))))


if __name__ == '__main__':
    main()
