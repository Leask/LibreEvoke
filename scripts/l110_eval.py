"""Score locked models as sparse indexes. Rerankers are not used."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l11_metrics import lexical, work
from l12_witness import idle
from l13_eval import bootstrap
from l13_scores import SEEDS
from l15_slates import DATA, OUT, receipt
from l19_budget import hybrid
from l19_eval import DISCOUNT, assess, encode_side, labels
from l19_head import STATES, bm25, network
from l15_scale import verify_trace
from l110_fresh import fingerprint, judgments, sample
from l110_pairs import ARMS
from l110_train import OLD, config

CONTROLS = ('H', 'T')


def targets(name):
    if name == 'fresh':
        db = sample()
        check(fingerprint(db) == receipt('fresh')['catalog'], 'Fresh text mismatch')
        lq, ld = lexical(*[[dict(text=s) for s in db[k]] for k in ('query', 'document')])
        return list(range(len(db['query']))), judgments(db), lq, ld
    selected, rows = labels(name)
    return selected, rows, *bm25(name, selected)


def metrics(rows, ids, exact):
    def ideal(y):
        return sum(v * w for v, w in zip(sorted(y.values(), reverse=True), DISCOUNT))

    high = [{j: float(v == exact) for j, v in y.items()} for y in rows]
    best = np.array(list(map(ideal, high)))
    graded = np.array(list(map(ideal, rows)))
    full = assess(ids, rows, graded)
    strict = assess(ids, high, best)
    return np.column_stack([full, strict[:, 0]]), graded, best


def summarize(name, results, ideal, best):
    valid = ideal > 0
    ds = dict(keys=np.arange(len(valid)), domains=np.repeat(name, len(valid)), ideal=ideal)

    def mean(v):
        return v[valid, :4].mean(0).tolist() + [float(v[best > 0, 4].mean())]

    groups = {k: np.mean([results[f'{k}-{s}'] for s in SEEDS], axis=0)
              for k in (*ARMS, *CONTROLS)}
    groups['base'] = results['base']
    pairs = [(k, 'base') for k in groups if k != 'base']
    pairs += [('G', k) for k in ('B', 'S', 'H', 'T')]
    pairs += [(k, 'B') for k in ('D', 'U', 'V')]
    pairs += [('B', 'H'), ('U', 'H')]
    contrasts = {}
    for a, b in pairs:
        x = groups[a] - groups[b]
        contrasts[a + ':' + b] = dict(delta=mean(x), ci=bootstrap(ds, x[:, 0]),
                                      wins=int((x[valid, 0] > 1.e-9).sum()),
                                      losses=int((x[valid, 0] < -1.e-9).sum()))
    return dict(valid=int(valid.sum()), strict=int((best > 0).sum()), contrasts=contrasts,
                means={k: mean(v) for k, v in groups.items()},
                seeds={k: mean(v) for k, v in results.items()})


def read_models(lock, names):
    models = {}
    for arm in names:
        for seed in SEEDS:
            key = f'{arm}-{seed}'
            path = STATES / (key + '.pt')
            check(digest(path) == lock['states'][key], key)
            model = network()
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            models[key] = model.cuda().eval()
    return models


def panel(name, lock):
    start = time.monotonic()
    selected, rows, lq, ld = targets(name)
    lex = (lq @ ld.T).toarray()
    lex *= lock['config']['alpha']
    models = read_models(lock, ARMS)
    cached = {}
    with chdir(OLD):
        if name == 'fresh':
            models.update(read_models(receipt('lock'), CONTROLS))
        else:
            path = DATA / (name + '-ranks.npz')
            check(digest(path) == receipt('audit')['panels'][name]['sha'], 'Control file')
            with np.load(path) as z:
                native = z['base_hybrid']
                for arm in CONTROLS:
                    for seed in SEEDS:
                        key = f'{arm}-{seed}'
                        cached[key] = z[key + '_hybrid']
    with chdir(Path('.') if name == 'fresh' else OLD):
        queries = {k: q[selected] for k, q in encode_side(name, 'query', models).items()}
        docs = encode_side(name, 'document', models)
    visits = work(queries['base'], docs['base']) + work(lq, ld)
    ranks = {}
    for key, d in docs.items():
        q = queries['base' if key.startswith('D-') else key]
        check(np.array_equal(visits, work(q, d) + work(lq, ld)), 'Work changed')
        ranks[key] = hybrid(q, d, lex)
        if key == 'base' and name != 'fresh':
            check(np.array_equal(ranks[key], native), 'Baseline drift')
        print(name, key, round(time.monotonic() - start, 1))
    ranks.update(cached)
    out = DATA / (name + '-ranks.npz')
    check(not out.exists(), 'Existing ranks')
    np.savez_compressed(out, **ranks)
    results = {}
    for k, ids in ranks.items():
        results[k], ideal, best = metrics(rows, ids, 3. if name == 'wands' else 1.)
    summary = summarize(name, results, ideal, best)
    print(name, {k: round(v[0], 6) for k, v in summary['means'].items()})
    return dict(**summary, sha=digest(out), seconds=time.monotonic() - start,
                work=[float(visits.mean()), float(np.percentile(visits, 95))],
                postings=docs['base'].nnz, documents=ld.shape[0])


def gates(reports):
    new = reports['fresh']
    diff = new['contrasts']
    return dict(gain=diff['G:base']['delta'][0] >= .003,
                lower=diff['G:base']['ci'][0] > 0.,
                controls=all(diff['G:' + k]['ci'][0] > 0 for k in ('B', 'S')),
                seeds=all(new['seeds'][f'G-{s}'][0] > new['means']['base'][0] for s in SEEDS),
                recall=all(r['contrasts']['G:base']['delta'][1] >= -.002 for r in reports.values()),
                transfer=all(reports[n]['contrasts']['G:base']['delta'][0] >= 0.
                             for n in ('esci', 'wands')))


def main():
    torch.set_num_threads(1)
    lock = receipt('lock')
    check(lock['config'] == config(), 'Configuration changed')
    trace = verify_trace(lock)
    idle()
    results = {}
    for name in ('fresh', 'wands', 'esci'):
        path = OUT / (name + '-report.json')
        if path.exists():
            result = receipt(name + '-report')
            check(result['lock'] == digest(OUT / 'lock.json') and
                  result['sha'] == digest(DATA / (name + '-ranks.npz')), 'Incomplete resume')
        else:
            result = dict(**panel(name, lock), lock=digest(OUT / 'lock.json'))
            bind(path, result)
        results[name] = result
    decisions = gates(results)
    bind(OUT / 'audit.json', dict(lock=digest(OUT / 'lock.json'), trace=trace, checks=decisions,
                                  panels=results, promote=all(decisions.values())))
    print(decisions)


if __name__ == '__main__':
    main()
