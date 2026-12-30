"""Replay privileged and product-family-excluded projections on historical FIT."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, prepare, universe
from l135_run import breakdown, polarity
from l156_run import PARENT as TEACHER, sources
from l157_project import PAIRS, assignment, differences, measure, pick

PARENT = '63405e498780379a3b6b1e05953e63706b1413bd110c34dc9eb8aa7f58150d29'
SEED = 15701


def config():
    files = ['l1-57-project.md', 'l157_project.py', 'l157_run.py', 'test_l157.py']
    check(digest(Path('../response-v156/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../mixture-v155/results/fit.json')) == TEACHER, 'Teacher')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED, teacher=TEACHER)


def panel(db, small):
    with chdir('../exchange-v115'):
        src, _, raw, _, _ = inputs()
    keys, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(keys[:, 1], db['ids']), 'Keys')
    q = src[0][0]
    groups = raw['family'][db['ids']]
    bucket = assignment(groups, SEED)
    source = sources(db)
    n = len(keys)
    baseline, teacher = np.full((2, n), np.nan)
    for fold in ([1] if small else np.unique(db['block'])):
        use = db['block'] == fold
        lex, t = source(fold)
        baseline[use] = (db['sem'] + lex)[use]
        teacher[use] = t[use]
    return keys, q, bucket, baseline, teacher


def designs(keys, q, db, baseline):
    ids, starts, counts = np.unique(keys[:, 0], return_index=True, return_counts=True)
    for i, start, count in zip(ids, starts, counts, strict=True):
        sl = slice(start, start + count)
        if not np.isfinite(baseline[start]):
            continue
        a = q[i]
        check(a.nnz == 64 and (keys[sl, 0] == i).all(), 'Query shape')
        weight = a.data.astype(float)
        x = db['docs'][keys[sl, 1]][:, a.indices].toarray().astype(float) * weight
        check(np.allclose(x.sum(1), db['sem'][sl], atol=1.e-12, rtol=0.), 'Semantic contributions')
        yield int(i), sl, weight, x


def run(small):
    db = prepare()
    keys, q, bucket, base, teacher = panel(db, small)
    scores = dict(lexical=base, teacher=teacher, frozen=db['sem'] + db['bm'])
    sizes = np.zeros((len(keys), len(PAIRS)), int)
    queries = 0
    for i, sl, w, x in designs(keys, q, db, base):
        pred, count = measure(w, x, base[sl], teacher[sl], bucket[sl], SEED + i)
        for k, v in pred.items():
            if k not in scores:
                scores[k] = np.full((len(keys), *v.shape[1:]), np.nan)
            scores[k][sl] = v
        sizes[sl] = count
        queries += 1

    report = dict(queries=queries, agreement={}, support={})
    for name in ('dual', 'ordinary'):
        ix = db[name]
        if small:
            ix = ix[db['block'][ix[:, 0]] == 1]
        g = db['group'][ix[:, 0]]
        m = differences(scores, ix, bucket)
        n = sizes[ix[:, ::2], pick(bucket, ix)[:, None]]
        report['support'][name] = dict(quantile=np.quantile(n, [0., .25, .5, .75, 1.]).tolist(),
                                       fewer=int((n < 3).sum()))
        report['agreement'][name] = {k: float(np.mean(m['teacher'] * v > 0)) for k, v in m.items()}
        if name == 'dual':
            ref = polarity(m['lexical'])
            report['detail'] = {k: breakdown(polarity(v), ref, g, db['links']) for k, v in m.items()}
        report[name] = compare(m, g, db['links'], name == 'dual')
        arms = report[name]['arms']
        inside = compare(dict(frozen=m['frozen'], learned=m['inside'], lexical=m['lexical']),
                         g, db['links'], name == 'dual')
        report[name]['inside'] = inside['arms']['learned']['lexical']
        print(name, {k: v['wins'] for k, v in arms.items()})
        if not small:
            for k, counts in dict(teacher=(3269, 349651), lexical=(3047, 322995),
                                  frozen=(3040, 320852)).items():
                check(arms[k]['wins'] == counts[int(name == 'ordinary')], 'Replay drift')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
