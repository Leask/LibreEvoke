"""Factor availability and direction under privileged identities."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l123_run import compare, margins, prepare
from l126_witness import texts
from l127_router import match
from l133_run import dense_tables
from l135_run import breakdown, polarity
from l141_run import SEED, privileged
from l145_run import compile_step
from l146_trigger import treatments

PARENT = '7c9a7364a84aa7aadf517d5637ea7b4abb23c2d87c8b5eeb409d61ecba41693f'


def config():
    files = ['l1-46-trigger.md', 'l146_trigger.py', 'l146_run.py', 'test_l146.py']
    check(digest(Path('../extract-v145/results/fit.json')) == PARENT, 'Parent')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def run(small):
    from contextlib import chdir

    from l115_run import inputs

    db = prepare()
    keys, _, _ = texts(db)
    with chdir('../exchange-v115'):
        src, _, _, _, _ = inputs()
    ix = db['dual']
    idx = np.unique(ix)
    target = np.full(len(keys), np.nan)
    target[idx], _ = dense_tables(keys[idx])
    frozen = db['sem'] + db['bm']
    scores = dict(frozen=frozen)
    counts = {}
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    for block in np.unique(db['block'][ix[:, 0]]):
        rect = ix[db['block'][ix[:, 0]] == block]
        held = np.unique(rect)
        di = np.unique(keys[held, 1])
        qi = np.unique(keys[held, 0])
        peer, pair = privileged(rect, keys, qi, di, block)
        mapping = dict(zip(map(tuple, keys[held]), held))
        a = np.arange(len(peer))
        order = np.column_stack([np.array([mapping[i, j] for i, j in zip(qi[pair[:, s]], di[p])])
                                 for s, p in [(0, a), (0, peer), (1, peer), (1, a)]])
        arms = treatments(margins(frozen, order), margins(target, order), 14601 + block)
        d = db['docs'][di].astype(float)
        ties = np.random.default_rng(SEED + 10 + block).random((len(di), np.diff(d.indptr).max()))
        test = np.column_stack((keys[held, 0], np.searchsorted(di, keys[held, 1])))
        for mode, (sign, active) in arms.items():
            if mode not in counts:
                counts[mode] = np.zeros(3, int)
                scores[mode] = np.full(len(keys), np.nan)
            code, count = compile_step(d, src[0][0].astype(float), qi[pair], sign, active, ties)
            counts[mode] += count
            scores[mode][held] = match(src[0][0], code, test) + db['bm'][held]
        print(block, counts['own'])
    for k in ('mixed', 'opposite'):
        check(np.array_equal(counts['learned'], counts[k]), 'Exposure drift')
    check(counts['reassign'][1] == counts['learned'][1], 'Size drift')
    g = db['group'][ix[:, 0]]
    m = {k: margins(v, ix) for k, v in scores.items()}
    base = polarity(m['frozen'])
    detail = {k: breakdown(polarity(v), base, g, db['links']) for k, v in m.items()}
    result = compare(m, g, db['links'], True)
    if not small:
        check(result['arms']['learned']['wins'] == 3837 and counts['learned'][2] == 3446,
              'Privileged replay drift')
    print({k: round(v['mean'] * 100, 4) for k, v in result['arms'].items()})
    return dict(dual=result, detail=detail, stats={k: v.tolist() for k, v in counts.items()})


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
